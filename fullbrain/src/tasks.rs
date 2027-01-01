//! Symbolic dual-rail and analytic-curve classification datasets.
//!
//! All matrices are contiguous and row-major. Negative targets mark omitted
//! labels. Split endpoints are exclusive and never shuffle the generated rows.
//! The float32 exponential follows NumPy's AVX2/FMA kernel in scalar arithmetic;
//! upstream notices are retained in `NUMPY_LICENSES.md`.

use crate::nprng::NpRng;
use anyhow::{bail, ensure, Context, Result};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

pub const TASKS_P1: [&str; 5] = ["xor2", "parity4", "add3x3_mod8", "listops1", "random_table8"];
pub const SYMBOLIC_TASKS: [&str; 31] = [
    "copy_b0",
    "and2",
    "or2",
    "xor2",
    "xnor2",
    "parity3",
    "parity4",
    "parity5",
    "parity8",
    "majority5",
    "formula",
    "mux2to1",
    "random_table4",
    "random_table8",
    "decode3",
    "add2x2",
    "add3x3_mod8",
    "greater3",
    "equal3",
    "listops1",
    "listops1_max",
    "listops1_min",
    "listops1_sum_mod8",
    "listops1_absdiff",
    "digits_left",
    "digits_xor_parity",
    "digits_and_odd",
    "digits_greater",
    "digits_same",
    "digits_sum_mod10",
    "digits_sum",
];
pub const CALC_TASKS: [&str; 4] = ["derivative_sign", "monotonicity", "extrema_0_1_2plus", "concavity_sign"];
pub const CALCULUS_TASKS: [&str; 7] = [
    "derivative_sign",
    "monotonicity",
    "extrema_0_1_2plus",
    "concavity_sign",
    "jump_detection",
    "integral_bins",
    "secant_slope_sign",
];
pub const CALCULUS_CLASSES: [usize; 7] = [3, 3, 3, 3, 2, 3, 3];
pub const TRAIN_FAMILIES: [&str; 5] = ["affine", "quadratic", "cubic", "sin", "cos"];
pub const OOD_FAMILIES: [&str; 4] = ["exp", "logistic", "softplus", "abs"];
pub const COMPOSITIONS: [&str; 4] = ["sin_quadratic", "square_sin", "cube_sin", "sin_cubic"];
pub const RT8: &str = concat!(
    "1110100010110111101101010000001111011010001011011111000110001110",
    "101111111010100101010111100010010100010111111001111011010011001111011011011111110000010001001000",
    "011101100101000100000111001011101000011000111110001001101111101100100010001001110110111110011001"
);

#[derive(Clone, Debug)]
pub struct TaskData {
    pub x: Vec<f32>,
    pub n_in: usize,
    pub y: Vec<i64>,
    pub n_heads: usize,
    pub n_classes: Vec<usize>,
    pub tasks: Vec<String>,
    pub splits: Vec<(String, usize, usize)>,
    pub in_idx: Vec<usize>,
    pub kind: String,
    /// Symbolic patterns, in sample order; empty for calculus.
    pub p: Vec<u8>,
    /// Symbolic held-out combination flags, shape [n, n_heads].
    pub ho: Vec<bool>,
    /// Symbolic rates before the 150 Hz scale; empty for calculus.
    pub drive: Vec<f32>,
    /// Calculus curves, shape [n, 33]; empty for symbolic.
    pub curves: Vec<f32>,
}

impl TaskData {
    pub fn n_samples(&self) -> usize {
        self.y.len() / self.n_heads
    }

    pub fn split(&self, name: &str) -> Option<std::ops::Range<usize>> {
        self.splits
            .iter()
            .find(|(key, _, _)| key == name)
            .map(|(_, a, b)| *a..*b)
    }
}

#[derive(Clone, Debug, Default)]
pub struct OldMbSets {
    pub alpn: Vec<usize>,
    pub kc: Vec<usize>,
    pub mbon: Vec<usize>,
    pub alpn_type: Vec<i64>,
    pub alpn_order: Vec<i64>,
}

/// Map old-model rows to full-brain TSV row positions, retaining old CSV order.
pub fn old_mb_sets(neurons_tsv: &Path, old_mb_dir: &Path) -> Result<OldMbSets> {
    let mut meta = csv::ReaderBuilder::new().delimiter(b'\t').from_path(neurons_tsv)?;
    let root_col = column(meta.headers()?, "root_id")?;
    let mut positions = HashMap::new();
    for (i, row) in meta.records().enumerate() {
        let row = row?;
        let root: u64 = row[root_col].parse().context("invalid full-brain root_id")?;
        ensure!(
            positions.insert(root, i).is_none(),
            "duplicate full-brain root_id {root}"
        );
    }
    // The legacy export has unquoted commas in the unused cell_type suffix.
    let mut old = csv::ReaderBuilder::new()
        .flexible(true)
        .from_path(old_mb_dir.join("neurons.csv"))?;
    let headers = old.headers()?;
    let root_col = column(headers, "flywire_root_id")?;
    let class_col = column(headers, "class")?;
    let type_col = column(headers, "cell_type_id")?;
    let mut sets = OldMbSets::default();
    for row in old.records() {
        let row = row?;
        ensure!(
            row.len() > root_col.max(class_col).max(type_col),
            "short old-model neuron record"
        );
        let root: u64 = row[root_col].parse().context("invalid old-model root_id")?;
        let index = *positions
            .get(&root)
            .with_context(|| format!("old-model root {root} absent from full brain"))?;
        match &row[class_col] {
            "alpn" => {
                sets.alpn.push(index);
                sets.alpn_type.push(row[type_col].parse()?);
            }
            "kc" => sets.kc.push(index),
            "mbon" => sets.mbon.push(index),
            other => bail!("unknown old-model class {other}"),
        }
    }
    let mut order = csv::ReaderBuilder::new()
        .flexible(true)
        .from_path(old_mb_dir.join("alpn_type_order_seed11.csv"))?;
    let type_col = column(order.headers()?, "cell_type_id")?;
    for row in order.records() {
        let row = row?;
        let value = row.get(type_col).context("short ALPN order record")?;
        sets.alpn_order.push(value.parse()?);
    }
    Ok(sets)
}

fn column(headers: &csv::StringRecord, name: &str) -> Result<usize> {
    headers
        .iter()
        .position(|s| s == name)
        .with_context(|| format!("missing column {name}"))
}

/// Greedy whole-cell-type allocation to the least-loaded of sixteen rails.
/// Equal loads choose the first rail, matching argmin.
pub fn rails(alpn_type: &[i64], alpn_order: &[i64]) -> Result<(Vec<usize>, [usize; 16])> {
    let mut load = [0; 16];
    let mut rail = vec![usize::MAX; alpn_type.len()];
    for cell_type in alpn_order {
        let k = (0..16).min_by_key(|&i| load[i]).unwrap();
        for (i, t) in alpn_type.iter().enumerate() {
            if t == cell_type {
                rail[i] = k;
                load[k] += 1;
            }
        }
    }
    ensure!(rail.iter().all(|&r| r < 16), "ALPN type missing from rail order");
    Ok((rail, load))
}

/// A symbolic-battery label; digits outside 0..=9 have target -1.
/// Panics for an unrecognized task name.
pub fn label(name: &str, p: u8) -> i64 {
    let p = i64::from(p);
    let bit = |j: u32| (p >> j) & 1i64;
    let fld = |lo: u32, w: u32| (p >> lo) & ((1i64 << w) - 1);
    let (a3, b3, da, db) = (fld(0, 3), fld(3, 3), fld(0, 4), fld(4, 4));
    if name.starts_with("digits") && (da > 9 || db > 9) {
        return -1;
    }
    let lo = |op| {
        let (a, b): (i64, i64) = (fld(2, 3), fld(5, 3));
        [a.max(b), a.min(b), (a + b) % 8, (a - b).abs()][op]
    };
    match name {
        "copy_b0" => bit(0),
        "and2" => bit(0) & bit(1),
        "or2" => bit(0) | bit(1),
        "xor2" => bit(0) ^ bit(1),
        "xnor2" => 1 - (bit(0) ^ bit(1)),
        "majority5" => i64::from((fld(0, 5) as u8).count_ones() >= 3),
        "formula" => (bit(0) & bit(1)) | (bit(2) ^ bit(3)),
        "mux2to1" => {
            if bit(0) != 0 {
                bit(2)
            } else {
                bit(1)
            }
        }
        "random_table4" => i64::from(RT8.as_bytes()[fld(0, 4) as usize] - b'0'),
        "random_table8" => i64::from(RT8.as_bytes()[p as usize] - b'0'),
        "decode3" => a3,
        "add2x2" => fld(0, 2) + fld(2, 2),
        "add3x3_mod8" => (a3 + b3) % 8,
        "greater3" => i64::from(a3 > b3),
        "equal3" => i64::from(a3 == b3),
        "listops1" => lo(fld(0, 2) as usize),
        "listops1_max" => lo(0),
        "listops1_min" => lo(1),
        "listops1_sum_mod8" => lo(2),
        "listops1_absdiff" => lo(3),
        "digits_left" => da,
        "digits_xor_parity" => (da + db) % 2,
        "digits_and_odd" => (da % 2) & (db % 2),
        "digits_greater" => i64::from(da > db),
        "digits_same" => i64::from(da == db),
        "digits_sum_mod10" => (da + db) % 10,
        "digits_sum" => da + db,
        _ => {
            let width: u32 = name
                .strip_prefix("parity")
                .and_then(|s| s.parse().ok())
                .filter(|&w| w <= 8)
                .unwrap_or_else(|| panic!("unknown symbolic task {name}"));
            i64::from((p as u16 & ((1 << width) - 1)).count_ones() % 2)
        }
    }
}

/// Held-out combinations for Phase 2 heads and the Phase 1 holdout battery.
pub fn ho_mask(task: &str) -> Result<[bool; 256]> {
    let mask = match task {
        "xor2" => 0x03,
        "parity3" => 0x07,
        "parity4" => 0x0f,
        "equal3" | "add3x3_mod8" => 0x3f,
        "listops1" | "random_table8" | "digits_sum_mod10" | "digits_sum" => 0xff,
        _ => bail!("no relevant-bit mask defined for task {task}"),
    };
    let combos: Vec<u8> = (0..=255u8)
        .filter(|&p| label(task, p) >= 0)
        .map(|p| p & mask)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let permutation = NpRng::new(5).permutation(combos.len());
    let held: HashSet<_> = permutation[..(combos.len() / 4).max(1)]
        .iter()
        .map(|&i| combos[i])
        .collect();
    Ok(std::array::from_fn(|p| held.contains(&(p as u8 & mask))))
}

#[derive(Clone, Debug)]
pub struct SymbolicConfig {
    pub seed: u64,
    pub n_tr: usize,
    pub n_va: usize,
    pub n_te: usize,
    pub tasks: Vec<String>,
}

impl Default for SymbolicConfig {
    fn default() -> Self {
        Self {
            seed: 7,
            n_tr: 4096,
            n_va: 1024,
            n_te: 2048,
            tasks: TASKS_P1.iter().map(|s| (*s).into()).collect(),
        }
    }
}

pub fn symbolic_data(sets: &OldMbSets, config: &SymbolicConfig) -> Result<TaskData> {
    let (rail, _) = rails(&sets.alpn_type, &sets.alpn_order)?;
    ensure!(
        rail.len() == sets.alpn.len() && !rail.is_empty(),
        "ALPN index/type shape mismatch"
    );
    ensure!(!config.tasks.is_empty(), "at least one task is required");
    for t in &config.tasks {
        ensure!(SYMBOLIC_TASKS.contains(&t.as_str()), "unknown symbolic task {t}");
    }
    let masks: Vec<_> = config.tasks.iter().map(|t| ho_mask(t)).collect::<Result<_>>()?;
    let n = config.n_tr + config.n_va + config.n_te;
    ensure!(n > 0, "at least one sample is required");
    let mut rng = NpRng::new(config.seed);
    let p: Vec<u8> = rng.integers(0, 256, n).into_iter().map(|v| v as u8).collect();
    let mut drive = Vec::with_capacity(n * rail.len());
    let mut x = Vec::with_capacity(n * rail.len());
    let mut y = Vec::with_capacity(n * config.tasks.len());
    let mut ho = Vec::with_capacity(n * config.tasks.len());
    let mut maxima = vec![-1i64; config.tasks.len()];
    for &pattern in &p {
        for &r in &rail {
            let on = ((pattern >> (r / 2)) & 1) == u8::from(r % 2 == 0);
            let value = (0.1 + 0.8 * f64::from(on) + rng.normal(0.0, 0.15)).clamp(0.0, 1.0) as f32;
            drive.push(value);
            x.push(150.0f32 * value);
        }
        for (h, task) in config.tasks.iter().enumerate() {
            let target = label(task, pattern);
            y.push(target);
            ho.push(masks[h][pattern as usize]);
            maxima[h] = maxima[h].max(target);
        }
    }
    Ok(TaskData {
        x,
        n_in: rail.len(),
        y,
        n_heads: config.tasks.len(),
        n_classes: maxima.iter().map(|m| (m + 1) as usize).collect(),
        tasks: config.tasks.clone(),
        splits: vec![
            ("train".into(), 0, config.n_tr),
            ("val".into(), config.n_tr, config.n_tr + config.n_va),
            ("test".into(), config.n_tr + config.n_va, n),
        ],
        in_idx: sets.alpn.clone(),
        kind: "symbolic".into(),
        p,
        ho,
        drive,
        curves: vec![],
    })
}

/// Return training labels with holdouts masked, and evaluation labels restricted
/// to held-out combinations. Validation and test labels in the first result stay intact.
pub fn holdout_labels(data: &TaskData) -> Result<(Vec<i64>, Vec<i64>)> {
    ensure!(data.ho.len() == data.y.len(), "holdout mask shape mismatch");
    let train = data.split("train").context("missing train split")?;
    let mut y = data.y.clone();
    let mut y_ho = data.y.clone();
    for (i, held) in data.ho.iter().copied().enumerate() {
        if train.contains(&(i / data.n_heads)) && held {
            y[i] = -1;
        }
        if !held {
            y_ho[i] = -1;
        }
    }
    Ok((y, y_ho))
}

#[derive(Clone, Debug)]
pub struct BaseValues {
    pub value: Vec<f64>,
    pub derivative: Vec<f64>,
    pub second_derivative: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
enum Family {
    Affine,
    Quadratic,
    Cubic,
    Sin,
    Cos,
    Exp,
    Logistic,
    Softplus,
    Abs,
    SinQuadratic,
    SquareSin,
    CubeSin,
    SinCubic,
}

impl Family {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "affine" => Self::Affine,
            "quadratic" => Self::Quadratic,
            "cubic" => Self::Cubic,
            "sin" => Self::Sin,
            "cos" => Self::Cos,
            "exp" => Self::Exp,
            "logistic" => Self::Logistic,
            "softplus" => Self::Softplus,
            "abs" => Self::Abs,
            "sin_quadratic" => Self::SinQuadratic,
            "square_sin" => Self::SquareSin,
            "cube_sin" => Self::CubeSin,
            "sin_cubic" => Self::SinCubic,
            _ => bail!("unknown curve family {name}"),
        })
    }

    fn at(self, x: f64, h: f64, k: f64) -> (f64, f64, f64) {
        let z = (x - h) / 2.0;
        match self {
            Self::Affine => (z, 0.5, 0.0),
            Self::Quadratic => (z * z, z, 0.5),
            Self::Cubic => (z.powf(3.0), 1.5 * z * z, 1.5 * z),
            Self::Sin | Self::Cos => {
                let w = k * std::f64::consts::PI;
                let q = w * (x - h);
                if matches!(self, Self::Sin) {
                    (q.sin(), w * q.cos(), -w * w * q.sin())
                } else {
                    (q.cos(), -w * q.sin(), -w * w * q.cos())
                }
            }
            Self::Exp => {
                let e = (1.5 * z).exp() / 1.5f64.exp();
                (e - 0.4, 0.75 * e, 0.75f64.powi(2) * e)
            }
            Self::Logistic => {
                let p = 1.0 / (1.0 + (-5.0 * z).exp());
                let dp = 2.5 * p * (1.0 - p);
                (2.0 * p - 1.0, 2.0 * dp, 5.0 * dp * (1.0 - 2.0 * p))
            }
            Self::Softplus => {
                let p = 1.0 / (1.0 + (-4.0 * z).exp());
                let v = 4.0 * z;
                let logaddexp = if v > 0.0 {
                    v + (-v).exp().ln_1p()
                } else {
                    v.exp().ln_1p()
                };
                (logaddexp / 4.0 - 0.4, 0.5 * p, p * (1.0 - p))
            }
            Self::Abs => (z.abs(), 0.5 * sign(z), 0.0),
            Self::SinQuadratic | Self::SinCubic => {
                let power: i32 = if matches!(self, Self::SinQuadratic) { 2 } else { 3 };
                let pf = f64::from(power);
                let u = pow(z, power);
                let du = pf * pow(z, power - 1) * 0.5;
                let ddu = pf * (pf - 1.0) * pow(z, power - 2) * 0.25;
                let w = k * std::f64::consts::PI * 2.0;
                (
                    (w * u).sin(),
                    w * (w * u).cos() * du,
                    -w * w * (w * u).sin() * du.powi(2) + w * (w * u).cos() * ddu,
                )
            }
            Self::SquareSin | Self::CubeSin => {
                let (u, du, ddu) = Self::Sin.at(x, h, k);
                let power = if matches!(self, Self::SquareSin) { 2 } else { 3 };
                let pf = f64::from(power);
                (
                    pow(u, power),
                    pf * pow(u, power - 1) * du,
                    pf * (pf - 1.0) * pow(u, power - 2) * du.powi(2) + pf * pow(u, power - 1) * ddu,
                )
            }
        }
    }
}

fn pow(v: f64, n: i32) -> f64 {
    match n {
        0 => 1.0,
        1 => v,
        2 => v * v,
        _ => v.powf(f64::from(n)),
    }
}

fn sign(v: f64) -> f64 {
    if v < 0.0 {
        -1.0
    } else if v > 0.0 {
        1.0
    } else {
        0.0
    }
}

pub fn sgn(v: f64, tol: f64) -> i64 {
    if v < -tol {
        0
    } else if v > tol {
        2
    } else {
        1
    }
}

pub fn base(kind: &str, x: &[f64], h: f64, k: f64) -> Result<BaseValues> {
    let family = Family::parse(kind)?;
    let mut out = BaseValues {
        value: Vec::with_capacity(x.len()),
        derivative: Vec::with_capacity(x.len()),
        second_derivative: Vec::with_capacity(x.len()),
    };
    for &v in x {
        let (y, d, dd) = family.at(v, h, k);
        out.value.push(y);
        out.derivative.push(d);
        out.second_derivative.push(dd);
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct CurveMetadata {
    pub family: String,
    pub amplitude: f64,
    pub shift: f64,
    pub frequency: f64,
    pub offset: f64,
    pub jump: bool,
    pub jump_at: f64,
    pub jump_size: f64,
}

#[derive(Clone, Debug, Default)]
pub struct CalculusDataset {
    pub curves: Vec<f32>,
    pub targets: Vec<i64>,
    pub regression: Vec<f32>,
    pub metadata: Vec<CurveMetadata>,
    pub splits: Vec<(String, usize, usize)>,
}

/// Float64 linspace arithmetic, with the final endpoint assigned explicitly.
pub fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    if n == 0 {
        return vec![];
    }
    if n == 1 {
        return vec![start];
    }
    let step = (stop - start) / (n - 1) as f64;
    let mut values: Vec<_> = (0..n).map(|i| start + i as f64 * step).collect();
    values[n - 1] = stop;
    values
}

/// Pairwise summation order used by contiguous float64 reductions.
fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        return values.iter().fold(-0.0, |a, b| a + b);
    }
    if n > 128 {
        let middle = (n / 2) & !7;
        return pairwise_sum(&values[..middle]) + pairwise_sum(&values[middle..]);
    }
    let mut lanes: [f64; 8] = values[..8].try_into().unwrap();
    let end = n & !7;
    for row in values[8..end].chunks_exact(8) {
        for i in 0..8 {
            lanes[i] += row[i];
        }
    }
    let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for value in &values[end..] {
        sum += value;
    }
    sum
}

pub fn make_split(n: usize, split: &str, seed: u64) -> Result<CalculusDataset> {
    ensure!(
        ["train", "val", "iid", "family", "parameter", "composition"].contains(&split),
        "unknown split {split}"
    );
    let families: &[&str] = match split {
        "family" => &OOD_FAMILIES,
        "composition" => &COMPOSITIONS,
        _ => &TRAIN_FAMILIES,
    };
    let x = linspace(-1.0, 1.0, 33);
    let xd = linspace(-1.0, 1.0, 1025);
    let mut rng = NpRng::new(seed);
    let jump_mask = rng.permutation_of(&(0..n).map(|i| i % 2 != 0).collect::<Vec<_>>());
    let mut out = CalculusDataset {
        curves: Vec::with_capacity(n * 33),
        targets: Vec::with_capacity(n * 7),
        regression: Vec::with_capacity(n * 2),
        metadata: Vec::with_capacity(n),
        splits: vec![(split.into(), 0, n)],
    };
    for i in 0..n {
        let kind = families[i % families.len()];
        let family = Family::parse(kind)?;
        let mut amp = rng.uniform(0.3, 0.65) * rng.choice(&[-1.0, 1.0]);
        let mut h = rng.uniform(-0.35, 0.35);
        let mut k = rng.uniform(0.45, 0.85);
        if rng.random() < 0.3 {
            h = 0.0;
        }
        if split == "parameter" {
            amp = rng.uniform(0.7, 0.95) * rng.choice(&[-1.0, 1.0]);
            h = rng.uniform(0.5, 0.8) * rng.choice(&[-1.0, 1.0]);
            k = rng.uniform(0.9, 1.15);
            if rng.random() < 0.3 {
                h = 0.0;
            }
        }
        let offset = rng.uniform(-0.1, 0.1);
        let mut y = [0.0; 33];
        let mut d0 = 0.0;
        let mut dd0 = 0.0;
        for (j, &v) in x.iter().enumerate() {
            let (value, d, dd) = family.at(v, h, k);
            y[j] = (amp * value + offset) / 1.4;
            if j == 16 {
                d0 = amp * d / 1.4;
                dd0 = amp * dd / 1.4;
            }
        }
        let ddense: Vec<_> = xd.iter().map(|&v| amp * family.at(v, h, k).1 / 1.4).collect();
        let jump = jump_mask[i];
        let jump_at = rng.uniform(-0.7, 0.7);
        let jump_size = rng.uniform(0.18, 0.35) * rng.choice(&[-1.0, 1.0]) / 1.4;
        if jump {
            for (value, &v) in y.iter_mut().zip(&x) {
                *value += jump_size * f64::from(v >= jump_at);
            }
        }
        let (mut derivative, mut concavity) = (sgn(d0, 1e-7), sgn(dd0, 1e-7));
        if kind == "abs" && h.abs() < 1e-9 {
            derivative = -1;
            concavity = -1;
        }
        let min = ddense.iter().copied().fold(f64::INFINITY, f64::min);
        let max = ddense.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mono = if min >= -1e-7 && max > 1e-7 {
            2
        } else if max <= 1e-7 && min < -1e-7 {
            0
        } else {
            1
        };
        let mut previous = None;
        let mut extrema = 0;
        for v in ddense.into_iter().filter(|v| v.abs() > 1e-7) {
            let current = sign(v);
            if previous.is_some_and(|p| p != current) {
                extrema += 1;
            }
            previous = Some(current);
        }
        let areas: Vec<_> = (0..32).map(|j| (x[j + 1] - x[j]) * (y[j + 1] + y[j]) / 2.0).collect();
        let integral = pairwise_sum(&areas);
        let slope = (y[17] - y[15]) / (x[17] - x[15]);
        let mut target = [
            derivative,
            mono,
            extrema.min(2),
            concavity,
            i64::from(jump),
            sgn(integral, 0.08),
            sgn(slope, 1e-7),
        ];
        if jump {
            target[..4].fill(-1);
        }
        out.curves.extend(y.map(|v| v as f32));
        out.targets.extend(target);
        out.regression.extend([integral as f32, slope as f32]);
        out.metadata.push(CurveMetadata {
            family: kind.into(),
            amplitude: amp,
            shift: h,
            frequency: k,
            offset,
            jump,
            jump_at,
            jump_size,
        });
    }
    Ok(out)
}

pub fn build_dataset(n_train: usize, n_val: usize, n_test: usize) -> Result<CalculusDataset> {
    let specs = [
        ("train", n_train, 101),
        ("val", n_val, 102),
        ("iid", n_test, 103),
        ("family", n_test, 104),
        ("parameter", n_test, 105),
        ("composition", n_test, 106),
    ];
    let mut result = CalculusDataset::default();
    let mut count = 0;
    for (name, n, seed) in specs {
        let split = make_split(n, name, seed)?;
        result.curves.extend(split.curves);
        result.targets.extend(split.targets);
        result.regression.extend(split.regression);
        result.metadata.extend(split.metadata);
        result.splits.push((name.into(), count, count + n));
        count += n;
    }
    ensure!(result.curves.iter().all(|v| v.abs() < 1.0), "curve outside (-1, 1)");
    Ok(result)
}

pub fn build_dataset_default() -> Result<CalculusDataset> {
    build_dataset(3072, 768, 768)
}

/// Encode 33-point float32 curves into 18 Gaussian bins per point, positive and
/// negative rails, and zero padding. Arithmetic before exp remains float32.
pub fn population_code(curves: &[f32], n_alpn: usize) -> Result<Vec<f32>> {
    ensure!(curves.len().is_multiple_of(33), "curves must have 33 columns");
    ensure!(n_alpn >= 660, "population code requires at least 660 ALPNs");
    let bins: Vec<f32> = linspace(-1.0, 1.0, 18).iter().map(|&v| v as f32).collect();
    let mut rates = vec![0.0; curves.len() / 33 * n_alpn];
    for (curve, row) in curves.chunks_exact(33).zip(rates.chunks_exact_mut(n_alpn)) {
        for (j, &v) in curve.iter().enumerate() {
            for (b, &bin) in bins.iter().enumerate() {
                let scaled = (v - bin) / 0.105f32;
                row[j * 18 + b] = 200.0f32 * numpy_exp_f32(-0.5f32 * (scaled * scaled));
            }
            row[594 + j] = 200.0 * v.max(0.0);
            row[627 + j] = 200.0 * (-v).max(0.0);
        }
    }
    Ok(rates)
}

// Cody-Waite reduction and P5/Q2 approximation from NumPy's float32 SIMD exp.
// Explicit mul_add preserves fused rounding on targets with or without FMA.
#[allow(clippy::excessive_precision)]
fn numpy_exp_f32(value: f32) -> f32 {
    if value.is_nan() {
        return f32::NAN;
    }
    if value >= 88.72283935546875 {
        return f32::INFINITY;
    }
    if value <= -103.97208404541015625 {
        return 0.0;
    }
    let quadrant = value * std::f32::consts::LOG2_E;
    let quadrant = (quadrant + 12582912.0f32) - 12582912.0f32;
    let x = quadrant.mul_add(-6.93145752e-1f32, value);
    let x = quadrant.mul_add(-1.42860677e-6f32, x);
    let x = quadrant.mul_add(0.0, x);
    let p = 5.082762527590693718096e-4f32.mul_add(x, 6.757896990527504603057e-3f32);
    let p = p.mul_add(x, 5.114512081637298353406e-2f32);
    let p = p.mul_add(x, 2.473615434895520810817e-1f32);
    let p = p.mul_add(x, 7.257664613233124478488e-1f32);
    let p = p.mul_add(x, 9.999999999980870924916e-1f32);
    let q = 2.159509375685829852307e-2f32.mul_add(x, -2.742335390411667452936e-1f32);
    let q = q.mul_add(x, 1.0);
    let poly = p / q;
    let exponent = quadrant as i32;
    if exponent <= -125 {
        let scaled = f32::from_bits(poly.to_bits().wrapping_add((-125i32 << 23) as u32));
        scaled / (1u32 << (-exponent - 125)) as f32
    } else {
        f32::from_bits(poly.to_bits().wrapping_add((exponent << 23) as u32))
    }
}

pub fn calculus_from_dataset(sets: &OldMbSets, dataset: CalculusDataset) -> Result<TaskData> {
    ensure!(
        dataset.curves.len() / 33 * 7 == dataset.targets.len(),
        "calculus target shape mismatch"
    );
    let x = population_code(&dataset.curves, sets.alpn.len())?;
    let y = dataset
        .targets
        .chunks_exact(7)
        .flat_map(|row| row[..4].iter().copied())
        .collect();
    Ok(TaskData {
        x,
        n_in: sets.alpn.len(),
        y,
        n_heads: 4,
        n_classes: vec![3; 4],
        tasks: CALC_TASKS.iter().map(|s| (*s).into()).collect(),
        splits: dataset.splits,
        in_idx: sets.alpn.clone(),
        kind: "calculus".into(),
        p: vec![],
        ho: vec![],
        drive: vec![],
        curves: dataset.curves,
    })
}

pub fn calculus_data(sets: &OldMbSets) -> Result<TaskData> {
    calculus_from_dataset(sets, build_dataset_default()?)
}
