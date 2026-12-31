//! Training of the KC->MBON numeric weights only (topology mask fixed, weights >= 0) against a fixed
//! Gaussian decoder. Two plasticity rules:
//!
//! * `adamw` - backprop *oracle*: exact gradient of the mean cross-entropy (written out by hand;
//!   there is a single plastic layer so no autograd is needed), AdamW (lr, wd, betas 0.9/0.999,
//!   eps 1e-8) with a per-step cosine schedule, as in the reference.
//! * `local` - three-factor rule without autograd: presynaptic KC rate x local f-I derivative x class
//!   error broadcast through the frozen decoder, with a per-synapse metaplastic (momentum + RMS)
//!   normaliser, constant learning rate, no weight decay. For a single plastic layer this update
//!   direction coincides with the gradient up to the f' floor convention; it is *local* because every
//!   factor is available at the synapse (pre rate, post derivative, broadcast error).

use crate::model::{lif_rate, lif_rate_and_derivs, KcMbonWeights, Readout, SparseRows};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum Rule {
    /// Backprop oracle (exact gradient + AdamW + cosine schedule).
    Adamw,
    /// Local three-factor rule with metaplastic normaliser (no autograd, no weight decay).
    Local,
}

#[derive(Clone, Debug, Serialize)]
pub struct TrainConfig {
    pub epochs: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub batch_size: usize,
    /// Minibatch-order seed (the reference's run seed).
    pub seed: u64,
    /// Seed of the fixed Gaussian decoder (reference: 20270000 + run seed).
    pub readout_seed: u64,
    pub rule: Rule,
    pub shuffle_labels: bool,
    pub frozen: bool,
    /// Fixed temperature calibration of the decoder at init: R <- R / std(z R).
    pub calibrate: bool,
    /// Number of train samples used for the per-epoch train accuracy.
    pub train_eval_n: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            epochs: 30,
            lr: 1e-3,
            weight_decay: 1e-4,
            batch_size: 512,
            seed: 0,
            readout_seed: 20_270_000,
            rule: Rule::Adamw,
            shuffle_labels: false,
            frozen: false,
            calibrate: true,
            train_eval_n: 8192,
        }
    }
}

pub const LABEL_SHUFFLE_SEED: u64 = 777;
/// Global steps at which validation accuracy is logged (learning curves).
pub const STEP_TRACE: [usize; 15] = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384];
/// Fixed number of gradient partitions: makes results independent of the thread count.
const GRAD_PARTS: usize = 16;

#[derive(Clone, Debug, Serialize)]
pub struct EpochRecord {
    pub epoch: usize,
    pub val_acc: f64,
    pub val_loss: f64,
    pub train_loss: f64,
    pub train_acc: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct StepRecord {
    pub step: usize,
    pub samples: usize,
    pub val_acc: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TrainOutcome {
    pub n_trainable_edges: usize,
    pub n_silent_mbon_init: usize,
    pub calib_kappa: f64,
    pub pre_val_acc: f64,
    pub best_val_acc: f64,
    /// -1 = the initial (pre-training) weights were never beaten.
    pub best_epoch: i64,
    pub final_val_acc: f64,
    pub final_train_acc: Option<f64>,
    /// ||M_best - M0|| / ||M0|| over real edges.
    pub delta_fro_rel: f64,
    /// Fraction of real edges at exactly zero in M_best.
    pub frac_zero_after: f64,
    pub epoch_trace: Vec<EpochRecord>,
    pub step_trace: Vec<StepRecord>,
    #[serde(skip)]
    pub best_weights: Vec<f32>,
    #[serde(skip)]
    pub readout: Option<Readout>,
}

/// Fixed Gaussian decoder N(0, 1/n_mbon), row-major (n_mbon x n_classes).
pub fn gaussian_readout(n_mbon: usize, n_classes: usize, seed: u64) -> Vec<f32> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let sd = 1.0 / (n_mbon as f32).sqrt();
    (0..n_mbon * n_classes)
        .map(|_| {
            let z: f32 = StandardNormal.sample(&mut rng);
            z * sd
        })
        .collect::<Vec<f32>>()
}

/// MBON rates for every row of `h` (row-major, n_rows x n_mbon).
pub fn mbon_rates(w: &KcMbonWeights, h: &SparseRows, rows: &[usize]) -> Vec<f32> {
    let nm = w.n_mbon;
    let mut out = vec![0.0f32; rows.len() * nm];
    out.par_chunks_mut(nm).zip(rows.par_iter()).for_each(|(o, &r)| {
        let (i, v) = h.row(r);
        w.mbon_drive(i, v, o);
        o.iter_mut().for_each(|x| *x = lif_rate(*x));
    });
    out
}

/// Frozen standardisation from initial train rates, as in the reference:
/// mu = mean, s = max(sd, max(lower-median(sd), 1e-3)); returns (mu, s, n_silent).
pub fn standardisation(r0: &[f32], n_mbon: usize) -> (Vec<f32>, Vec<f32>, usize) {
    let n = r0.len() / n_mbon;
    let mut mu = vec![0.0f64; n_mbon];
    for row in r0.chunks(n_mbon) {
        for (m, &x) in row.iter().enumerate() {
            mu[m] += x as f64;
        }
    }
    mu.iter_mut().for_each(|x| *x /= n as f64);
    let mut var = vec![0.0f64; n_mbon];
    for row in r0.chunks(n_mbon) {
        for (m, &x) in row.iter().enumerate() {
            var[m] += (x as f64 - mu[m]).powi(2);
        }
    }
    let sd: Vec<f64> = var.iter().map(|v| (v / n as f64).sqrt()).collect();
    let mut sorted = sd.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let floor = sorted[(n_mbon - 1) / 2].max(1e-3);
    let n_silent = sd.iter().filter(|&&x| x < 1e-3).count();
    (
        mu.iter().map(|&x| x as f32).collect(),
        sd.iter().map(|&x| x.max(floor) as f32).collect(),
        n_silent,
    )
}

/// Per-sample forward pass; returns (loss, correct) and optionally writes dL/dg (already / batch).
#[inline]
fn sample_forward(
    w: &KcMbonWeights,
    ro: &Readout,
    idx: &[u32],
    val: &[f32],
    y: usize,
    scratch: &mut Scratch,
    grad_scale: Option<(f32, Rule)>,
) -> (f64, bool) {
    let nm = w.n_mbon;
    let c = ro.n_classes;
    w.mbon_drive(idx, val, &mut scratch.g);
    for m in 0..nm {
        let (r, exact, local) = lif_rate_and_derivs(scratch.g[m]);
        scratch.r[m] = r;
        scratch.fp[m] = match grad_scale {
            Some((_, Rule::Local)) => local,
            _ => exact,
        };
    }
    ro.logits(&scratch.r, &mut scratch.logits);
    let mx = scratch.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut z = 0.0f64;
    for k in 0..c {
        z += ((scratch.logits[k] - mx) as f64).exp();
    }
    let lse = mx as f64 + z.ln();
    let loss = lse - scratch.logits[y] as f64;
    let mut best = 0;
    for k in 1..c {
        if scratch.logits[k] > scratch.logits[best] {
            best = k;
        }
    }
    if let Some((inv_b, _)) = grad_scale {
        for k in 0..c {
            let p = ((scratch.logits[k] as f64) - lse).exp() as f32;
            scratch.err[k] = (p - if k == y { 1.0 } else { 0.0 }) * inv_b;
        }
        for m in 0..nm {
            let row = &ro.r[m * c..(m + 1) * c];
            let dz: f32 = row.iter().zip(&scratch.err).map(|(a, b)| a * b).sum();
            scratch.dg[m] = dz / ro.s[m] * scratch.fp[m];
        }
    }
    (loss, best == y)
}

struct Scratch {
    g: Vec<f32>,
    r: Vec<f32>,
    fp: Vec<f32>,
    logits: Vec<f32>,
    err: Vec<f32>,
    dg: Vec<f32>,
}

impl Scratch {
    fn new(nm: usize, c: usize) -> Self {
        Scratch {
            g: vec![0.0; nm],
            r: vec![0.0; nm],
            fp: vec![0.0; nm],
            logits: vec![0.0; c],
            err: vec![0.0; c],
            dg: vec![0.0; nm],
        }
    }
}

/// Accuracy and mean cross-entropy over all rows of `h`.
pub fn evaluate(w: &KcMbonWeights, ro: &Readout, h: &SparseRows, y: &[u32], n: usize) -> (f64, f64) {
    let per: Vec<(f64, bool)> = (0..n)
        .into_par_iter()
        .map_init(
            || Scratch::new(w.n_mbon, ro.n_classes),
            |s, i| {
                let (idx, val) = h.row(i);
                sample_forward(w, ro, idx, val, y[i] as usize, s, None)
            },
        )
        .collect();
    let loss: f64 = per.iter().map(|p| p.0).sum::<f64>() / n as f64;
    let acc = per.iter().filter(|p| p.1).count() as f64 / n as f64;
    (acc, loss)
}

/// Mean loss and gradient dL/dW (dense KC-major, masked entries only meaningful) for a minibatch.
pub fn batch_gradient(
    w: &KcMbonWeights,
    ro: &Readout,
    h: &SparseRows,
    y: &[u32],
    batch: &[usize],
    rule: Rule,
    parts: &mut [Vec<f32>],
    grad: &mut [f32],
) -> f64 {
    let nm = w.n_mbon;
    let inv_b = 1.0 / batch.len() as f32;
    let chunk = batch.len().div_ceil(parts.len());
    let losses: Vec<f64> = parts
        .par_iter_mut()
        .enumerate()
        .map(|(p, acc)| {
            acc.iter_mut().for_each(|x| *x = 0.0);
            let mut s = Scratch::new(nm, ro.n_classes);
            let mut loss = 0.0;
            for &i in batch.iter().skip(p * chunk).take(chunk) {
                let (idx, val) = h.row(i);
                loss += sample_forward(w, ro, idx, val, y[i] as usize, &mut s, Some((inv_b, rule))).0;
                for (&k, &hk) in idx.iter().zip(val) {
                    let row = &mut acc[k as usize * nm..(k as usize + 1) * nm];
                    for (a, &d) in row.iter_mut().zip(&s.dg) {
                        *a += hk * d;
                    }
                }
            }
            loss
        })
        .collect();
    // deterministic reduction over a fixed number of partitions
    let parts_ro: &[Vec<f32>] = parts;
    grad.par_chunks_mut(4096).enumerate().for_each(|(c, gch)| {
        let off = c * 4096;
        for (j, gv) in gch.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for p in parts_ro {
                sum += p[off + j];
            }
            *gv = sum;
        }
    });
    losses.iter().sum::<f64>() / batch.len() as f64
}

/// Per-synapse update state shared by both rules (momentum + RMS normaliser with bias correction).
///
/// * `Adamw`: lr follows a per-step cosine schedule over `total_steps`, decoupled weight decay.
/// * `Local`: constant lr, no weight decay (the reference's metaplastic normaliser).
///
/// After every update the topology mask is re-imposed (only real edges are touched) and weights are
/// clamped to be non-negative.
pub struct Plasticity {
    pub rule: Rule,
    pub lr: f32,
    pub weight_decay: f32,
    pub total_steps: usize,
    pub step: usize,
    m1: Vec<f32>,
    m2: Vec<f32>,
}

impl Plasticity {
    pub fn new(rule: Rule, lr: f32, weight_decay: f32, n: usize, total_steps: usize) -> Self {
        Plasticity {
            rule,
            lr,
            weight_decay,
            total_steps,
            step: 0,
            m1: vec![0.0; n],
            m2: vec![0.0; n],
        }
    }

    /// Learning rate used for the current step.
    pub fn current_lr(&self) -> f32 {
        match self.rule {
            Rule::Adamw => {
                (self.lr as f64
                    * 0.5
                    * (1.0 + (std::f64::consts::PI * self.step as f64 / self.total_steps as f64).cos()))
                    as f32
            }
            Rule::Local => self.lr,
        }
    }

    pub fn apply(&mut self, w: &mut KcMbonWeights, grad: &[f32]) {
        let t = (self.step + 1) as i32;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let (bc1, bc2) = (1.0 - b1.powi(t), 1.0 - b2.powi(t));
        let lr = self.current_lr();
        let decay = match self.rule {
            Rule::Adamw => 1.0 - lr * self.weight_decay,
            Rule::Local => 1.0,
        };
        for &i in &w.edge_index {
            let g = grad[i];
            self.m1[i] = b1 * self.m1[i] + (1.0 - b1) * g;
            self.m2[i] = b2 * self.m2[i] + (1.0 - b2) * g * g;
            let upd = (self.m1[i] / bc1) / ((self.m2[i] / bc2).sqrt() + eps);
            w.w[i] = (w.w[i] * decay - lr * upd).max(0.0);
        }
        self.step += 1;
    }
}

/// Unbiased std of all entries of `((r0[:n] - mu) / s) @ R` (the decoder temperature calibration).
pub fn calibration_kappa(
    r0: &[f32],
    mu: &[f32],
    s: &[f32],
    r: &[f32],
    n_mbon: usize,
    n_classes: usize,
    n: usize,
) -> f64 {
    let mut vals = Vec::with_capacity(n * n_classes);
    for i in 0..n {
        for c in 0..n_classes {
            let mut z = 0.0f32;
            for m in 0..n_mbon {
                z += (r0[i * n_mbon + m] - mu[m]) / s[m] * r[m * n_classes + c];
            }
            vals.push(z as f64);
        }
    }
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    (vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (vals.len() as f64 - 1.0)).sqrt()
}

/// Build the frozen standardisation + calibrated decoder from the initial weights.
pub fn init_readout(
    w0: &KcMbonWeights,
    h_train: &SparseRows,
    n_classes: usize,
    cfg: &TrainConfig,
) -> (Readout, usize, f64) {
    let rows: Vec<usize> = (0..h_train.n_rows()).collect();
    let r0 = mbon_rates(w0, h_train, &rows);
    let (mu, s, n_silent) = standardisation(&r0, w0.n_mbon);
    let mut r = gaussian_readout(w0.n_mbon, n_classes, cfg.readout_seed);
    let mut kappa = 1.0f64;
    if cfg.calibrate {
        kappa = calibration_kappa(&r0, &mu, &s, &r, w0.n_mbon, n_classes, rows.len().min(4096));
        let k = kappa.max(1e-6) as f32;
        r.iter_mut().for_each(|x| *x /= k);
    }
    (
        Readout {
            n_mbon: w0.n_mbon,
            n_classes,
            mu,
            s,
            r,
        },
        n_silent,
        kappa,
    )
}

/// Train the KC->MBON weights on (h_train, y_train), validating on (h_val, y_val).
pub fn train(
    w0: &KcMbonWeights,
    h_train: &SparseRows,
    y_train: &[u32],
    h_val: &SparseRows,
    y_val: &[u32],
    n_classes: usize,
    cfg: &TrainConfig,
    mut progress: impl FnMut(&EpochRecord),
) -> TrainOutcome {
    let n_tr = h_train.n_rows();
    let n_va = h_val.n_rows();
    let (ro, n_silent, kappa) = init_readout(w0, h_train, n_classes, cfg);
    let mut y_tr: Vec<u32> = y_train.to_vec();
    if cfg.shuffle_labels {
        y_tr.shuffle(&mut ChaCha8Rng::seed_from_u64(LABEL_SHUFFLE_SEED));
    }
    let (pre_va, _) = evaluate(w0, &ro, h_val, y_val, n_va);
    let mut w = w0.clone();
    let mut best = pre_va;
    let mut best_epoch: i64 = -1;
    let mut best_w = w0.w.clone();
    let mut epoch_trace = Vec::new();
    let mut step_trace = Vec::new();
    let n_eval_tr = cfg.train_eval_n.min(n_tr);
    if !cfg.frozen {
        let nb = n_tr.div_ceil(cfg.batch_size);
        let n = w.w.len();
        let mut opt = Plasticity::new(cfg.rule, cfg.lr, cfg.weight_decay, n, cfg.epochs * nb);
        let mut grad = vec![0.0f32; n];
        let mut parts = vec![vec![0.0f32; n]; GRAD_PARTS];
        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let mut perm: Vec<usize> = (0..n_tr).collect();
        let mut step = 0usize;
        for ep in 0..cfg.epochs {
            perm.shuffle(&mut rng);
            let mut tl = 0.0;
            for batch in perm.chunks(cfg.batch_size) {
                tl += batch_gradient(&w, &ro, h_train, &y_tr, batch, cfg.rule, &mut parts, &mut grad);
                opt.apply(&mut w, &grad);
                step += 1;
                if STEP_TRACE.contains(&step) {
                    let va = evaluate(&w, &ro, h_val, y_val, n_va).0;
                    step_trace.push(StepRecord {
                        step,
                        samples: step * cfg.batch_size,
                        val_acc: va,
                    });
                }
            }
            let (va, vl) = evaluate(&w, &ro, h_val, y_val, n_va);
            let tra = evaluate(&w, &ro, h_train, &y_tr, n_eval_tr).0;
            let rec = EpochRecord {
                epoch: ep,
                val_acc: va,
                val_loss: vl,
                train_loss: tl / nb as f64,
                train_acc: tra,
            };
            progress(&rec);
            epoch_trace.push(rec);
            if va > best {
                best = va;
                best_epoch = ep as i64;
                best_w.copy_from_slice(&w.w);
            }
        }
    }
    let final_va = epoch_trace.last().map(|e| e.val_acc).unwrap_or(pre_va);
    let (mut dn, mut n0, mut zeros) = (0.0f64, 0.0f64, 0usize);
    for &i in &w0.edge_index {
        dn += ((best_w[i] - w0.w[i]) as f64).powi(2);
        n0 += (w0.w[i] as f64).powi(2);
        zeros += (best_w[i] == 0.0) as usize;
    }
    TrainOutcome {
        n_trainable_edges: w0.n_edges(),
        n_silent_mbon_init: n_silent,
        calib_kappa: kappa,
        pre_val_acc: pre_va,
        best_val_acc: best,
        best_epoch,
        final_val_acc: final_va,
        final_train_acc: epoch_trace.last().map(|e| e.train_acc),
        delta_fro_rel: dn.sqrt() / n0.sqrt().max(1e-12),
        frac_zero_after: zeros as f64 / w0.n_edges().max(1) as f64,
        epoch_trace,
        step_trace,
        best_weights: best_w,
        readout: Some(ro),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flywire::Connectome;
    use crate::model::{kc_code, AlpnKcLayer, KcResponse};

    fn tiny() -> (KcMbonWeights, SparseRows, Vec<u32>, Readout) {
        let c = Connectome::synthetic(24, 60, 5, 8, 11);
        let layer = AlpnKcLayer::new(&c.alpn_to_kc);
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let x: Vec<f32> = (0..32 * 24)
            .map(|_| rand::Rng::gen_range(&mut rng, 0.0..1.0f32) * 6.0)
            .collect();
        let h = kc_code(&layer, &x, KcResponse::Lif);
        let mut w = KcMbonWeights::from_projection(&c.kc_to_mbon);
        w.w.iter_mut().for_each(|v| *v *= 40.0); // make MBONs active in the tiny circuit
        let y: Vec<u32> = (0..32).map(|i| (i % 3) as u32).collect();
        let cfg = TrainConfig {
            calibrate: true,
            ..Default::default()
        };
        let (ro, _, _) = init_readout(&w, &h, 3, &cfg);
        (w, h, y, ro)
    }

    #[test]
    fn analytic_gradient_matches_finite_differences() {
        let (w, h, y, ro) = tiny();
        let batch: Vec<usize> = (0..32).collect();
        let mut parts = vec![vec![0.0; w.w.len()]; 4];
        let mut grad = vec![0.0; w.w.len()];
        batch_gradient(&w, &ro, &h, &y, &batch, Rule::Adamw, &mut parts, &mut grad);
        let loss = |w: &KcMbonWeights| evaluate(w, &ro, &h, &y, 32).1;
        let mut checked = 0;
        for &i in w.edge_index.iter().step_by(7) {
            if grad[i].abs() < 1e-4 {
                continue;
            }
            // central difference with a 5% step: the f32 forward pass makes tiny steps noisy
            let eps = 5e-2 * w.w[i].abs().max(1e-2);
            let (mut wp, mut wm) = (w.clone(), w.clone());
            wp.w[i] += eps;
            wm.w[i] -= eps;
            let fd = (loss(&wp) - loss(&wm)) / (2.0 * eps as f64);
            assert!(
                (fd - grad[i] as f64).abs() <= 1e-2 * fd.abs() + 2e-4,
                "edge {i}: fd {fd} analytic {}",
                grad[i]
            );

            checked += 1;
        }
        assert!(checked > 5, "too few informative edges checked ({checked})");
    }

    #[test]
    fn training_is_deterministic_and_reduces_loss() {
        let (w, h, y, _) = tiny();
        let cfg = TrainConfig {
            epochs: 5,
            batch_size: 8,
            lr: 1e-2,
            ..Default::default()
        };
        let a = train(&w, &h, &y, &h, &y, 3, &cfg, |_| {});
        let b = train(&w, &h, &y, &h, &y, 3, &cfg, |_| {});
        assert_eq!(a.best_weights, b.best_weights);
        assert!(a.epoch_trace.last().unwrap().val_loss < a.epoch_trace[0].val_loss + 1e-9);
        assert!(a
            .best_weights
            .iter()
            .zip(&w.mask)
            .all(|(&x, &m)| x >= 0.0 && (m || x == 0.0)));
    }
}
