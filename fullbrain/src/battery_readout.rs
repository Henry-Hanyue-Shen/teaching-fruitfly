//! Dense GEMM readouts for the frozen symbolic battery. All arrays are sample-major.
//! Zero columns can be removed exactly: their standardized values and weight gradients vanish.

use crate::decoder_rng::Mt19937;
use crate::readout::ReadoutCfg;
use rayon::prelude::*;
use serde::Serialize;
use std::time::Instant;

/// Row-major C = A B. Transpose flags refer to the stored arrays; dimensions are logical.
/// Work is split into independent output-row blocks; each block uses the pure-Rust GEMM kernel.
pub fn gemm(m: usize, k: usize, n: usize, a: &[f32], at: bool, b: &[f32], bt: bool) -> Vec<f32> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    let mut c = vec![0.0; m * n];
    if m == 0 || n == 0 || k == 0 {
        return c;
    }
    let (ars, acs) = if at { (1, m) } else { (k, 1) };
    let (brs, bcs) = if bt { (1, k) } else { (n, 1) };
    let block = m.div_ceil(rayon::current_num_threads()).max(16);
    c.par_chunks_mut(block * n).enumerate().for_each(|(i, out)| {
        let start = i * block;
        // SAFETY: the checked lengths and logical strides describe complete matrices;
        // each parallel call owns disjoint output rows and input arrays are read-only.
        unsafe {
            matrixmultiply::sgemm(
                out.len() / n,
                k,
                n,
                1.0,
                a.as_ptr().add(start * ars),
                ars as isize,
                acs as isize,
                b.as_ptr(),
                brs as isize,
                bcs as isize,
                0.0,
                out.as_mut_ptr(),
                n as isize,
                1,
            );
        }
    });
    c
}

/// CPU MT19937 forward Fisher-Yates, matching the small-tensor randperm algorithm.
/// A fresh identity permutation is created every epoch; the generator state continues.
pub fn permutation(rng: &mut Mt19937, n: usize) -> Vec<usize> {
    assert!(
        n < (u32::MAX as usize / 20),
        "randperm large-tensor path is unsupported"
    );
    let mut p: Vec<usize> = (0..n).collect();
    for i in 0..n.saturating_sub(1) {
        let j = i + rng.next_u32() as usize % (n - i);
        p.swap(i, j);
    }
    p
}

#[derive(Debug, Serialize)]
pub struct Result {
    pub best_val: Vec<f64>,
    pub final_val: Vec<f64>,
    pub final_train: Vec<f64>,
    pub seconds: f64,
    pub effective_dim: usize,
}

/// Compact a matrix by discarding only columns that are zero in every row, including validation.
/// An entirely silent population is represented by one zero column, preserving bias training.
pub fn compact_zero_columns(x: &[f32], f: usize) -> (Vec<f32>, usize) {
    assert!(f > 0 && x.len().is_multiple_of(f));
    let mut keep = vec![false; f];
    for row in x.chunks_exact(f) {
        for (k, &v) in keep.iter_mut().zip(row) {
            *k |= v != 0.0;
        }
    }
    let cols: Vec<usize> = keep.iter().enumerate().filter_map(|(i, &v)| v.then_some(i)).collect();
    if cols.is_empty() {
        return (vec![0.0; x.len() / f], 1);
    }
    let d = cols.len();
    let mut out = vec![0.0; x.len() / f * d];
    out.par_chunks_mut(d).zip(x.par_chunks(f)).for_each(|(dst, src)| {
        for (v, &j) in dst.iter_mut().zip(&cols) {
            *v = src[j];
        }
    });
    (out, d)
}

/// Indexed views avoid copying each held-out matrix before standardization.
pub struct Samples<'a> {
    pub features: &'a [f32],
    pub dim: usize,
    /// Width before zero-column compaction, used for the reference reduction layout.
    pub reference_dim: usize,
    pub labels: &'a [i64],
    pub heads: usize,
    pub rows: &'a [usize],
    pub selected_heads: &'a [usize],
}

/// Float32 column sums and sums of squares using the reference A6000 reduction layout:
/// four register accumulators per lane, binary lane reduction, then block reduction.
/// The original feature width determines the layout even after zero-column compaction.
pub fn moments(data: &Samples<'_>, rows: &[usize]) -> (Vec<f32>, Vec<f32>) {
    let f = data.dim;
    let original = data.reference_dim;
    assert!(original > 1 && !rows.is_empty());
    let vec = if original.is_multiple_of(4) {
        4
    } else if original.is_multiple_of(2) {
        2
    } else {
        1
    };
    let max_threads = 512 / vec;
    let pow2 = |n: usize| 1usize << (usize::BITS - 1 - n.leading_zeros());
    let d0 = pow2(original / vec).min(max_threads);
    let d1 = pow2(rows.len()).min(max_threads);
    let mut width = d0.min(32);
    let block_height = d1.min(max_threads / width);
    width = d0.min(max_threads / block_height);
    let split = rows.len() >= (block_height * 16).min(256);
    let height = if split { block_height } else { 1 };
    let grid = (original / vec).div_ceil(width * if split { 1 } else { block_height });
    // RTX A6000: 84 SMs, 1536 resident threads per SM.
    let target = 84 * (1536 / (width * block_height));
    let per_thread = rows.len().div_ceil(height);
    let ctas = if split && per_thread >= 256 && grid <= target {
        target
            .div_ceil(grid)
            .min(per_thread.div_ceil(16))
            .max(per_thread.div_ceil(256))
    } else {
        1
    };
    let stride = height * ctas;
    let (mut sums, mut squares) = (vec![0.0; f], vec![0.0; f]);
    sums.par_chunks_mut(32)
        .zip(squares.par_chunks_mut(32))
        .enumerate()
        .for_each(|(tile, (out1, out2))| {
            let d = out1.len();
            let (mut a, mut b) = (vec![0.0f32; stride * 4 * d], vec![0.0f32; stride * 4 * d]);
            for (r, &s) in rows.iter().enumerate() {
                let slot = ((r % stride) * 4 + (r / stride) % 4) * d;
                let x = &data.features[s * f + tile * 32..s * f + tile * 32 + d];
                for j in 0..d {
                    a[slot + j] += x[j];
                    b[slot + j] += x[j] * x[j];
                }
            }
            let reduce = |a: &[f32], out: &mut [f32]| {
                let mut lane = vec![0.0f32; stride];
                let mut block = vec![0.0f32; ctas];
                let mut final_lane = vec![0.0f32; height];
                for j in 0..d {
                    for (l, value) in lane.iter_mut().enumerate() {
                        *value = ((a[(l * 4) * d + j] + a[(l * 4 + 1) * d + j]) + a[(l * 4 + 2) * d + j])
                            + a[(l * 4 + 3) * d + j];
                    }
                    for c in 0..ctas {
                        let l = &mut lane[c * height..(c + 1) * height];
                        let mut offset = height / 2;
                        while offset > 0 {
                            for i in 0..offset {
                                l[i] += l[i + offset];
                            }
                            offset /= 2;
                        }
                        block[c] = l[0];
                    }
                    final_lane.fill(0.0);
                    for c in 0..ctas {
                        final_lane[c % height] += block[c];
                    }
                    let mut offset = height / 2;
                    while offset > 0 {
                        for i in 0..offset {
                            final_lane[i] += final_lane[i + offset];
                        }
                        offset /= 2;
                    }
                    out[j] = final_lane[0];
                }
            };
            reduce(&a, out1);
            reduce(&b, out2);
        });
    (sums, squares)
}

impl<'a> Samples<'a> {
    pub fn select<'b>(&'b self, rows: &'b [usize], selected_heads: &'b [usize]) -> Samples<'b> {
        Samples {
            rows,
            selected_heads,
            ..*self
        }
    }
}

fn prepare(data: &Samples<'_>, mu: &[f32], sd: &[f32]) -> (Vec<f32>, Vec<i64>) {
    let f = data.dim;
    let mut x = vec![0.0; data.rows.len() * f];
    x.par_chunks_mut(f).zip(data.rows.par_iter()).for_each(|(out, &s)| {
        for j in 0..f {
            out[j] = (data.features[s * f + j] - mu[j]) / sd[j];
        }
    });
    let y = data
        .rows
        .iter()
        .flat_map(|&s| {
            data.selected_heads
                .iter()
                .map(move |&h| data.labels[s * data.heads + h])
        })
        .collect();
    (x, y)
}

fn logits(x: &[f32], f: usize, w: &[f32], bias: &[f32]) -> Vec<f32> {
    let c = bias.len();
    let mut z = gemm(x.len() / f, f, c, x, false, w, true);
    z.par_chunks_mut(c).for_each(|r| {
        for (v, b) in r.iter_mut().zip(bias) {
            *v += b;
        }
    });
    z
}

fn accuracy(x: &[f32], y: &[i64], f: usize, w: &[f32], bias: &[f32], offs: &[usize]) -> Vec<f64> {
    let z = logits(x, f, w, bias);
    let h_n = offs.len() - 1;
    let c = bias.len();
    (0..h_n)
        .map(|h| {
            let (mut ok, mut total) = (0u64, 0u64);
            for s in 0..y.len() / h_n {
                let yy = y[s * h_n + h];
                if yy < 0 {
                    continue;
                }
                let zz = &z[s * c + offs[h]..s * c + offs[h + 1]];
                let mut best = 0;
                for k in 1..zz.len() {
                    if zz[k] > zz[best] {
                        best = k;
                    }
                }
                ok += u64::from(best as i64 == yy);
                total += 1;
            }
            if total == 0 {
                f64::NAN
            } else {
                (ok as f32 / total as f32) as f64
            }
        })
        .collect()
}

fn adamw(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, wd: f32, t: i32) {
    let bc1 = (1.0 - 0.9f64.powi(t)) as f32;
    let bc2 = (1.0 - 0.999f64.powi(t)).sqrt() as f32;
    p.par_iter_mut()
        .zip(g)
        .zip(m.par_iter_mut().zip(v.par_iter_mut()))
        .for_each(|((p, &g), (m, v))| {
            *p *= 1.0 - lr * wd;
            *m += (g - *m) * 0.1;
            *v = *v * 0.999 + g * g * 0.001;
            *p -= (lr / bc1) * *m / (v.sqrt() / bc2 + 1e-8);
        });
}

/// Zero-initialized multi-head linear softmax, masked CE per head, AdamW and stepwise cosine.
/// Training statistics are population moments, accumulated in float32 chunks of 4096 rows.
/// Float reduction/GEMM order can differ between CPU and CUDA implementations.
pub fn train(train: &Samples<'_>, val: &Samples<'_>, n_classes: &[usize], cfg: &ReadoutCfg) -> Result {
    let started = Instant::now();
    let f = train.dim;
    let n = train.rows.len();
    let h_n = n_classes.len();
    assert!(n > 0 && !val.rows.is_empty() && cfg.epochs > 0 && cfg.bs > 0);
    assert_eq!(train.selected_heads.len(), h_n);
    assert_eq!(val.selected_heads.len(), h_n);
    assert_eq!(val.dim, f);
    let c: usize = n_classes.iter().sum();
    let offs: Vec<usize> = std::iter::once(0)
        .chain(n_classes.iter().scan(0, |a, &v| {
            *a += v;
            Some(*a)
        }))
        .collect();
    let (mut sums, mut squares) = (vec![0.0f32; f], vec![0.0f32; f]);
    for rows in train.rows.chunks(4096) {
        let (s1, s2) = moments(train, rows);
        for j in 0..f {
            sums[j] += s1[j];
            squares[j] += s2[j];
        }
    }
    // Scalar division in the reference CUDA elementwise kernel multiplies by a
    // reciprocal computed in float64 and rounded once to float32.
    let inv_n = (1.0 / n as f64) as f32;
    let mu: Vec<f32> = sums.iter().map(|v| v * inv_n).collect();
    let sd: Vec<f32> = squares
        .iter()
        .zip(&mu)
        .map(|(s, m)| (s * inv_n - m * m).max(0.0).sqrt().max(1e-3))
        .collect();
    let (xtr, ytr) = prepare(train, &mu, &sd);
    let (xva, yva) = prepare(val, &mu, &sd);
    let (mut w, mut bias) = (vec![0.0; c * f], vec![0.0; c]);
    let (mut mw, mut vw) = (vec![0.0; c * f], vec![0.0; c * f]);
    let (mut mb, mut vb) = (vec![0.0; c], vec![0.0; c]);
    let mut rng = Mt19937::new(cfg.seed as u32);
    let mut best = vec![0.0f64; h_n];
    let mut last = vec![];
    let mut t = 0i32;
    let steps = cfg.epochs * n.div_ceil(cfg.bs);
    for _ in 0..cfg.epochs {
        let order = permutation(&mut rng, n);
        for rows in order.chunks(cfg.bs) {
            let b = rows.len();
            let mut xb = vec![0.0; b * f];
            xb.par_chunks_mut(f)
                .zip(rows.par_iter())
                .for_each(|(out, &s)| out.copy_from_slice(&xtr[s * f..(s + 1) * f]));
            let z = logits(&xb, f, &w, &bias);
            let mut gz = vec![0.0; b * c];
            for h in 0..h_n {
                let valid = rows.iter().filter(|&&s| ytr[s * h_n + h] >= 0).count();
                if valid == 0 {
                    continue;
                }
                for (s, &row) in rows.iter().enumerate() {
                    let yy = ytr[row * h_n + h];
                    if yy < 0 {
                        continue;
                    }
                    let zz = &z[s * c + offs[h]..s * c + offs[h + 1]];
                    let gg = &mut gz[s * c + offs[h]..s * c + offs[h + 1]];
                    let mx = zz.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0;
                    for (g, v) in gg.iter_mut().zip(zz) {
                        *g = (v - mx).exp();
                        sum += *g;
                    }
                    for (k, g) in gg.iter_mut().enumerate() {
                        *g = (*g / sum - f32::from(k as i64 == yy)) / valid as f32;
                    }
                }
            }
            let gw = gemm(c, b, f, &gz, true, &xb, false);
            let mut gb = vec![0.0; c];
            for row in gz.chunks_exact(c) {
                for (v, g) in gb.iter_mut().zip(row) {
                    *v += g;
                }
            }
            let lr = (cfg.lr as f64 * (1.0 + (std::f64::consts::PI * t as f64 / steps as f64).cos()) * 0.5) as f32;
            t += 1;
            adamw(&mut w, &gw, &mut mw, &mut vw, lr, cfg.wd, t);
            adamw(&mut bias, &gb, &mut mb, &mut vb, lr, cfg.wd, t);
        }
        last = accuracy(&xva, &yva, f, &w, &bias, &offs);
        for (b, &v) in best.iter_mut().zip(&last) {
            *b = b.max(v);
        }
    }
    let nt = n.min(8192);
    let final_train = accuracy(&xtr[..nt * f], &ytr[..nt * h_n], f, &w, &bias, &offs);
    Result {
        best_val: best,
        final_val: last,
        final_train,
        seconds: started.elapsed().as_secs_f64(),
        effective_dim: f,
    }
}
