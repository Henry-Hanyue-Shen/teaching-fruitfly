//! Multi-head linear softmax readout on frozen features (reservoir controls; not brain learning).
//! Features are standardised with training statistics (population SD floored at 1e-3); weights
//! and biases start at zero; AdamW (lr 1e-3, weight decay 1e-4, betas 0.9/0.999, eps 1e-8) with a
//! cosine schedule over all steps; batch 512; epoch order from an MT19937 Fisher-Yates permutation.

use crate::battery_readout::permutation;
use crate::decoder_rng::Mt19937;
use rayon::prelude::*;

pub struct ReadoutCfg {
    pub epochs: usize,
    pub bs: usize,
    pub lr: f32,
    pub wd: f32,
    pub seed: u64,
}

impl Default for ReadoutCfg {
    fn default() -> Self {
        Self {
            epochs: 30,
            bs: 512,
            lr: 1e-3,
            wd: 1e-4,
            seed: 0,
        }
    }
}

pub struct ReadoutResult {
    /// Final-epoch accuracy per head on each evaluation set.
    pub final_acc: Vec<Vec<f64>>,
    pub best_acc: Vec<Vec<f64>>,
    pub final_train: Vec<f64>,
}

/// Train on `(ftr [n x f], ytr [n x H])`, evaluating every epoch on each `(fev, yev)`.
pub fn train_readout(
    ftr: &[f32],
    ytr: &[i64],
    f: usize,
    evals: &[(&[f32], &[i64])],
    n_classes: &[usize],
    cfg: &ReadoutCfg,
) -> ReadoutResult {
    let h_n = n_classes.len();
    let n = ftr.len() / f;
    let c_tot: usize = n_classes.iter().sum();
    let offs: Vec<usize> = std::iter::once(0)
        .chain(n_classes.iter().scan(0, |a, &c| {
            *a += c;
            Some(*a)
        }))
        .collect();
    let mut mu = vec![0f64; f];
    let mut s2 = vec![0f64; f];
    for r in ftr.chunks_exact(f) {
        for j in 0..f {
            mu[j] += r[j] as f64;
            s2[j] += (r[j] as f64).powi(2);
        }
    }
    let mu: Vec<f32> = mu.iter().map(|v| (v / n as f64) as f32).collect();
    let sd: Vec<f32> = s2
        .iter()
        .zip(&mu)
        .map(|(s, &m)| ((s / n as f64 - (m as f64).powi(2)).max(0.0).sqrt() as f32).max(1e-3))
        .collect();
    let std_rows = |x: &[f32]| -> Vec<f32> {
        x.par_chunks(f)
            .flat_map_iter(|r| {
                r.iter()
                    .zip(&mu)
                    .zip(&sd)
                    .map(|((v, m), s)| (v - m) / s)
                    .collect::<Vec<_>>()
            })
            .collect()
    };
    let xtr = std_rows(ftr);
    let xev: Vec<Vec<f32>> = evals.iter().map(|(x, _)| std_rows(x)).collect();
    // parameters: W [C x f], bias [C]
    let mut w = vec![0f32; c_tot * f];
    let mut bias = vec![0f32; c_tot];
    let (mut mw, mut vw) = (vec![0f32; c_tot * f], vec![0f32; c_tot * f]);
    let (mut mb, mut vb) = (vec![0f32; c_tot], vec![0f32; c_tot]);
    let steps = cfg.epochs * n.div_ceil(cfg.bs);
    // epoch order: MT19937 (seed = readout seed) Fisher-Yates, as in the reference readouts
    let mut rng = Mt19937::new(cfg.seed as u32);
    let mut t = 0i32;
    let logits = |x: &[f32], w: &[f32], bias: &[f32]| -> Vec<f32> {
        let rows = x.len() / f;
        let mut z = vec![0f32; rows * c_tot];
        z.par_chunks_mut(c_tot).enumerate().for_each(|(s, zs)| {
            let xs = &x[s * f..(s + 1) * f];
            for c in 0..c_tot {
                let wc = &w[c * f..(c + 1) * f];
                zs[c] = bias[c] + xs.iter().zip(wc).map(|(a, b)| a * b).sum::<f32>();
            }
        });
        z
    };
    let accs = |x: &[f32], y: &[i64], w: &[f32], bias: &[f32]| -> Vec<f64> {
        let z = logits(x, w, bias);
        let rows = x.len() / f;
        (0..h_n)
            .map(|h| {
                let (mut ok, mut tot) = (0, 0);
                for s in 0..rows {
                    let yy = y[s * h_n + h];
                    if yy < 0 {
                        continue;
                    }
                    tot += 1;
                    let zz = &z[s * c_tot + offs[h]..s * c_tot + offs[h + 1]];
                    let mut best = 0;
                    for (i, &v) in zz.iter().enumerate() {
                        if v > zz[best] {
                            best = i;
                        }
                    }
                    if best as i64 == yy {
                        ok += 1;
                    }
                }
                if tot == 0 {
                    f64::NAN
                } else {
                    ok as f64 / tot as f64
                }
            })
            .collect()
    };
    let mut best: Vec<Vec<f64>> = vec![vec![0.0; h_n]; evals.len()];
    let mut last: Vec<Vec<f64>> = vec![vec![0.0; h_n]; evals.len()];
    for _ep in 0..cfg.epochs {
        let order = permutation(&mut rng, n);
        for chunk in order.chunks(cfg.bs) {
            let b = chunk.len();
            let mut xb = Vec::with_capacity(b * f);
            let mut yb = Vec::with_capacity(b * h_n);
            for &i in chunk {
                xb.extend_from_slice(&xtr[i * f..(i + 1) * f]);
                yb.extend_from_slice(&ytr[i * h_n..(i + 1) * h_n]);
            }
            let z = logits(&xb, &w, &bias);
            // dL/dz: sum over heads of mean CE over that head's valid samples
            let mut gz = vec![0f32; b * c_tot];
            for h in 0..h_n {
                let valid: Vec<usize> = (0..b).filter(|&s| yb[s * h_n + h] >= 0).collect();
                if valid.is_empty() {
                    continue;
                }
                let nv = valid.len() as f32;
                for &s in &valid {
                    let zz = &z[s * c_tot + offs[h]..s * c_tot + offs[h + 1]];
                    let mx = zz.iter().cloned().fold(f32::MIN, f32::max);
                    let e: Vec<f32> = zz.iter().map(|v| (v - mx).exp()).collect();
                    let se: f32 = e.iter().sum();
                    let yy = yb[s * h_n + h] as usize;
                    for k in 0..e.len() {
                        gz[s * c_tot + offs[h] + k] = (e[k] / se - if k == yy { 1.0 } else { 0.0 }) / nv;
                    }
                }
            }
            let mut gw = vec![0f32; c_tot * f];
            gw.par_chunks_mut(f).enumerate().for_each(|(c, gc)| {
                for s in 0..b {
                    let g = gz[s * c_tot + c];
                    if g != 0.0 {
                        let xs = &xb[s * f..(s + 1) * f];
                        for (o, &xv) in gc.iter_mut().zip(xs) {
                            *o += g * xv;
                        }
                    }
                }
            });
            let gb: Vec<f32> = (0..c_tot).map(|c| (0..b).map(|s| gz[s * c_tot + c]).sum()).collect();
            t += 1;
            let lr = crate::p1::cosine(cfg.lr, (t - 1) as usize, steps);
            adamw(&mut w, &gw, &mut mw, &mut vw, lr, cfg.wd, t);
            adamw(&mut bias, &gb, &mut mb, &mut vb, lr, cfg.wd, t);
        }
        for (k, (x, (_, y))) in xev.iter().zip(evals).enumerate() {
            let a = accs(x, y, &w, &bias);
            for h in 0..h_n {
                best[k][h] = best[k][h].max(a[h]);
            }
            last[k] = a;
        }
    }
    let ntr = n.min(8192);
    let final_train = accs(&xtr[..ntr * f], &ytr[..ntr * h_n], &w, &bias);
    ReadoutResult {
        final_acc: last,
        best_acc: best,
        final_train,
    }
}

fn adamw(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], lr: f32, wd: f32, t: i32) {
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let bc1 = 1.0 - b1.powi(t);
    let bc2s = (1.0 - b2.powi(t)).sqrt();
    p.par_iter_mut()
        .zip(g.par_iter())
        .zip(m.par_iter_mut().zip(v.par_iter_mut()))
        .for_each(|((pi, &gi), (mi, vi))| {
            *pi *= 1.0 - lr * wd;
            *mi = b1 * *mi + (1.0 - b1) * gi;
            *vi = b2 * *vi + (1.0 - b2) * gi * gi;
            *pi -= lr / bc1 * *mi / (vi.sqrt() / bc2s + eps);
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn learns_separable_problem() {
        let f = 4;
        let n = 1024;
        let mut x = vec![0f32; n * f];
        let mut y = vec![0i64; n * 2];
        for i in 0..n {
            let a = (i % 2) as f32;
            let b = ((i / 2) % 3) as f32;
            x[i * f] = a + 0.01 * (i % 7) as f32;
            x[i * f + 1] = b;
            x[i * f + 2] = (i % 5) as f32;
            x[i * f + 3] = 1.0;
            y[i * 2] = (i % 2) as i64;
            y[i * 2 + 1] = ((i / 2) % 3) as i64;
        }
        let r = train_readout(
            &x,
            &y,
            f,
            &[(&x, &y)],
            &[2, 3],
            &ReadoutCfg {
                epochs: 60,
                lr: 3e-2,
                ..Default::default()
            },
        );
        assert!(r.final_acc[0][0] > 0.99);
        assert!(r.final_acc[0][1] > 0.95, "{:?}", r.final_acc);
    }
}
