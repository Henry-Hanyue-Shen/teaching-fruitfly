//! Phase 2 / P1: fixed decoder, BPTT and local-rule training of the KC→MBON magnitudes inside the
//! full brain, and evaluation.

use crate::decoder_rng::{randn, Mt19937};
use crate::rate::{sigmoid, softplus, softplus_inv, Health, P1Brain, RunCfg, RunOut};
use crate::tasks::TaskData;
use anyhow::{ensure, Result};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;

/// A full-brain simulator backend (CPU reference or GPU).
pub trait Engine {
    type Tape;
    fn brain(&self) -> &P1Brain;
    fn set_plastic(&mut self, w: &[f32]) -> Result<()>;
    fn forward(&self, in_idx: &[usize], x: &[f32], b: usize, extra: &[&[usize]], stats: bool) -> Result<RunOut>;
    fn forward_tape(&self, in_idx: &[usize], x: &[f32], b: usize) -> Result<(RunOut, Self::Tape)>;
    fn backward(&self, tape: &Self::Tape, dl_dmbon: &[f32], sur_peak: f32) -> Result<Vec<f32>>;
    /// Preferred evaluation batch size.
    fn eval_batch(&self) -> usize;
}

pub struct CpuEngine {
    pub brain: P1Brain,
    pub cfg: RunCfg,
}

impl Engine for CpuEngine {
    type Tape = crate::rate::Tape;
    fn brain(&self) -> &P1Brain {
        &self.brain
    }
    fn set_plastic(&mut self, w: &[f32]) -> Result<()> {
        self.brain.set_plastic(w);
        Ok(())
    }
    fn forward(&self, in_idx: &[usize], x: &[f32], b: usize, extra: &[&[usize]], stats: bool) -> Result<RunOut> {
        Ok(self.brain.run(in_idx, x, b, &self.cfg, extra, stats, false).0)
    }
    fn forward_tape(&self, in_idx: &[usize], x: &[f32], b: usize) -> Result<(RunOut, Self::Tape)> {
        let (o, t) = self.brain.run(in_idx, x, b, &self.cfg, &[], false, true);
        Ok((o, t.expect("tape")))
    }
    fn backward(&self, tape: &Self::Tape, g: &[f32], sur_peak: f32) -> Result<Vec<f32>> {
        Ok(self.brain.backward(tape, g, sur_peak))
    }
    fn eval_batch(&self) -> usize {
        512
    }
}

/// Frozen MBON standardisation + fixed Gaussian `M -> C` matrix per head (never trained).
#[derive(Clone, Debug)]
pub struct FixedDecoder {
    pub mu: Vec<f32>,
    pub sd: Vec<f32>,
    /// Per head `[C x M]` row-major.
    pub d: Vec<Vec<f32>>,
    pub n_classes: Vec<usize>,
    pub m: usize,
}

impl FixedDecoder {
    /// Calibrate on `calib` MBON rates `[n x M]`: mean and unbiased SD (floored at 1 Hz); the
    /// Gaussian matrices come from seed `4242 + seed`.
    pub fn calibrate(calib: &[f32], m: usize, n_classes: &[usize], seed: u64) -> Self {
        let n = calib.len() / m;
        let mut mu = vec![0f64; m];
        for r in calib.chunks_exact(m) {
            for (a, &v) in mu.iter_mut().zip(r) {
                *a += v as f64;
            }
        }
        mu.iter_mut().for_each(|v| *v /= n as f64);
        let mut var = vec![0f64; m];
        for r in calib.chunks_exact(m) {
            for j in 0..m {
                let d = r[j] as f64 - mu[j];
                var[j] += d * d;
            }
        }
        let sd: Vec<f32> = var
            .iter()
            .map(|v| ((v / (n as f64 - 1.0)).sqrt() as f32).max(1.0))
            .collect();
        let mut g = Mt19937::new((4242 + seed) as u32);
        let scale = 3.0 / (m as f32).sqrt();
        let d = n_classes
            .iter()
            .map(|&c| randn(&mut g, c * m).into_iter().map(|v| v * scale).collect())
            .collect();
        Self {
            mu: mu.iter().map(|&v| v as f32).collect(),
            sd,
            d,
            n_classes: n_classes.to_vec(),
            m,
        }
    }

    fn z(&self, mbon: &[f32]) -> Vec<f32> {
        mbon.chunks_exact(self.m)
            .flat_map(|r| {
                r.iter()
                    .zip(&self.mu)
                    .zip(&self.sd)
                    .map(|((x, mu), sd)| (x - mu) / sd)
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Logits per head, `[b x C]`.
    pub fn logits(&self, mbon: &[f32]) -> Vec<Vec<f32>> {
        let z = self.z(mbon);
        let b = mbon.len() / self.m;
        self.d
            .iter()
            .zip(&self.n_classes)
            .map(|(d, &c)| {
                let mut out = vec![0f32; b * c];
                for s in 0..b {
                    let zs = &z[s * self.m..(s + 1) * self.m];
                    for k in 0..c {
                        let dk = &d[k * self.m..(k + 1) * self.m];
                        out[s * c + k] = zs.iter().zip(dk).map(|(a, b)| a * b).sum();
                    }
                }
                out
            })
            .collect()
    }

    /// Per-head accuracy (labels < 0 ignored; NaN if a head has no labels).
    pub fn acc(&self, mbon: &[f32], y: &[i64], h_n: usize) -> Vec<f64> {
        let lg = self.logits(mbon);
        let b = mbon.len() / self.m;
        (0..h_n)
            .map(|h| {
                let c = self.n_classes[h];
                let (mut ok, mut tot) = (0usize, 0usize);
                for s in 0..b {
                    let yy = y[s * h_n + h];
                    if yy < 0 {
                        continue;
                    }
                    tot += 1;
                    if argmax(&lg[h][s * c..(s + 1) * c]) == yy as usize {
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
    }

    /// Mean cross-entropy over heads with labels, and dL/dMBON `[b x M]`.
    pub fn loss_grad(&self, mbon: &[f32], y: &[i64], h_n: usize) -> (f64, Vec<f32>) {
        let lg = self.logits(mbon);
        let b = mbon.len() / self.m;
        let mut gz_m = vec![0f32; b * self.m];
        let mut loss = 0f64;
        let mut nh = 0usize;
        for h in 0..h_n {
            let c = self.n_classes[h];
            let valid: Vec<usize> = (0..b).filter(|&s| y[s * h_n + h] >= 0).collect();
            if valid.is_empty() {
                continue;
            }
            nh += 1;
            let nv = valid.len() as f32;
            let mut lh = 0f64;
            for &s in &valid {
                let row = &lg[h][s * c..(s + 1) * c];
                let p = softmax(row);
                let yy = y[s * h_n + h] as usize;
                lh -= (p[yy] as f64).max(1e-45).ln();
                for k in 0..c {
                    let gk = (p[k] - if k == yy { 1.0 } else { 0.0 }) / nv;
                    let dk = &self.d[h][k * self.m..(k + 1) * self.m];
                    for j in 0..self.m {
                        gz_m[s * self.m + j] += gk * dk[j];
                    }
                }
            }
            loss += lh / nv as f64;
        }
        let nh_f = nh.max(1) as f32;
        for s in 0..b {
            for j in 0..self.m {
                gz_m[s * self.m + j] /= self.sd[j] * nh_f;
            }
        }
        (loss / nh.max(1) as f64, gz_m)
    }

    /// Per-MBON-compartment DAN scalars, averaged over heads with a valid label:
    /// `da[s,m] = sum_c (onehot_c - p_c) D[c,m] / sd_m` (error-coded) and `us[s,m] = D[y,m]`.
    pub fn dan(&self, mbon: &[f32], y: &[i64], h_n: usize) -> (Vec<f32>, Vec<f32>) {
        let lg = self.logits(mbon);
        let b = mbon.len() / self.m;
        let m = self.m;
        let mut da = vec![0f32; b * m];
        let mut us = vec![0f32; b * m];
        for s in 0..b {
            let mut n = 0f32;
            for h in 0..h_n {
                let yy = y[s * h_n + h];
                if yy < 0 {
                    continue;
                }
                n += 1.0;
                let c = self.n_classes[h];
                let p = softmax(&lg[h][s * c..(s + 1) * c]);
                for k in 0..c {
                    let e = if k as i64 == yy { 1.0 } else { 0.0 } - p[k];
                    let dk = &self.d[h][k * m..(k + 1) * m];
                    for j in 0..m {
                        da[s * m + j] += e * dk[j] / self.sd[j];
                    }
                }
                let dy = &self.d[h][yy as usize * m..(yy as usize + 1) * m];
                for j in 0..m {
                    us[s * m + j] += dy[j];
                }
            }
            let n = n.max(1.0);
            for j in 0..m {
                da[s * m + j] /= n;
                us[s * m + j] /= n;
            }
        }
        (da, us)
    }
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

fn softmax(v: &[f32]) -> Vec<f32> {
    let mx = v.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f32> = v.iter().map(|x| (x - mx).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

/// Rows `[start, end)` of the task inputs.
pub fn rows(d: &TaskData, idx: &[usize]) -> (Vec<f32>, Vec<i64>) {
    let mut x = Vec::with_capacity(idx.len() * d.n_in);
    let mut y = Vec::with_capacity(idx.len() * d.n_heads);
    for &i in idx {
        x.extend_from_slice(&d.x[i * d.n_in..(i + 1) * d.n_in]);
        y.extend_from_slice(&d.y[i * d.n_heads..(i + 1) * d.n_heads]);
    }
    (x, y)
}

pub fn split(d: &TaskData, name: &str) -> (usize, usize) {
    d.splits
        .iter()
        .find(|s| s.0 == name)
        .map(|s| (s.1, s.2))
        .unwrap_or_else(|| panic!("no split {name}"))
}

/// Features of samples `idx` in evaluation batches: MBON `[n x M]`, KC `[n x K]` if requested,
/// extra readouts, and batch-mean health statistics.
pub struct Features {
    pub mbon: Vec<f32>,
    pub kc: Vec<f32>,
    pub extra: Vec<Vec<f32>>,
    pub health: Option<Health>,
}

pub fn features<E: Engine>(
    eng: &E,
    d: &TaskData,
    idx: &[usize],
    extra: &[&[usize]],
    keep_kc: bool,
    stats: bool,
) -> Result<Features> {
    let bs = eng.eval_batch();
    let mut f = Features {
        mbon: vec![],
        kc: vec![],
        extra: vec![vec![]; extra.len()],
        health: None,
    };
    let mut hs: Vec<Health> = vec![];
    for chunk in idx.chunks(bs) {
        let (x, _) = rows(d, chunk);
        let o = eng.forward(&d.in_idx, &x, chunk.len(), extra, stats)?;
        f.mbon.extend_from_slice(&o.mbon);
        if keep_kc {
            f.kc.extend_from_slice(&o.kc);
        }
        for (a, b) in f.extra.iter_mut().zip(o.extra) {
            a.extend_from_slice(&b);
        }
        if let Some(h) = o.stats {
            hs.push(h);
        }
    }
    if stats && !hs.is_empty() {
        let n = hs.len() as f64;
        f.health = Some(Health {
            frac_active: hs.iter().map(|h| h.frac_active).sum::<f64>() / n,
            max_rate: hs.iter().map(|h| h.max_rate).sum::<f64>() / n,
            frac_sat: hs.iter().map(|h| h.frac_sat).sum::<f64>() / n,
            settle_delta: hs.iter().map(|h| h.settle_delta).sum::<f64>() / n,
            active_kc: hs.iter().map(|h| h.active_kc).sum::<f64>() / n,
            active_mbon: hs.iter().map(|h| h.active_mbon).sum::<f64>() / n,
            nan: hs.iter().any(|h| h.nan),
        });
    }
    Ok(f)
}

#[derive(Clone, Debug, Serialize)]
pub struct SplitEval {
    pub acc: Vec<f64>,
    pub health: Option<Health>,
}

pub fn evaluate<E: Engine>(
    eng: &mut E,
    w: &[f32],
    dec: &FixedDecoder,
    d: &TaskData,
    sets: &[&str],
) -> Result<BTreeMap<String, SplitEval>> {
    eng.set_plastic(w)?;
    let mut out = BTreeMap::new();
    for &s in sets {
        let (a, b) = split(d, s);
        let idx: Vec<usize> = (a..b).collect();
        let f = features(eng, d, &idx, &[], false, true)?;
        let (_, y) = rows(d, &idx);
        out.insert(
            s.to_string(),
            SplitEval {
                acc: dec.acc(&f.mbon, &y, d.n_heads),
                health: f.health,
            },
        );
    }
    Ok(out)
}

/// Bias-corrected Adam (betas 0.9/0.999, eps 1e-8) with a cosine-annealed learning rate.
pub struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: u32,
    pub lr: f32,
}

impl Adam {
    pub fn new(n: usize, lr: f32) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
            lr,
        }
    }
    pub fn step(&mut self, theta: &mut [f32], g: &[f32], lr: f32) {
        self.t += 1;
        let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        let step = lr / bc1;
        let bc2s = bc2.sqrt();
        theta
            .par_iter_mut()
            .zip(self.m.par_iter_mut().zip(self.v.par_iter_mut()))
            .zip(g.par_iter())
            .for_each(|((th, (m, v)), &gi)| {
                *m = b1 * *m + (1.0 - b1) * gi;
                *v = b2 * *v + (1.0 - b2) * gi * gi;
                let denom = v.sqrt() / bc2s + eps;
                *th -= step * *m / denom;
            });
    }
}

/// Cosine annealing from `lr` to 0 over `steps` (value used at step k, before the k-th update).
pub fn cosine(lr: f32, k: usize, steps: usize) -> f32 {
    0.5 * lr * (1.0 + (std::f64::consts::PI * k as f64 / steps as f64).cos() as f32)
}

#[derive(Clone, Debug, Serialize)]
pub struct EpochLog {
    pub epoch: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train_loss: Option<f64>,
    pub val_acc: Vec<f64>,
    pub health: Option<Health>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grad_norm_last: Option<f64>,
    pub sec: f64,
}

pub struct BpttCfg {
    pub epochs: usize,
    pub bs: usize,
    pub lr: f32,
    pub l2log: f32,
    pub sur: f32,
}

/// BPTT through the full recurrent brain with Adam on `theta` (`w = softplus(theta)`).
/// `perms[ep]` is the training-order permutation of epoch `ep` (indices relative to the train
/// split start).
#[allow(clippy::too_many_arguments)]
pub fn train_bptt<E: Engine>(
    eng: &mut E,
    d: &TaskData,
    y_train: &[i64],
    dec: &FixedDecoder,
    w0: &[f32],
    w_init: &[f32],
    cfg: &BpttCfg,
    perms: &[Vec<usize>],
    log: &mut dyn FnMut(&EpochLog),
) -> Result<(Vec<f32>, Vec<EpochLog>)> {
    let (tr0, tr1) = split(d, "train");
    let n = tr1 - tr0;
    let steps = cfg.epochs * n.div_ceil(cfg.bs);
    let mut theta: Vec<f32> = w_init.iter().map(|&c| softplus_inv(c)).collect();
    let mut opt = Adam::new(theta.len(), cfg.lr);
    let lw0: Vec<f32> = w0.iter().map(|v| v.ln()).collect();
    let mut hist = vec![];
    let mut k = 0usize;
    let ep_n = theta.len() as f32;
    for ep in 0..cfg.epochs {
        let t0 = std::time::Instant::now();
        let perm = &perms[ep];
        ensure!(perm.len() == n);
        let mut losses = vec![];
        let mut gnorm = 0f64;
        for chunk in perm.chunks(cfg.bs) {
            let idx: Vec<usize> = chunk.iter().map(|&i| i + tr0).collect();
            let w: Vec<f32> = theta.iter().map(|&t| softplus(t)).collect();
            eng.set_plastic(&w)?;
            let (x, _) = rows(d, &idx);
            let y: Vec<i64> = idx
                .iter()
                .flat_map(|&i| y_train[i * d.n_heads..(i + 1) * d.n_heads].to_vec())
                .collect();
            let (o, tape) = eng.forward_tape(&d.in_idx, &x, idx.len())?;
            let (l, g) = dec.loss_grad(&o.mbon, &y, d.n_heads);
            let gw = eng.backward(&tape, &g, cfg.sur)?;
            drop(tape);
            gnorm = gw.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
            let gtheta: Vec<f32> = (0..theta.len())
                .map(|e| {
                    let wd = w[e];
                    let reg = cfg.l2log * 2.0 * ((wd + 1e-6).ln() - lw0[e]) / (wd + 1e-6) / ep_n;
                    (gw[e] + reg) * sigmoid(theta[e])
                })
                .collect();
            ensure!(gtheta.iter().all(|v| v.is_finite()), "non-finite gradient");
            let lr = cosine(cfg.lr, k, steps);
            opt.step(&mut theta, &gtheta, lr);
            k += 1;
            losses.push(l);
        }
        let w: Vec<f32> = theta.iter().map(|&t| softplus(t)).collect();
        let va = evaluate(eng, &w, dec, d, &["val"])?.remove("val").unwrap();
        let e = EpochLog {
            epoch: ep,
            train_loss: Some(losses.iter().sum::<f64>() / losses.len() as f64),
            val_acc: va.acc,
            health: va.health,
            grad_norm_last: Some(gnorm),
            sec: t0.elapsed().as_secs_f64(),
        };
        log(&e);
        hist.push(e);
    }
    Ok((theta.iter().map(|&t| softplus(t)).collect(), hist))
}

pub const WMAX: f32 = 200.0;

/// Local-rule update function: per-synapse inputs `[b x Ep]` → batch-mean update `[Ep]`.
pub type RuleFn<'a> = dyn Fn(&[f32], &[f32], &[f32], &[f32], &[f32], &[f32], usize, usize) -> Vec<f32> + 'a;

pub struct RuleCfg {
    pub epochs: usize,
    pub bs: usize,
    pub eta: f32,
    pub decay: f32,
    pub cos: bool,
    /// Number of training samples used (from the start of the train split).
    pub n_train: Option<usize>,
}

/// Online learning with a local rule: `w <- clip(w + eta*sched*mean_b rule - decay*(w-w0), 0, WMAX)`.
#[allow(clippy::too_many_arguments)]
pub fn train_rule<E: Engine>(
    eng: &mut E,
    d: &TaskData,
    y_train: &[i64],
    dec: &FixedDecoder,
    w0: &[f32],
    rule: &RuleFn,
    cfg: &RuleCfg,
    perms: &[Vec<usize>],
    eval_val: bool,
    log: &mut dyn FnMut(&EpochLog),
) -> Result<(Vec<f32>, Vec<EpochLog>)> {
    let (tr0, tr1) = split(d, "train");
    let n = cfg.n_train.unwrap_or(tr1 - tr0);
    let steps = cfg.epochs * n.div_ceil(cfg.bs);
    let br = eng.brain();
    let ek = br.ek.clone();
    let em = br.em.clone();
    let k_n = br.sets.kc.len();
    let m_n = br.sets.mbon.len();
    let ep = ek.len();
    let mut w = w0.to_vec();
    let mut hist = vec![];
    let mut k = 0usize;
    for e in 0..cfg.epochs {
        let t0 = std::time::Instant::now();
        let perm = &perms[e];
        ensure!(perm.len() == n);
        for chunk in perm.chunks(cfg.bs) {
            let idx: Vec<usize> = chunk.iter().map(|&i| i + tr0).collect();
            let b = idx.len();
            eng.set_plastic(&w)?;
            let (x, _) = rows(d, &idx);
            let y: Vec<i64> = idx
                .iter()
                .flat_map(|&i| y_train[i * d.n_heads..(i + 1) * d.n_heads].to_vec())
                .collect();
            let o = eng.forward(&d.in_idx, &x, b, &[], false)?;
            let (da, us) = dec.dan(&o.mbon, &y, d.n_heads);
            let mut pre = vec![0f32; b * ep];
            let mut post = vec![0f32; b * ep];
            let mut dae = vec![0f32; b * ep];
            let mut use_ = vec![0f32; b * ep];
            pre.par_chunks_mut(ep)
                .zip(post.par_chunks_mut(ep))
                .zip(dae.par_chunks_mut(ep).zip(use_.par_chunks_mut(ep)))
                .enumerate()
                .for_each(|(s, ((pr, po), (dd, uu)))| {
                    for e in 0..ep {
                        let kk = ek[e] as usize;
                        let mm = em[e] as usize;
                        pr[e] = o.kc[s * k_n + kk] / 100.0;
                        po[e] = o.mbon[s * m_n + mm] / 100.0;
                        dd[e] = da[s * m_n + mm];
                        uu[e] = us[s * m_n + mm];
                    }
                });
            let sched = if cfg.cos {
                0.5 * (1.0 + (std::f64::consts::PI * k as f64 / steps as f64).cos() as f32)
            } else {
                1.0
            };
            k += 1;
            let dw = rule(&w, w0, &pre, &post, &dae, &use_, b, ep);
            w.par_iter_mut()
                .zip(dw.par_iter())
                .zip(w0.par_iter())
                .for_each(|((wi, &dwi), &w0i)| {
                    *wi = (*wi + cfg.eta * sched * dwi - cfg.decay * (*wi - w0i)).clamp(0.0, WMAX);
                });
        }
        let (val_acc, health) = if eval_val {
            let va = evaluate(eng, &w, dec, d, &["val"])?.remove("val").unwrap();
            (va.acc, va.health)
        } else {
            (vec![], None)
        };
        let l = EpochLog {
            epoch: e,
            train_loss: None,
            val_acc,
            health,
            grad_norm_last: None,
            sec: t0.elapsed().as_secs_f64(),
        };
        log(&l);
        hist.push(l);
    }
    Ok((w, hist))
}

/// Average ranks (ties share the mean rank), as used by Spearman's correlation.
fn ranks(v: &[f32]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap());
    let mut r = vec![0f64; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            r[k] = avg;
        }
        i = j + 1;
    }
    r
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma).powi(2);
        sbb += (y - mb).powi(2);
    }
    sab / (saa * sbb).sqrt()
}

pub fn spearman(a: &[f32], b: &[f32]) -> f64 {
    pearson(&ranks(a), &ranks(b))
}

#[derive(Clone, Debug, Serialize)]
pub struct WeightStats {
    pub drift_rel_l2: f64,
    pub min_w: f64,
    pub max_w: f64,
    #[serde(rename = "frac_zero(<1e-3)")]
    pub frac_zero: f64,
    pub mean_w: f64,
    pub spearman_w_vs_w0: f64,
    pub spearman_w_vs_true_counts: Option<f64>,
    pub sign_violations: usize,
    pub nan: bool,
}

pub fn weight_stats(w: &[f32], w0: &[f32], orig: &[f32]) -> WeightStats {
    let num: f64 = w.iter().zip(w0).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    let den: f64 = w0.iter().map(|b| (*b as f64).powi(2)).sum();
    WeightStats {
        drift_rel_l2: (num / den).sqrt(),
        min_w: w.iter().cloned().fold(f32::MAX, f32::min) as f64,
        max_w: w.iter().cloned().fold(f32::MIN, f32::max) as f64,
        frac_zero: w.iter().filter(|&&v| v < 1e-3).count() as f64 / w.len() as f64,
        mean_w: w.iter().map(|&v| v as f64).sum::<f64>() / w.len() as f64,
        spearman_w_vs_w0: spearman(w, w0),
        spearman_w_vs_true_counts: (orig.len() == w.len()).then(|| spearman(w, orig)),
        sign_violations: w.iter().filter(|&&v| v < 0.0).count(),
        nan: w.iter().any(|v| v.is_nan()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spearman_ties() {
        let a = [1.0, 2.0, 2.0, 3.0];
        let b = [1.0, 2.0, 3.0, 4.0];
        assert!((spearman(&a, &b) - 0.9486832980505138).abs() < 1e-12);
    }

    #[test]
    fn decoder_grad_matches_finite_difference() {
        let m = 16;
        let calib: Vec<f32> = (0..64 * m).map(|i| ((i * 37) % 23) as f32).collect();
        let dec = FixedDecoder::calibrate(&calib, m, &[3, 2], 0);
        let mbon: Vec<f32> = (0..4 * m).map(|i| ((i * 13) % 17) as f32 * 0.7).collect();
        let y = vec![0, 1, 2, -1, 1, 0, -1, -1];
        let (l, g) = dec.loss_grad(&mbon, &y, 2);
        for j in [0usize, 5, 17, 40, 63] {
            let mut p = mbon.clone();
            p[j] += 1e-2;
            let mut q = mbon.clone();
            q[j] -= 1e-2;
            let fd = (dec.loss_grad(&p, &y, 2).0 - dec.loss_grad(&q, &y, 2).0) / 2e-2;
            assert!((fd - g[j] as f64).abs() < 1e-3, "{j}: {fd} vs {}", g[j]);
        }
        assert!(l.is_finite());
        // da is exactly -dL/dmbon per head when every head is labelled
        let y1 = vec![0, 1, 2, 0, 1, 1, 0, 0];
        let (_, g1) = dec.loss_grad(&mbon, &y1, 2);
        let (da, _) = dec.dan(&mbon, &y1, 2);
        // loss_grad averages over samples and heads; dan averages over heads only
        for s in 0..4 {
            for j in 0..m {
                let a = da[s * m + j];
                let b = -g1[s * m + j] * 4.0;
                assert!((a - b).abs() < 1e-4, "{a} vs {b}");
            }
        }
    }
}
