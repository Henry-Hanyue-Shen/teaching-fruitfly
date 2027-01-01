//! Full-brain mean-field rate model with trainable KC→MBON synapses (Phase 2, P1).
//!
//! Model (identical to the milestone rate model):
//! - `mu_i = sum_j W_ij r_j`, `W_ij = sign_j * count_ij * W_SYN * TAU_S * gain` (mV per Hz).
//! - `f(mu)` is the deterministic steady-state LIF f–I curve: 0 for `mu <= THETA`, else
//!   `1 / (T_REF + TAU_M ln(mu / (mu - THETA)))` (Hz, at most 455 Hz).
//! - Leaky Euler `r <- r + (dt/TAU_M) (f(mu) - r)`, dt = 4 ms, T = 100 steps; input neurons are
//!   clamped to the stimulus after every step. Features are the time-mean of `r` over the second
//!   half of the run (steps `t >= T/2`, after the update).
//!
//! The plastic set P1 is every KC→MBON edge of the full graph (KC/MBON = the old mushroom-body
//! sets). Its magnitudes `w_e` (synapse-count units) are external parameters; all other edges,
//! all topology and all signs are frozen. `w = counts` reproduces the frozen brain exactly.
//!
//! State layout is neuron-major with the batch contiguous: `r[i * b + s]`.

use crate::connectome::Connectome;
use anyhow::{ensure, Result};
use rayon::prelude::*;

pub const TAU_S: f32 = 0.005;
pub const TAU_M: f32 = 0.020;
pub const T_REF: f32 = 0.0022;
pub const THETA: f32 = 7.0;
pub const W_SYN: f32 = 0.275;
/// Model units per synapse: mean depolarisation (mV) per presynaptic Hz per synapse.
pub const U: f32 = W_SYN * TAU_S;

/// Steady-state LIF f–I curve (Hz) of mean input `mu` (mV).
#[inline]
pub fn f_i(mu: f32) -> f32 {
    if mu > THETA {
        let m = mu.max(THETA + 1e-4);
        1.0 / (T_REF + TAU_M * (m / (m - THETA)).ln())
    } else {
        0.0
    }
}

/// d f / d mu (Hz/mV) used by the adjoint: exact above threshold, clipped at `dmax` near the
/// log singularity; below threshold a fast-sigmoid surrogate `sur_peak / (1 + (THETA-mu)/width)^2`.
#[inline]
pub fn f_prime(mu: f32, sur_peak: f32, sur_width: f32, dmax: f32) -> f32 {
    if mu > THETA {
        let m = mu.max(THETA + 1e-3);
        let l = (m / (m - THETA)).ln();
        let f = 1.0 / (T_REF + TAU_M * l);
        (f * f * TAU_M * THETA / (m * (m - THETA))).min(dmax)
    } else {
        let q = 1.0 + (THETA - mu).max(0.0) / sur_width;
        sur_peak / (q * q)
    }
}

/// Inverse softplus used for the counts initialisation `theta = softplus^-1(count)`.
pub fn softplus_inv(c: f32) -> f32 {
    let c = c as f64;
    if c > 20.0 {
        c as f32
    } else {
        (c.max(1e-6).exp_m1()).ln() as f32
    }
}

pub fn softplus(x: f32) -> f32 {
    // softplus with beta 1; linear above 20
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// How the initial magnitudes of the plastic edges are chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Init {
    /// FlyWire synapse counts (Shiu weights at initialisation).
    Counts,
    /// Same edges and signs; counts permuted across the plastic edges.
    RandMag,
    /// Same KC out-edges and counts; MBON targets permuted within the KC→MBON block,
    /// duplicates merged (not degree preserving).
    Rewire,
}

impl std::str::FromStr for Init {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "counts" => Init::Counts,
            "randmag" => Init::RandMag,
            "rewire" => Init::Rewire,
            _ => anyhow::bail!("unknown init {s}"),
        })
    }
}

/// Compressed sparse rows: `row` receives `sum_k val[k] * x[col[k]]`.
#[derive(Clone, Debug, Default)]
pub struct Csr {
    pub offsets: Vec<usize>,
    pub cols: Vec<u32>,
    pub vals: Vec<f32>,
}

impl Csr {
    fn from_triplets(n: usize, rows: &[u32], cols: &[u32], vals: &[f32]) -> (Self, Vec<usize>) {
        let mut offsets = vec![0usize; n + 1];
        for &r in rows {
            offsets[r as usize + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut cursor = offsets.clone();
        let mut c = vec![0u32; rows.len()];
        let mut v = vec![0f32; rows.len()];
        let mut slot = vec![0usize; rows.len()];
        for k in 0..rows.len() {
            let r = rows[k] as usize;
            let p = cursor[r];
            cursor[r] += 1;
            c[p] = cols[k];
            v[p] = vals[k];
            slot[k] = p;
        }
        (
            Self {
                offsets,
                cols: c,
                vals: v,
            },
            slot,
        )
    }

    /// `y[i, :] = sum_k val[k] * x[col[k], :]` for batch width `b` (neuron-major layout).
    pub fn spmm(&self, x: &[f32], y: &mut [f32], b: usize) {
        y.par_chunks_mut(b).enumerate().for_each(|(i, yi)| {
            yi.fill(0.0);
            for k in self.offsets[i]..self.offsets[i + 1] {
                let v = self.vals[k];
                let j = self.cols[k] as usize;
                let xj = &x[j * b..(j + 1) * b];
                for (o, &xv) in yi.iter_mut().zip(xj) {
                    *o += v * xv;
                }
            }
        });
    }
}

/// Neuron sets used by the Phase-2 experiments (full-brain indices).
#[derive(Clone, Debug)]
pub struct Sets {
    /// 685 ALPN in the old model's index order (input neurons).
    pub alpn: Vec<usize>,
    pub kc: Vec<usize>,
    pub mbon: Vec<usize>,
    pub dn: Vec<usize>,
    pub central: Vec<usize>,
}

/// The full brain with a plastic KC→MBON block.
pub struct P1Brain {
    pub n: usize,
    pub gain: f32,
    pub sets: Sets,
    /// Plastic edges: KC position (into `sets.kc`) and MBON position (into `sets.mbon`).
    pub ek: Vec<u32>,
    pub em: Vec<u32>,
    /// Initial magnitudes (count units) for this init.
    pub w0: Vec<f32>,
    /// FlyWire counts of the plastic edges in original edge order (before any permutation).
    pub counts_orig: Vec<f32>,
    pub e_frozen: usize,
    /// Incoming CSR (rows = post) of all edges incl. plastic ones; plastic values are overwritten
    /// by `set_plastic`.
    w: Csr,
    /// Outgoing CSR (rows = pre), the transpose, for the adjoint.
    wt: Csr,
    slot_w: Vec<usize>,
    slot_wt: Vec<usize>,
    is_input: Vec<bool>,
}

/// Run outputs: time-mean features.
#[derive(Clone, Debug, Default)]
pub struct RunOut {
    pub b: usize,
    /// `[b x K]` row-major (sample-major), KC time-mean rates.
    pub kc: Vec<f32>,
    /// `[b x M]` MBON time-mean rates.
    pub mbon: Vec<f32>,
    /// Extra readouts `[b x n_set]` in the order requested.
    pub extra: Vec<Vec<f32>>,
    pub stats: Option<Health>,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Health {
    pub frac_active: f64,
    pub max_rate: f64,
    pub frac_sat: f64,
    pub settle_delta: f64,
    #[serde(rename = "active_KC")]
    pub active_kc: f64,
    #[serde(rename = "active_MBON")]
    pub active_mbon: f64,
    pub nan: bool,
}

/// Tape of a forward pass for the adjoint.
pub struct Tape {
    pub b: usize,
    pub t: usize,
    /// `mu_t` for every step, neuron-major `[N x b]`.
    pub mu: Vec<Vec<f32>>,
    /// KC rates `r_t[kc]` that produced `mu_t`, `[K x b]`.
    pub rk: Vec<Vec<f32>>,
    pub nacc: usize,
    pub a: f32,
}

pub struct RunCfg {
    pub t: usize,
    pub dt: f32,
}

impl Default for RunCfg {
    fn default() -> Self {
        Self { t: 100, dt: 0.004 }
    }
}

impl P1Brain {
    /// Construct a completely frozen graph from `(pre, post, weight)` triplets. Weights are
    /// already in mV/Hz. Self-loops remain; duplicate coordinates are summed in input order,
    /// then incoming columns are sorted. No edges belong to the plastic block.
    pub fn from_frozen_edges(n: usize, sets: Sets, gain: f32, mut edges: Vec<(u32, u32, f32)>) -> Result<Self> {
        ensure!(n > 0 && gain.is_finite(), "invalid frozen graph dimensions/gain");
        ensure!(
            edges
                .iter()
                .all(|&(a, b, w)| (a as usize) < n && (b as usize) < n && w.is_finite()),
            "invalid frozen edge"
        );
        ensure!(
            [&sets.alpn, &sets.kc, &sets.mbon, &sets.dn, &sets.central]
                .iter()
                .all(|s| s.iter().all(|&i| i < n)),
            "invalid neuron set"
        );
        edges.sort_by_key(|&(pre, post, _)| (post, pre));
        let (mut rows, mut cols, mut vals): (Vec<u32>, Vec<u32>, Vec<f32>) = (Vec::new(), Vec::new(), Vec::new());
        for (pre, post, weight) in edges {
            if rows.last() == Some(&post) && cols.last() == Some(&pre) {
                *vals.last_mut().unwrap() += weight;
            } else {
                rows.push(post);
                cols.push(pre);
                vals.push(weight);
            }
        }
        let (w, _) = Csr::from_triplets(n, &rows, &cols, &vals);
        let (wt, _) = Csr::from_triplets(n, &cols, &rows, &vals);
        let mut is_input = vec![false; n];
        for &i in &sets.alpn {
            is_input[i] = true;
        }
        Ok(Self {
            n,
            gain,
            sets,
            ek: vec![],
            em: vec![],
            w0: vec![],
            counts_orig: vec![],
            e_frozen: vals.len(),
            w,
            wt,
            slot_w: vec![],
            slot_wt: vec![],
            is_input,
        })
    }

    /// Build from the connectome. `rng_seed` drives the randmag/rewire permutations; use
    /// [`permute`] semantics from the caller if exact reference permutations are required.
    pub fn new(con: &Connectome, sets: Sets, init: Init, gain: f32, perm: Option<&[usize]>) -> Result<Self> {
        let n = con.neurons.len();
        let mut cls = vec![0u8; n];
        for &i in &sets.alpn {
            cls[i] = 1;
        }
        for &i in &sets.kc {
            cls[i] = 2;
        }
        for &i in &sets.mbon {
            cls[i] = 3;
        }
        let mut kpos = vec![u32::MAX; n];
        for (p, &i) in sets.kc.iter().enumerate() {
            kpos[i] = p as u32;
        }
        let mut mpos = vec![u32::MAX; n];
        for (p, &i) in sets.mbon.iter().enumerate() {
            mpos[i] = p as u32;
        }
        // Frozen edges + plastic edges in edge order (sorted by pre, post).
        let (mut fr, mut fc, mut fv) = (Vec::new(), Vec::new(), Vec::new());
        let (mut ek, mut em, mut c0) = (Vec::new(), Vec::new(), Vec::new());
        for pre in 0..n {
            for e in con.outgoing(pre) {
                let post = e.post as usize;
                if cls[pre] == 2 && cls[post] == 3 {
                    ensure!(e.sign > 0, "KC->MBON expected excitatory");
                    ek.push(kpos[pre]);
                    em.push(mpos[post]);
                    c0.push(e.syn_count as f32);
                } else {
                    fr.push(post as u32);
                    fc.push(pre as u32);
                    fv.push(e.sign as f32 * e.syn_count as f32 * U * gain);
                }
            }
        }
        let counts_orig = c0.clone();
        match init {
            Init::Counts => {}
            Init::RandMag => {
                let p = perm.ok_or_else(|| anyhow::anyhow!("randmag needs a permutation"))?;
                ensure!(p.len() == c0.len());
                c0 = p.iter().map(|&i| counts_orig[i]).collect();
            }
            Init::Rewire => {
                let p = perm.ok_or_else(|| anyhow::anyhow!("rewire needs a permutation"))?;
                ensure!(p.len() == em.len());
                let em_p: Vec<u32> = p.iter().map(|&i| em[i]).collect();
                // merge duplicates: key = ek*1000+em, np.unique order (sorted by key);
                // first occurrence's position defines the output order of np.unique(return_index)
                let mut keyed: Vec<(u64, usize)> = ek
                    .iter()
                    .zip(&em_p)
                    .enumerate()
                    .map(|(i, (&k, &m))| (k as u64 * 1000 + m as u64, i))
                    .collect();
                keyed.sort();
                let (mut nek, mut nem, mut nc) = (Vec::new(), Vec::new(), Vec::new());
                let mut i = 0;
                while i < keyed.len() {
                    let key = keyed[i].0;
                    let mut sum = 0f64;
                    let first = keyed[i].1;
                    while i < keyed.len() && keyed[i].0 == key {
                        sum += c0[keyed[i].1] as f64;
                        i += 1;
                    }
                    nek.push(ek[first]);
                    nem.push(em_p[first]);
                    nc.push(sum as f32);
                }
                ek = nek;
                em = nem;
                c0 = nc;
            }
        }
        let e_frozen = fr.len();
        // Append plastic edges.
        let np_ = ek.len();
        for k in 0..np_ {
            fr.push(sets.mbon[em[k] as usize] as u32);
            fc.push(sets.kc[ek[k] as usize] as u32);
            fv.push(c0[k] * U * gain);
        }
        let (w, slot_all) = Csr::from_triplets(n, &fr, &fc, &fv);
        let (wt, slot_all_t) = Csr::from_triplets(n, &fc, &fr, &fv);
        let slot_w = slot_all[e_frozen..].to_vec();
        let slot_wt = slot_all_t[e_frozen..].to_vec();
        let mut is_input = vec![false; n];
        for &i in &sets.alpn {
            is_input[i] = true;
        }
        Ok(Self {
            n,
            gain,
            sets,
            ek,
            em,
            w0: c0,
            counts_orig,
            e_frozen,
            w,
            wt,
            slot_w,
            slot_wt,
            is_input,
        })
    }

    /// Incoming/outgoing CSR and plastic-edge slots, in plastic parameter order.
    pub fn csr(&self) -> (&Csr, &Csr, &[usize], &[usize]) {
        (&self.w, &self.wt, &self.slot_w, &self.slot_wt)
    }

    /// Frozen input mask used by the adjoint.
    pub fn input_mask(&self) -> &[bool] {
        &self.is_input
    }

    pub fn n_plastic(&self) -> usize {
        self.ek.len()
    }

    /// Install plastic magnitudes `w` (count units).
    pub fn set_plastic(&mut self, w: &[f32]) {
        assert_eq!(w.len(), self.ek.len());
        let s = U * self.gain;
        for (k, &wk) in w.iter().enumerate() {
            self.w.vals[self.slot_w[k]] = wk * s;
            self.wt.vals[self.slot_wt[k]] = wk * s;
        }
    }

    /// Forward pass for a batch. `x` is `[b x n_in]` (Hz) for `in_idx` input neurons.
    /// `extra` lists extra readout sets. With `tape`, returns the tape for the adjoint.
    pub fn run(
        &self,
        in_idx: &[usize],
        x: &[f32],
        b: usize,
        cfg: &RunCfg,
        extra: &[&[usize]],
        stats: bool,
        tape: bool,
    ) -> (RunOut, Option<Tape>) {
        let n = self.n;
        let n_in = in_idx.len();
        assert_eq!(x.len(), b * n_in);
        let a = cfg.dt / TAU_M;
        let mut r = vec![0f32; n * b];
        let clamp = |r: &mut [f32]| {
            for (c, &i) in in_idx.iter().enumerate() {
                for s in 0..b {
                    r[i * b + s] = x[s * n_in + c];
                }
            }
        };
        clamp(&mut r);
        let mut acc = vec![0f32; n * b];
        let mut mu = vec![0f32; n * b];
        let mut nacc = 0usize;
        let mut tmu = Vec::new();
        let mut trk = Vec::new();
        for t in 0..cfg.t {
            self.w.spmm(&r, &mut mu, b);
            if tape {
                tmu.push(mu.clone());
                let mut rk = vec![0f32; self.sets.kc.len() * b];
                for (p, &i) in self.sets.kc.iter().enumerate() {
                    rk[p * b..(p + 1) * b].copy_from_slice(&r[i * b..(i + 1) * b]);
                }
                trk.push(rk);
            }
            let accumulate = t >= cfg.t / 2;
            r.par_chunks_mut(b).zip(mu.par_chunks(b)).for_each(|(ri, mi)| {
                for s in 0..b {
                    ri[s] += a * (f_i(mi[s]) - ri[s]);
                }
            });
            clamp(&mut r);
            if accumulate {
                acc.par_chunks_mut(b).zip(r.par_chunks(b)).for_each(|(ai, ri)| {
                    for s in 0..b {
                        ai[s] += ri[s];
                    }
                });
                nacc += 1;
            }
        }
        let inv = 1.0 / nacc as f32;
        acc.par_iter_mut().for_each(|v| *v *= inv);
        let gather = |set: &[usize]| -> Vec<f32> {
            let m = set.len();
            let mut out = vec![0f32; b * m];
            for (p, &i) in set.iter().enumerate() {
                for s in 0..b {
                    out[s * m + p] = acc[i * b + s];
                }
            }
            out
        };
        let mut out = RunOut {
            b,
            kc: gather(&self.sets.kc),
            mbon: gather(&self.sets.mbon),
            extra: extra.iter().map(|s| gather(s)).collect(),
            stats: None,
        };
        if stats {
            let tot = (n * b) as f64;
            let frac_active = acc.par_iter().filter(|&&v| v > 0.5).count() as f64 / tot;
            let max_rate = acc.par_iter().cloned().reduce(|| f32::MIN, f32::max) as f64;
            let frac_sat = acc.par_iter().filter(|&&v| v > 400.0).count() as f64 / tot;
            let settle_delta = r
                .par_iter()
                .zip(acc.par_iter())
                .map(|(x, y)| (x - y).abs() as f64)
                .sum::<f64>()
                / tot;
            let frac = |v: &[f32]| v.iter().filter(|&&x| x > 0.5).count() as f64 / v.len() as f64;
            out.stats = Some(Health {
                frac_active,
                max_rate,
                frac_sat,
                settle_delta,
                active_kc: frac(&out.kc),
                active_mbon: frac(&out.mbon),
                nan: acc.par_iter().any(|v| v.is_nan()),
            });
        }
        let tp = tape.then_some(Tape {
            b,
            t: cfg.t,
            mu: tmu,
            rk: trk,
            nacc,
            a,
        });
        (out, tp)
    }

    /// Discrete adjoint of [`run`]: given dL/d(time-mean MBON) `[b x M]`, returns dL/dw `[Ep]`
    /// in count units.
    pub fn backward(&self, tape: &Tape, dl_dmbon: &[f32], sur_peak: f32) -> Vec<f32> {
        let n = self.n;
        let b = tape.b;
        let m = self.sets.mbon.len();
        let k_n = self.sets.kc.len();
        let mut c = vec![0f32; n * b];
        let inv = 1.0 / tape.nacc as f32;
        for (p, &i) in self.sets.mbon.iter().enumerate() {
            for s in 0..b {
                c[i * b + s] = dl_dmbon[s * m + p] * inv;
            }
        }
        let mut g = vec![0f32; n * b];
        let mut h = vec![0f32; n * b];
        let mut gw = vec![0f32; n * b];
        // gradient on the dense (mbon, kc) pairs of plastic edges, accumulated per edge
        let ep = self.ek.len();
        let mut gp = vec![0f64; ep];
        let a = tape.a;
        for s_ in (1..=tape.t).rev() {
            let step = s_ - 1;
            let add_c = step >= tape.t / 2;
            let mu = &tape.mu[step];
            g.par_chunks_mut(b)
                .zip(h.par_chunks_mut(b))
                .zip(c.par_chunks(b).zip(mu.par_chunks(b)))
                .enumerate()
                .for_each(|(i, ((gi, hi), (ci, mi)))| {
                    if add_c {
                        for s in 0..b {
                            gi[s] += ci[s];
                        }
                    }
                    if self.is_input[i] {
                        gi.fill(0.0);
                    }
                    for s in 0..b {
                        hi[s] = a * f_prime(mi[s], sur_peak, 1.0, 50.0) * gi[s];
                    }
                });
            // gP[e] += sum_s h[mbon_e, s] * rk[kc_e, s]
            let rk = &tape.rk[step];
            gp.par_iter_mut().enumerate().for_each(|(e, ge)| {
                let hm = &h[self.sets.mbon[self.em[e] as usize] * b..][..b];
                let rr = &rk[self.ek[e] as usize * b..][..b];
                let mut acc = 0f32;
                for s in 0..b {
                    acc += hm[s] * rr[s];
                }
                *ge += acc as f64;
            });
            // g_new = (1-a) g + W^T h (W^T includes the plastic edges)
            self.wt.spmm(&h, &mut gw, b);
            g.par_iter_mut()
                .zip(gw.par_iter())
                .for_each(|(gi, &wi)| *gi = (1.0 - a) * *gi + wi);
        }
        let _ = k_n;
        let s = U * self.gain;
        gp.iter().map(|&v| v as f32 * s).collect()
    }
}
