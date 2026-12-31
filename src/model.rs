//! Fixed-connectome rate model: ALPN drive -> frozen ALPN->KC -> KC f-I -> plastic KC->MBON -> MBON
//! f-I -> frozen standardisation -> FIXED (never trained) Gaussian decoder.
//!
//! Units follow the Shiu et al. (2024) leaky integrate-and-fire model, used here as a steady-state
//! rate surrogate (not spiking): `f(g) = 1000 / (t_rfc + tau_m * ln(g / (g - theta)))` Hz for
//! `g > theta` (mV of constant synaptic drive), else 0.

use crate::flywire::{Connectome, Projection};
use rayon::prelude::*;
use serde::Serialize;

/// Rheobase (mV): v_th - v_0 = -45 - (-52).
pub const THETA: f32 = 7.0;
/// Membrane time constant (ms).
pub const TAU_M: f32 = 20.0;
/// Refractory period (ms).
pub const T_RFC: f32 = 2.2;
/// mV per signed synapse.
pub const W_SYN: f32 = 0.275;
/// Synaptic time constant (ms).
pub const TAU_SYN: f32 = 5.0;
/// Numerical floor above theta used by the reference implementation.
pub const EPS: f32 = 0.02;
/// Fixed ALPN->KC gain (drive in [0,1] -> mV).
pub const ALPN_KC_GAIN: f32 = 0.15;
/// KC->MBON initial weight per synapse: W_SYN * TAU_SYN / 1000.
pub const KC_MBON_INIT_SCALE: f32 = W_SYN * TAU_SYN / 1000.0;

/// Steady-state LIF rate (Hz) for drive `g` (mV).
#[inline]
pub fn lif_rate(g: f32) -> f32 {
    if g > THETA {
        let gp = g.max(THETA + EPS);
        1000.0 / (T_RFC + TAU_M * (gp / (gp - THETA)).ln())
    } else {
        0.0
    }
}

/// Rate and two derivatives w.r.t. `g`:
/// * `exact`: the derivative autograd sees in the reference (zero where the `THETA+EPS` floor clamps),
/// * `local`: the closed-form f' used by the local three-factor rule (evaluated at the floored drive).
#[inline]
pub fn lif_rate_and_derivs(g: f32) -> (f32, f32, f32) {
    if g > THETA {
        let gp = g.max(THETA + EPS);
        let t = T_RFC + TAU_M * (gp / (gp - THETA)).ln();
        let r = 1000.0 / t;
        let fp = 1000.0 * TAU_M * THETA / (t * t * gp * (gp - THETA));
        let exact = if g >= THETA + EPS { fp } else { 0.0 };
        (r, exact, fp)
    } else {
        (0.0, 0.0, 0.0)
    }
}

/// KC response function used to build the frozen KC code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum KcResponse {
    /// Shiu f-I nonlinearity (sparse thresholded expansion) - the real model.
    Lif,
    /// Ablation: KC "rate" = 5 * max(0, drive), i.e. the f-I threshold removed.
    Linear,
}

/// Frozen ALPN->KC layer in compressed rows (one row per KC).
#[derive(Clone, Debug)]
pub struct AlpnKcLayer {
    pub n_alpn: usize,
    pub n_kc: usize,
    offsets: Vec<usize>,
    pre: Vec<u32>,
    weight: Vec<f32>,
}

impl AlpnKcLayer {
    pub fn new(p: &Projection) -> Self {
        let mut rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); p.n_post];
        for e in &p.edges {
            rows[e.post as usize].push((e.pre, e.synapses as f32));
        }
        let mut offsets = vec![0];
        let (mut pre, mut weight) = (Vec::new(), Vec::new());
        for r in rows {
            for (a, w) in r {
                pre.push(a);
                weight.push(w);
            }
            offsets.push(pre.len());
        }
        AlpnKcLayer {
            n_alpn: p.n_pre,
            n_kc: p.n_post,
            offsets,
            pre,
            weight,
        }
    }

    /// KC drive (mV) for one ALPN drive vector.
    pub fn drive(&self, x: &[f32], out: &mut [f32]) {
        for k in 0..self.n_kc {
            let mut s = 0.0f32;
            for i in self.offsets[k]..self.offsets[k + 1] {
                s += self.weight[i] * x[self.pre[i] as usize];
            }
            out[k] = ALPN_KC_GAIN * s;
        }
    }

    /// KC rates for one ALPN drive vector (sparse: only active KCs are kept).
    pub fn kc_rates(
        &self,
        x: &[f32],
        response: KcResponse,
        scratch: &mut [f32],
        idx: &mut Vec<u32>,
        val: &mut Vec<f32>,
    ) {
        self.drive(x, scratch);
        idx.clear();
        val.clear();
        for (k, &g) in scratch.iter().enumerate() {
            let r = match response {
                KcResponse::Lif => lif_rate(g),
                KcResponse::Linear => g.max(0.0) * 5.0,
            };
            if r > 0.0 {
                idx.push(k as u32);
                val.push(r);
            }
        }
    }
}

/// Row-sparse matrix of KC rates (one row per sample).
#[derive(Clone, Debug, Default)]
pub struct SparseRows {
    pub n_cols: usize,
    offsets: Vec<usize>,
    idx: Vec<u32>,
    val: Vec<f32>,
}

impl SparseRows {
    pub fn new(n_cols: usize) -> Self {
        SparseRows {
            n_cols,
            offsets: vec![0],
            idx: Vec::new(),
            val: Vec::new(),
        }
    }
    pub fn n_rows(&self) -> usize {
        self.offsets.len() - 1
    }
    pub fn push_row(&mut self, idx: &[u32], val: &[f32]) {
        self.idx.extend_from_slice(idx);
        self.val.extend_from_slice(val);
        self.offsets.push(self.idx.len());
    }
    #[inline]
    pub fn row(&self, i: usize) -> (&[u32], &[f32]) {
        let (a, b) = (self.offsets[i], self.offsets[i + 1]);
        (&self.idx[a..b], &self.val[a..b])
    }
    pub fn nnz(&self) -> usize {
        self.idx.len()
    }
    pub fn mean_value(&self) -> f64 {
        self.val.iter().map(|&v| v as f64).sum::<f64>() / (self.n_rows() * self.n_cols).max(1) as f64
    }
    pub fn active_fraction(&self) -> f64 {
        self.nnz() as f64 / (self.n_rows() * self.n_cols).max(1) as f64
    }
    /// Keep only the given columns (the others become silent): KC-subset lesion.
    pub fn keep_columns(&self, keep: &[bool]) -> SparseRows {
        let mut out = SparseRows::new(self.n_cols);
        let (mut i2, mut v2) = (Vec::new(), Vec::new());
        for r in 0..self.n_rows() {
            let (i, v) = self.row(r);
            i2.clear();
            v2.clear();
            for (&k, &x) in i.iter().zip(v) {
                if keep[k as usize] {
                    i2.push(k);
                    v2.push(x);
                }
            }
            out.push_row(&i2, &v2);
        }
        out
    }
    /// Concatenate rows built in parallel chunks.
    pub fn concat(parts: Vec<SparseRows>, n_cols: usize) -> SparseRows {
        let mut out = SparseRows::new(n_cols);
        for p in parts {
            for r in 0..p.n_rows() {
                let (i, v) = p.row(r);
                out.push_row(i, v);
            }
        }
        out
    }
}

/// Build the frozen KC code for many drive vectors in parallel (deterministic order).
pub fn kc_code(layer: &AlpnKcLayer, drives: &[f32], response: KcResponse) -> SparseRows {
    let n = drives.len() / layer.n_alpn;
    let chunk = 1024;
    let parts: Vec<SparseRows> = (0..n.div_ceil(chunk))
        .into_par_iter()
        .map(|c| {
            let mut part = SparseRows::new(layer.n_kc);
            let mut scratch = vec![0.0; layer.n_kc];
            let (mut idx, mut val) = (Vec::new(), Vec::new());
            for s in c * chunk..((c + 1) * chunk).min(n) {
                layer.kc_rates(
                    &drives[s * layer.n_alpn..(s + 1) * layer.n_alpn],
                    response,
                    &mut scratch,
                    &mut idx,
                    &mut val,
                );
                part.push_row(&idx, &val);
            }
            part
        })
        .collect();
    SparseRows::concat(parts, layer.n_kc)
}

/// Plastic KC->MBON synapses: dense KC-major weights `w[k * n_mbon + m]` with a fixed real topology
/// mask. Only masked entries are ever non-zero; weights are clamped to be non-negative.
#[derive(Clone, Debug)]
pub struct KcMbonWeights {
    pub n_kc: usize,
    pub n_mbon: usize,
    pub w: Vec<f32>,
    pub mask: Vec<bool>,
    /// Flat indices of the masked (real) edges, in canonical (post, pre) order of the projection.
    pub edge_index: Vec<usize>,
}

impl KcMbonWeights {
    /// Initial weights = real synapse counts * W_SYN * TAU_SYN / 1000.
    pub fn from_projection(p: &Projection) -> Self {
        let (n_kc, n_mbon) = (p.n_pre, p.n_post);
        let mut w = vec![0.0; n_kc * n_mbon];
        let mut mask = vec![false; n_kc * n_mbon];
        let mut edge_index = Vec::with_capacity(p.n_edges());
        for e in &p.edges {
            let i = e.pre as usize * n_mbon + e.post as usize;
            w[i] += e.synapses as f32 * KC_MBON_INIT_SCALE;
            if !mask[i] {
                edge_index.push(i);
            }
            mask[i] = true;
        }
        KcMbonWeights {
            n_kc,
            n_mbon,
            w,
            mask,
            edge_index,
        }
    }
    pub fn n_edges(&self) -> usize {
        self.edge_index.len()
    }
    /// MBON drive g (mV) for one sparse KC-rate row.
    #[inline]
    pub fn mbon_drive(&self, idx: &[u32], val: &[f32], g: &mut [f32]) {
        g.iter_mut().for_each(|x| *x = 0.0);
        for (&k, &h) in idx.iter().zip(val) {
            let row = &self.w[k as usize * self.n_mbon..(k as usize + 1) * self.n_mbon];
            for (gm, &wm) in g.iter_mut().zip(row) {
                *gm += h * wm;
            }
        }
    }
}

/// Frozen MBON standardisation and fixed decoder.
#[derive(Clone, Debug, Serialize)]
pub struct Readout {
    pub n_mbon: usize,
    pub n_classes: usize,
    pub mu: Vec<f32>,
    pub s: Vec<f32>,
    /// Decoder, row-major (n_mbon x n_classes). Fixed; never trained.
    pub r: Vec<f32>,
}

impl Readout {
    #[inline]
    pub fn logits(&self, rates: &[f32], out: &mut [f32]) {
        out.iter_mut().for_each(|x| *x = 0.0);
        for m in 0..self.n_mbon {
            let z = (rates[m] - self.mu[m]) / self.s[m];
            let row = &self.r[m * self.n_classes..(m + 1) * self.n_classes];
            for (o, &rc) in out.iter_mut().zip(row) {
                *o += z * rc;
            }
        }
    }
}

/// Everything frozen about the circuit for one run.
pub struct Circuit {
    pub alpn_kc: AlpnKcLayer,
    pub kc_mbon_init: KcMbonWeights,
}

impl Circuit {
    pub fn new(conn: &Connectome, alpn_kc: &Projection, kc_mbon: &Projection) -> Self {
        assert_eq!(alpn_kc.n_pre, conn.n_alpn);
        Circuit {
            alpn_kc: AlpnKcLayer::new(alpn_kc),
            kc_mbon_init: KcMbonWeights::from_projection(kc_mbon),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lif_curve_shape() {
        assert_eq!(lif_rate(0.0), 0.0);
        assert_eq!(lif_rate(THETA), 0.0);
        let mut prev = 0.0;
        for i in 1..200 {
            let r = lif_rate(THETA + 0.1 * i as f32);
            assert!(r > prev, "rate must increase with drive");
            prev = r;
        }
        // saturates below the refractory limit
        assert!(lif_rate(1e6) < 1000.0 / T_RFC + 1e-3);
    }

    #[test]
    fn lif_derivative_matches_finite_difference() {
        for &g in &[7.5f32, 8.0, 10.0, 20.0, 60.0] {
            let h = 1e-3 * g;
            let fd = (lif_rate(g + h) as f64 - lif_rate(g - h) as f64) / (2.0 * h as f64);
            let (_, exact, local) = lif_rate_and_derivs(g);
            assert!(
                (fd - exact as f64).abs() / fd.abs() < 5e-3,
                "g={g} fd={fd} exact={exact}"
            );
            assert_eq!(exact, local);
        }
    }

    #[test]
    fn kc_mbon_shapes_and_init_scale() {
        let c = Connectome::synthetic(30, 80, 7, 6, 9);
        let w = KcMbonWeights::from_projection(&c.kc_to_mbon);
        assert_eq!(w.w.len(), 80 * 7);
        assert_eq!(w.n_edges(), c.kc_to_mbon.n_edges());
        let total: f32 = w.w.iter().sum();
        let expect = c.kc_to_mbon.synapse_sum() as f32 * KC_MBON_INIT_SCALE;
        assert!((total - expect).abs() < 1e-3);
        assert!(w.w.iter().zip(&w.mask).all(|(&x, &m)| m || x == 0.0));
    }
}
