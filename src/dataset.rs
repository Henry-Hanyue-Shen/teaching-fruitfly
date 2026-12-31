//! Noisy symbolic datasets: bit patterns -> ALPN drive -> frozen KC code.
//!
//! Mirrors the reference construction: every pattern of the pattern set is equally frequent
//! (patterns repeated cyclically up to `n_train` / `n_val`), train and validation noise are
//! independent draws, and an optional held-out-*pattern* split tests rule generalisation.

use crate::flywire::{self, Connectome};
use crate::interface::{RailAssignment, RailCode, TypeOrder};
use crate::model::{kc_code, AlpnKcLayer, KcResponse, SparseRows};
use crate::tasks::PatternSet;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Serialize;

/// Which ALPN->KC wiring to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum AlpnKcWiring {
    /// Real FlyWire ALPN->KC synapse counts.
    Real,
    /// Each KC keeps in-degree and weights; presynaptic ALPNs redrawn uniformly (legacy `pnrewire`).
    Rewired,
}

/// Declared interface and data configuration (everything upstream of the plastic synapses).
#[derive(Clone, Debug, Serialize)]
pub struct DataConfig {
    pub patterns: PatternSet,
    pub code: RailCode,
    /// `None` = declared seed-11 order; `Some(s)` = Rust-native shuffle with seed `s`.
    pub rail_seed: Option<u64>,
    pub sigma: f32,
    pub n_train: usize,
    pub n_val: usize,
    /// Fraction of *patterns* held out for validation (0 = validate on fresh noise, same patterns).
    pub holdout: f64,
    pub alpn_kc: AlpnKcWiring,
    pub kc_response: KcResponse,
    /// Keep only this many randomly chosen KCs (lesion); `None` = all KCs.
    pub kc_subset: Option<usize>,
    /// Data seed (noise draws and held-out split), the reference's run seed.
    pub seed: u64,
}

impl Default for DataConfig {
    fn default() -> Self {
        DataConfig {
            patterns: PatternSet::All,
            code: RailCode::Dual,
            rail_seed: None,
            sigma: 0.15,
            n_train: 51_200,
            n_val: 10_240,
            holdout: 0.0,
            alpn_kc: AlpnKcWiring::Real,
            kc_response: KcResponse::Lif,
            kc_subset: None,
            seed: 0,
        }
    }
}

pub struct Dataset {
    pub config: DataConfig,
    pub train_bits: Vec<u8>,
    pub val_bits: Vec<u8>,
    pub train_kc: SparseRows,
    pub val_kc: SparseRows,
    pub rails: RailAssignment,
    pub n_train_patterns: usize,
    pub n_val_patterns: usize,
}

/// Seeds of the fixed controls (as in the reference: they do not vary with the run seed).
pub const ALPN_KC_REWIRE_SEED: u64 = 4321;
pub const KC_SUBSET_SEED: u64 = 77;

impl Dataset {
    pub fn build(conn: &Connectome, cfg: &DataConfig) -> Dataset {
        let order = match cfg.rail_seed {
            None => TypeOrder::DeclaredSeed11,
            Some(s) => TypeOrder::Shuffled(s),
        };
        let rails = RailAssignment::new(conn, cfg.code, order);
        let proj = match cfg.alpn_kc {
            AlpnKcWiring::Real => conn.alpn_to_kc.clone(),
            AlpnKcWiring::Rewired => flywire::rewire_sources(&conn.alpn_to_kc, ALPN_KC_REWIRE_SEED),
        };
        let layer = AlpnKcLayer::new(&proj);
        let pats = cfg.patterns.patterns();
        let (train_p, val_p) = if cfg.holdout > 0.0 {
            let mut perm = pats.clone();
            perm.shuffle(&mut ChaCha8Rng::seed_from_u64(500 + cfg.seed));
            let n_ho = (cfg.holdout * pats.len() as f64).round() as usize;
            (perm[n_ho..].to_vec(), perm[..n_ho].to_vec())
        } else {
            (pats.clone(), pats.clone())
        };
        let train_bits: Vec<u8> = (0..cfg.n_train).map(|i| train_p[i % train_p.len()]).collect();
        let val_bits: Vec<u8> = (0..cfg.n_val).map(|i| val_p[i % val_p.len()]).collect();
        // noise: one stream, train first then validation (as in the reference)
        let mut rng = ChaCha8Rng::seed_from_u64(1000 + cfg.seed);
        let n_alpn = conn.n_alpn;
        let mut drives = |bits: &[u8]| {
            let mut x = vec![0.0f32; bits.len() * n_alpn];
            for (s, &b) in bits.iter().enumerate() {
                rails.noisy_drive(b, cfg.sigma, &mut rng, &mut x[s * n_alpn..(s + 1) * n_alpn]);
            }
            x
        };
        let x_train = drives(&train_bits);
        let x_val = drives(&val_bits);
        let mut train_kc = kc_code(&layer, &x_train, cfg.kc_response);
        let mut val_kc = kc_code(&layer, &x_val, cfg.kc_response);
        if let Some(n_keep) = cfg.kc_subset {
            let mut ks: Vec<usize> = (0..conn.n_kc).collect();
            ks.shuffle(&mut ChaCha8Rng::seed_from_u64(KC_SUBSET_SEED));
            let mut keep = vec![false; conn.n_kc];
            ks.iter().take(n_keep).for_each(|&k| keep[k] = true);
            train_kc = train_kc.keep_columns(&keep);
            val_kc = val_kc.keep_columns(&keep);
        }
        Dataset {
            config: cfg.clone(),
            train_bits,
            val_bits,
            train_kc,
            val_kc,
            rails,
            n_train_patterns: train_p.len(),
            n_val_patterns: val_p.len(),
        }
    }

    pub fn labels(&self, task: &str) -> (Vec<u32>, Vec<u32>) {
        let f = |b: &[u8]| b.iter().map(|&p| crate::tasks::label(task, p) as u32).collect();
        (f(&self.train_bits), f(&self.val_bits))
    }
}
