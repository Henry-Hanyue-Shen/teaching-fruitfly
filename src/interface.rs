//! Symbolic glomerular interface: 8 binary variables carried by disjoint sets of real ALPN cell types.
//!
//! Declared before any training (identical to the reference runs):
//! * the ALPN cell types are put in a declared shuffled order (seed 11, exported from the reference runs),
//! * each type, in that order, is assigned *whole* to the rail with the fewest ALPNs so far,
//! * dual-rail code (primary): rail `2k` means "bit k = 1", rail `2k+1` means "bit k = 0";
//!   single-rail code (documented failure mode): one rail per bit,
//! * drive `x = 0.1 + 0.8 * on + N(0, sigma)`, clamped to `[0, 1]`, per ALPN per sample.

use crate::flywire::Connectome;
use rand::seq::SliceRandom;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use serde::Serialize;

pub const N_BITS: usize = 8;
pub const DRIVE_OFF: f32 = 0.1;
pub const DRIVE_ON: f32 = 0.9;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum RailCode {
    /// Two rails per bit (bit=1 rail and bit=0 rail); every pattern has the same total drive.
    Dual,
    /// One rail per bit; the all-zeros pattern silences the circuit (documented failure mode).
    Single,
}

/// Which order of ALPN cell types to use for the greedy rail assignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum TypeOrder {
    /// The declared seed-11 order used by every reported experiment (exported from the reference runs).
    DeclaredSeed11,
    /// A Rust-native shuffle (ChaCha8) of the sorted cell-type ids, for assignment-robustness runs.
    Shuffled(u64),
}

#[derive(Clone, Debug, Serialize)]
pub struct RailAssignment {
    pub code: RailCode,
    pub n_rails: usize,
    /// Rail index of every ALPN.
    pub rail_of_alpn: Vec<u16>,
    /// Number of ALPNs on every rail.
    pub load: Vec<usize>,
}

impl RailAssignment {
    pub fn new(conn: &Connectome, code: RailCode, order: TypeOrder) -> Self {
        let types = match order {
            TypeOrder::DeclaredSeed11 => conn.alpn_type_order_seed11.clone(),
            TypeOrder::Shuffled(seed) => {
                let mut t: Vec<u32> = conn.alpn_cell_type.clone();
                t.sort_unstable();
                t.dedup();
                t.shuffle(&mut ChaCha8Rng::seed_from_u64(seed));
                t
            }
        };
        Self::greedy(&conn.alpn_cell_type, &types, code)
    }

    /// Assign whole cell types, in `order`, to the currently least-loaded rail (first on ties).
    pub fn greedy(alpn_cell_type: &[u32], order: &[u32], code: RailCode) -> Self {
        let n_rails = match code {
            RailCode::Dual => 2 * N_BITS,
            RailCode::Single => N_BITS,
        };
        let mut load = vec![0usize; n_rails];
        let mut rail_of_alpn = vec![u16::MAX; alpn_cell_type.len()];
        for &t in order {
            let k = (0..n_rails).min_by_key(|&r| (load[r], r)).unwrap();
            for (i, &ct) in alpn_cell_type.iter().enumerate() {
                if ct == t {
                    rail_of_alpn[i] = k as u16;
                    load[k] += 1;
                }
            }
        }
        assert!(
            rail_of_alpn.iter().all(|&r| r != u16::MAX),
            "every ALPN type must appear in the order"
        );
        RailAssignment {
            code,
            n_rails,
            rail_of_alpn,
            load,
        }
    }

    /// Is rail `r` active for the 8-bit pattern `bits` (bit j = (bits >> j) & 1)?
    #[inline]
    pub fn rail_active(&self, r: usize, bits: u8) -> bool {
        match self.code {
            RailCode::Dual => {
                let b = (bits >> (r / 2)) & 1;
                (r % 2 == 0) == (b == 1)
            }
            RailCode::Single => (bits >> r) & 1 == 1,
        }
    }

    /// Noiseless drive of all ALPNs for one pattern.
    pub fn clean_drive(&self, bits: u8) -> Vec<f32> {
        self.rail_of_alpn
            .iter()
            .map(|&r| {
                if self.rail_active(r as usize, bits) {
                    DRIVE_ON
                } else {
                    DRIVE_OFF
                }
            })
            .collect()
    }

    /// Noisy drive (`sigma` per-ALPN Gaussian noise, clamped to [0, 1]) written into `out`.
    pub fn noisy_drive(&self, bits: u8, sigma: f32, rng: &mut impl Rng, out: &mut [f32]) {
        for (o, &r) in out.iter_mut().zip(&self.rail_of_alpn) {
            let base = if self.rail_active(r as usize, bits) {
                DRIVE_ON
            } else {
                DRIVE_OFF
            };
            let n: f32 = if sigma > 0.0 {
                rng.sample::<f32, _>(StandardNormal) * sigma
            } else {
                0.0
            };
            *o = (base + n).clamp(0.0, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_rail_has_constant_total_drive() {
        let c = Connectome::synthetic(64, 50, 6, 32, 2);
        let a = RailAssignment::new(&c, RailCode::Dual, TypeOrder::DeclaredSeed11);
        assert_eq!(a.load.iter().sum::<usize>(), 64);
        // per bit, exactly one of the two rails is active, so each bit contributes one rail's ALPNs
        for bits in [0u8, 1, 0x5a, 0xff] {
            for k in 0..N_BITS {
                assert!(a.rail_active(2 * k, bits) != a.rail_active(2 * k + 1, bits));
            }
        }
    }

    #[test]
    fn single_rail_all_zero_is_all_off() {
        let c = Connectome::synthetic(64, 50, 6, 32, 2);
        let a = RailAssignment::new(&c, RailCode::Single, TypeOrder::Shuffled(4));
        assert!(a.clean_drive(0).iter().all(|&x| x == DRIVE_OFF));
    }
}
