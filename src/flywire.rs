//! FlyWire v783 mushroom-body connectome: loading and wiring controls.
//!
//! The committed export (`data/flywire_mb_v783/`) holds aggregated, signed synapse counts between
//! the three cell classes used by the model (ALPN, KC, MBON). Indices are 0-based *within* a class
//! and match the column/row order of the Python reference matrices exactly (verified bit-for-bit).

use anyhow::{bail, Context, Result};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Directory of the committed connectome export, relative to the crate root.
pub const DEFAULT_DATA_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/data/flywire_mb_v783");

/// One aggregated connection: `synapses` signed synapse count from `pre` to `post`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    pub pre: u32,
    pub post: u32,
    pub synapses: i32,
}

/// All edges from one cell class to another.
#[derive(Clone, Debug)]
pub struct Projection {
    pub n_pre: usize,
    pub n_post: usize,
    pub edges: Vec<Edge>,
}

impl Projection {
    pub fn n_edges(&self) -> usize {
        self.edges.len()
    }
    pub fn synapse_sum(&self) -> i64 {
        self.edges.iter().map(|e| e.synapses as i64).sum()
    }
    pub fn n_inhibitory(&self) -> usize {
        self.edges.iter().filter(|e| e.synapses < 0).count()
    }
    /// Out-degree of every presynaptic cell.
    pub fn out_degree(&self) -> Vec<usize> {
        let mut d = vec![0; self.n_pre];
        for e in &self.edges {
            d[e.pre as usize] += 1;
        }
        d
    }
    /// In-degree of every postsynaptic cell.
    pub fn in_degree(&self) -> Vec<usize> {
        let mut d = vec![0; self.n_post];
        for e in &self.edges {
            d[e.post as usize] += 1;
        }
        d
    }
    /// Sorted (post, pre) order, the canonical order of the export.
    pub fn canonicalize(&mut self) {
        self.edges.sort_by_key(|e| (e.post, e.pre));
    }
}

/// The ALPN/KC/MBON subgraph plus ALPN cell-type labels used by the symbolic interface.
#[derive(Clone, Debug)]
pub struct Connectome {
    pub n_alpn: usize,
    pub n_kc: usize,
    pub n_mbon: usize,
    pub alpn_to_kc: Projection,
    pub kc_to_mbon: Projection,
    pub mbon_to_kc: Projection,
    pub mbon_to_mbon: Projection,
    /// FlyWire cell-type id of every ALPN (local ALPN order).
    pub alpn_cell_type: Vec<u32>,
    /// Cell-type id -> name (e.g. `DA1_lPN`).
    pub cell_type_names: BTreeMap<u32, String>,
    /// Declared seed-11 shuffled order of ALPN cell types (from the Python reference; numpy PCG64).
    pub alpn_type_order_seed11: Vec<u32>,
    pub source: String,
}

fn read_csv(path: &Path) -> Result<Vec<Vec<String>>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(text
        .lines()
        .skip(1)
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|s| s.trim().to_string()).collect())
        .collect())
}

fn read_projection(dir: &Path, name: &str, n_pre: usize, n_post: usize) -> Result<Projection> {
    let rows = read_csv(&dir.join(format!("{name}.csv")))?;
    let mut edges = Vec::with_capacity(rows.len());
    for r in rows {
        if r.len() != 3 {
            bail!("{name}: malformed row {r:?}");
        }
        let e = Edge {
            pre: r[0].parse()?,
            post: r[1].parse()?,
            synapses: r[2].parse()?,
        };
        if e.pre as usize >= n_pre || e.post as usize >= n_post {
            bail!("{name}: index out of range in {e:?}");
        }
        edges.push(e);
    }
    Ok(Projection { n_pre, n_post, edges })
}

impl Connectome {
    /// Resolve the data directory: explicit path, `$FRUITFLY_DATA_DIR`, or the committed export.
    pub fn resolve_dir(dir: Option<&Path>) -> PathBuf {
        if let Some(d) = dir {
            return d.to_path_buf();
        }
        if let Ok(d) = std::env::var("FRUITFLY_DATA_DIR") {
            return PathBuf::from(d);
        }
        PathBuf::from(DEFAULT_DATA_DIR)
    }

    pub fn load(dir: Option<&Path>) -> Result<Self> {
        let dir = Self::resolve_dir(dir);
        let neurons = read_csv(&dir.join("neurons.csv"))?;
        let (mut n_alpn, mut n_kc, mut n_mbon) = (0, 0, 0);
        let mut alpn_cell_type = Vec::new();
        let mut cell_type_names = BTreeMap::new();
        for r in &neurons {
            match r[0].as_str() {
                "alpn" => {
                    n_alpn += 1;
                    let t: u32 = r[3].parse()?;
                    alpn_cell_type.push(t);
                    cell_type_names.insert(t, r[4].clone());
                }
                "kc" => n_kc += 1,
                "mbon" => n_mbon += 1,
                other => bail!("unknown cell class {other}"),
            }
        }
        let order = read_csv(&dir.join("alpn_type_order_seed11.csv"))?
            .into_iter()
            .map(|r| r[1].parse::<u32>())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Connectome {
            n_alpn,
            n_kc,
            n_mbon,
            alpn_to_kc: read_projection(&dir, "alpn_to_kc", n_alpn, n_kc)?,
            kc_to_mbon: read_projection(&dir, "kc_to_mbon", n_kc, n_mbon)?,
            mbon_to_kc: read_projection(&dir, "mbon_to_kc", n_mbon, n_kc)?,
            mbon_to_mbon: read_projection(&dir, "mbon_to_mbon", n_mbon, n_mbon)?,
            alpn_cell_type,
            cell_type_names,
            alpn_type_order_seed11: order,
            source: dir.display().to_string(),
        })
    }

    /// A small random circuit with the same structure, for unit tests and data-free smoke runs.
    /// It is *not* the FlyWire connectome.
    pub fn synthetic(n_alpn: usize, n_kc: usize, n_mbon: usize, n_types: usize, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        use rand::Rng;
        let mut alpn_to_kc = Vec::new();
        for k in 0..n_kc {
            let mut pres: Vec<u32> = (0..n_alpn as u32).collect();
            pres.shuffle(&mut rng);
            for &p in pres.iter().take(6.min(n_alpn)) {
                alpn_to_kc.push(Edge {
                    pre: p,
                    post: k as u32,
                    synapses: rng.gen_range(2..12),
                });
            }
        }
        let mut kc_to_mbon = Vec::new();
        for k in 0..n_kc {
            for m in 0..n_mbon {
                if rng.gen_bool(0.3) {
                    kc_to_mbon.push(Edge {
                        pre: k as u32,
                        post: m as u32,
                        synapses: rng.gen_range(1..8),
                    });
                }
            }
        }
        let alpn_cell_type: Vec<u32> = (0..n_alpn).map(|i| (i % n_types) as u32).collect();
        let cell_type_names = (0..n_types as u32).map(|t| (t, format!("type{t}"))).collect();
        let mut order: Vec<u32> = (0..n_types as u32).collect();
        order.shuffle(&mut rng);
        let mut c = Connectome {
            n_alpn,
            n_kc,
            n_mbon,
            alpn_to_kc: Projection {
                n_pre: n_alpn,
                n_post: n_kc,
                edges: alpn_to_kc,
            },
            kc_to_mbon: Projection {
                n_pre: n_kc,
                n_post: n_mbon,
                edges: kc_to_mbon,
            },
            mbon_to_kc: Projection {
                n_pre: n_mbon,
                n_post: n_kc,
                edges: vec![],
            },
            mbon_to_mbon: Projection {
                n_pre: n_mbon,
                n_post: n_mbon,
                edges: vec![],
            },
            alpn_cell_type,
            cell_type_names,
            alpn_type_order_seed11: order,
            source: format!("synthetic(seed={seed})"),
        };
        c.alpn_to_kc.canonicalize();
        c.kc_to_mbon.canonicalize();
        c
    }
}

/// Legacy control `rewire_kc_mbon` of the Python reference, reproduced faithfully.
///
/// For each presynaptic cell, its synapse counts are permuted **among its existing real targets**.
/// The topology (edge set) is unchanged; only weights move. Despite its legacy name this is a
/// *weight-shuffle* control, not a topology rewire (see docs/methods_and_limitations.md).
pub fn shuffle_weights_within_targets(p: &Projection, seed: u64) -> Projection {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut by_pre: Vec<Vec<usize>> = vec![Vec::new(); p.n_pre];
    for (i, e) in p.edges.iter().enumerate() {
        by_pre[e.pre as usize].push(i);
    }
    let mut out = p.clone();
    for idx in by_pre {
        let mut w: Vec<i32> = idx.iter().map(|&i| p.edges[i].synapses).collect();
        w.shuffle(&mut rng);
        for (j, &i) in idx.iter().enumerate() {
            out.edges[i].synapses = w[j];
        }
    }
    out
}

/// Degree-preserving topology rewire of the *postsynaptic* side: every presynaptic cell keeps its
/// out-degree and weight multiset, but its targets are redrawn uniformly without replacement
/// from all postsynaptic cells. (New in the Rust port: the true KC->MBON topology control.)
pub fn rewire_targets(p: &Projection, seed: u64) -> Projection {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut by_pre: Vec<Vec<i32>> = vec![Vec::new(); p.n_pre];
    for e in &p.edges {
        by_pre[e.pre as usize].push(e.synapses);
    }
    let mut edges = Vec::with_capacity(p.edges.len());
    let mut posts: Vec<u32> = (0..p.n_post as u32).collect();
    for (pre, ws) in by_pre.into_iter().enumerate() {
        let (chosen, _) = posts.partial_shuffle(&mut rng, ws.len());
        for (j, &q) in chosen.iter().enumerate() {
            edges.push(Edge {
                pre: pre as u32,
                post: q,
                synapses: ws[j],
            });
        }
    }
    let mut out = Projection {
        n_pre: p.n_pre,
        n_post: p.n_post,
        edges,
    };
    out.canonicalize();
    out
}

/// Degree-preserving rewire of the *presynaptic* side (legacy `rewire_pn_kc`): every postsynaptic
/// cell keeps its in-degree and weight multiset, but its presynaptic partners are redrawn uniformly
/// without replacement. Destroys the real glomerulus->KC structure.
pub fn rewire_sources(p: &Projection, seed: u64) -> Projection {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut by_post: Vec<Vec<i32>> = vec![Vec::new(); p.n_post];
    for e in &p.edges {
        by_post[e.post as usize].push(e.synapses);
    }
    let mut edges = Vec::with_capacity(p.edges.len());
    let mut pres: Vec<u32> = (0..p.n_pre as u32).collect();
    for (post, ws) in by_post.into_iter().enumerate() {
        let (chosen, _) = pres.partial_shuffle(&mut rng, ws.len());
        for (j, &q) in chosen.iter().enumerate() {
            edges.push(Edge {
                pre: q,
                post: post as u32,
                synapses: ws[j],
            });
        }
    }
    let mut out = Projection {
        n_pre: p.n_pre,
        n_post: p.n_post,
        edges,
    };
    out.canonicalize();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sorted_multiset(v: impl Iterator<Item = i32>) -> Vec<i32> {
        let mut x: Vec<i32> = v.collect();
        x.sort();
        x
    }

    #[test]
    fn controls_preserve_degrees_and_weights() {
        let c = Connectome::synthetic(40, 120, 12, 8, 1);
        let p = &c.kc_to_mbon;
        let s = shuffle_weights_within_targets(p, 3);
        let mut a: Vec<_> = p.edges.iter().map(|e| (e.pre, e.post)).collect();
        let mut b: Vec<_> = s.edges.iter().map(|e| (e.pre, e.post)).collect();
        a.sort();
        b.sort();
        assert_eq!(a, b, "weight shuffle must keep the edge set");
        let r = rewire_targets(p, 3);
        assert_eq!(r.out_degree(), p.out_degree());
        assert_eq!(r.n_edges(), p.n_edges());
        assert_eq!(
            sorted_multiset(r.edges.iter().map(|e| e.synapses)),
            sorted_multiset(p.edges.iter().map(|e| e.synapses))
        );
        let q = rewire_sources(&c.alpn_to_kc, 5);
        assert_eq!(q.in_degree(), c.alpn_to_kc.in_degree());
        assert_eq!(q.synapse_sum(), c.alpn_to_kc.synapse_sum());
    }
}
