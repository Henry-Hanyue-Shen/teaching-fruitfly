//! Neuron sets of the old mushroom-body model mapped onto full-brain indices.

use crate::connectome::Connectome;
use crate::rate::Sets;
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::path::Path;

/// ALPN/KC/MBON of the old MB model (from `neurons.csv` of the MB package, file order), plus
/// descending and central neurons by `super_class`. Also returns each ALPN's cell_type_id.
pub fn load_sets(con: &Connectome, mb_dir: &Path) -> Result<(Sets, Vec<i64>)> {
    let pos: HashMap<u64, usize> = con.neurons.iter().enumerate().map(|(i, n)| (n.root_id, i)).collect();
    let text = std::fs::read_to_string(mb_dir.join("neurons.csv")).context("read MB neurons.csv")?;
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().context("empty neurons.csv")?.split(',').collect();
    let col = |name: &str| header.iter().position(|h| *h == name).context(format!("column {name}"));
    let (ci, ri, ti) = (col("class")?, col("flywire_root_id")?, col("cell_type_id")?);
    let (mut alpn, mut kc, mut mbon, mut types) = (vec![], vec![], vec![], vec![]);
    for line in lines.filter(|l| !l.is_empty()) {
        let f: Vec<&str> = line.split(',').collect();
        let root: u64 = f[ri].parse()?;
        let idx = *pos
            .get(&root)
            .with_context(|| format!("root {root} not in connectome"))?;
        match f[ci] {
            "alpn" => {
                alpn.push(idx);
                types.push(f[ti].parse()?);
            }
            "kc" => kc.push(idx),
            "mbon" => mbon.push(idx),
            c => bail!("unknown class {c}"),
        }
    }
    let by_class = |c: &str| -> Vec<usize> {
        con.neurons
            .iter()
            .enumerate()
            .filter(|(_, n)| n.super_class == c)
            .map(|(i, _)| i)
            .collect()
    };
    Ok((
        Sets {
            alpn,
            kc,
            mbon,
            dn: by_class("descending"),
            central: by_class("central"),
        },
        types,
    ))
}
