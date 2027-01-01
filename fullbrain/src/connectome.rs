//! Validated binary loading, outgoing CSR, incoming CSC, and iterative graph analyses.
use anyhow::{bail, ensure, Context, Result};
use serde::Serialize;
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

const COLUMNS: [&str; 12] = [
    "idx",
    "root_id",
    "super_class",
    "cell_class",
    "cell_sub_class",
    "cell_type",
    "side",
    "flow",
    "nerve",
    "top_nt",
    "top_nt_conf",
    "in_shiu",
];

#[derive(Clone, Debug)]
pub struct Neuron {
    pub root_id: u64,
    pub super_class: String,
    pub cell_class: String,
    pub cell_sub_class: String,
    pub cell_type: String,
    pub side: String,
    pub flow: String,
    pub nerve: String,
    pub top_nt: String,
    pub top_nt_conf: Option<f64>,
    pub in_shiu: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Edge {
    pub post: u32,
    pub syn_count: u32,
    pub sign: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IncomingEdge {
    pub pre: u32,
    pub edge_index: u32,
}

#[derive(Debug)]
pub struct Connectome {
    pub neurons: Vec<Neuron>,
    pub out_offsets: Vec<usize>,
    pub edges: Vec<Edge>,
    pub in_offsets: Vec<usize>,
    pub incoming: Vec<IncomingEdge>,
    pub manifest: serde_json::Value,
}

impl Connectome {
    pub fn load(dir: &Path) -> Result<Self> {
        let neurons = load_neurons(&dir.join("neurons.tsv"))?;
        let manifest: serde_json::Value = serde_json::from_reader(BufReader::new(
            File::open(dir.join("manifest.json")).context("open manifest.json")?,
        ))
        .context("parse manifest.json")?;
        ensure!(manifest.is_object(), "manifest.json must contain an object");
        let file = File::open(dir.join("edges.bin")).context("open edges.bin")?;
        let file_size = file.metadata()?.len();
        let mut reader = BufReader::with_capacity(1 << 20, file);
        let mut header = [0u8; 24];
        reader.read_exact(&mut header).context("read edges.bin header")?;
        ensure!(&header[..8] == b"FFEDGE01", "invalid edges.bin magic");
        let n = u64::from_le_bytes(header[8..16].try_into()?);
        let e = u64::from_le_bytes(header[16..24].try_into()?);
        ensure!(n == neurons.len() as u64, "binary/TSV neuron count mismatch");
        for (field, actual) in [("N", n), ("E", e)] {
            if let Some(value) = manifest.get(field) {
                ensure!(
                    value.as_u64() == Some(actual),
                    "manifest {field} does not match binary header"
                );
            }
        }
        ensure!(
            n <= u32::MAX as u64 && e <= u32::MAX as u64,
            "this format implementation supports at most u32::MAX neurons/edges"
        );
        let expected = e
            .checked_mul(16)
            .and_then(|x| x.checked_add(24))
            .context("edge file length overflow")?;
        ensure!(
            file_size == expected,
            "edge file length {file_size}, expected {expected}"
        );
        let mut edges = Vec::with_capacity(e as usize);
        let mut out_offsets = vec![0usize; n as usize + 1];
        let mut in_offsets = vec![0usize; n as usize + 1];
        let mut previous = None;
        let mut block = vec![0u8; 16 * 65536];
        while edges.len() < e as usize {
            let count = (e as usize - edges.len()).min(65536);
            reader.read_exact(&mut block[..16 * count])?;
            for record in block[..16 * count].chunks_exact(16) {
                let pre = u32::from_le_bytes(record[0..4].try_into()?);
                let post = u32::from_le_bytes(record[4..8].try_into()?);
                let syn_count = u32::from_le_bytes(record[8..12].try_into()?);
                let sign = i32::from_le_bytes(record[12..16].try_into()?);
                ensure!(
                    (pre as u64) < n && (post as u64) < n,
                    "out-of-range edge endpoint at record {}",
                    edges.len()
                );
                ensure!(
                    syn_count > 0 && (sign == 1 || sign == -1),
                    "invalid synapse count/sign at record {}",
                    edges.len()
                );
                ensure!(
                    previous.is_none_or(|p| p <= (pre, post)),
                    "edges must be sorted by (pre, post)"
                );
                previous = Some((pre, post));
                out_offsets[pre as usize + 1] += 1;
                in_offsets[post as usize + 1] += 1;
                edges.push(Edge { post, syn_count, sign });
            }
        }
        prefix_sum(&mut out_offsets);
        prefix_sum(&mut in_offsets);
        if let Some(value) = manifest.get("total_synapses") {
            let total: u64 = edges.iter().map(|edge| edge.syn_count as u64).sum();
            ensure!(
                value.as_u64() == Some(total),
                "manifest total_synapses does not match edges"
            );
        }
        let mut cursor = in_offsets.clone();
        let mut incoming = vec![IncomingEdge { pre: 0, edge_index: 0 }; edges.len()];
        for pre in 0..neurons.len() {
            let start = out_offsets[pre];
            for (local_idx, edge) in edges[start..out_offsets[pre + 1]].iter().enumerate() {
                let i = start + local_idx;
                let post = edge.post as usize;
                incoming[cursor[post]] = IncomingEdge {
                    pre: pre as u32,
                    edge_index: i as u32,
                };
                cursor[post] += 1;
            }
        }
        Ok(Self {
            neurons,
            out_offsets,
            edges,
            in_offsets,
            incoming,
            manifest,
        })
    }

    pub fn outgoing(&self, idx: usize) -> &[Edge] {
        &self.edges[self.out_offsets[idx]..self.out_offsets[idx + 1]]
    }

    pub fn incoming(&self, idx: usize) -> &[IncomingEdge] {
        &self.incoming[self.in_offsets[idx]..self.in_offsets[idx + 1]]
    }

    /// Exact match on super_class or cell_type; optional `super_class:` / `cell_type:` prefix.
    pub fn select(&self, selectors: &[String]) -> Result<Vec<usize>> {
        ensure!(!selectors.is_empty(), "provide at least one selector");
        let mut selected = vec![false; self.neurons.len()];
        for selector in selectors {
            let (field, value) = selector.split_once(':').unwrap_or(("either", selector));
            ensure!(
                ["either", "super_class", "cell_type"].contains(&field),
                "unknown selector field {field}"
            );
            let mut found = false;
            for (idx, n) in self.neurons.iter().enumerate() {
                if ((field == "either" || field == "super_class") && n.super_class == value)
                    || ((field == "either" || field == "cell_type") && n.cell_type == value)
                {
                    selected[idx] = true;
                    found = true;
                }
            }
            ensure!(found, "selector {selector:?} matched no neurons");
        }
        Ok(selected
            .into_iter()
            .enumerate()
            .filter_map(|(i, yes)| yes.then_some(i))
            .collect())
    }

    pub fn reach(&self, sources: &[usize], targets: &[usize]) -> Result<ReachReport> {
        let n = self.neurons.len();
        ensure!(
            sources.iter().chain(targets).all(|&i| i < n),
            "invalid reachability index"
        );
        let mut distances = vec![None; n];
        let mut queue = VecDeque::new();
        for &i in sources {
            if distances[i].is_none() {
                distances[i] = Some(0u32);
                queue.push_back(i);
            }
        }
        while let Some(i) = queue.pop_front() {
            let d = distances[i].unwrap() + 1;
            for edge in self.outgoing(i) {
                let j = edge.post as usize;
                if distances[j].is_none() {
                    distances[j] = Some(d);
                    queue.push_back(j);
                }
            }
        }
        let mut unique_targets = targets.to_vec();
        unique_targets.sort_unstable();
        unique_targets.dedup();
        let mut hop_histogram = BTreeMap::new();
        let targets: Vec<_> = unique_targets
            .into_iter()
            .map(|idx| {
                if let Some(d) = distances[idx] {
                    *hop_histogram.entry(d).or_insert(0usize) += 1;
                }
                TargetDistance {
                    idx,
                    root_id: self.neurons[idx].root_id.to_string(),
                    hops: distances[idx],
                }
            })
            .collect();
        let reachable_targets = targets.iter().filter(|t| t.hops.is_some()).count();
        Ok(ReachReport {
            source_count: sources.iter().collect::<HashSet<_>>().len(),
            target_count: targets.len(),
            reachable_targets,
            unreachable_targets: targets.len() - reachable_targets,
            reachable_neurons: distances.iter().filter(|d| d.is_some()).count(),
            hop_histogram,
            targets,
        })
    }

    pub fn stats(&self) -> Stats {
        let n = self.neurons.len();
        let mut counts_per_super_class = BTreeMap::new();
        for neuron in &self.neurons {
            *counts_per_super_class
                .entry(neuron.super_class.clone())
                .or_insert(0usize) += 1;
        }
        let mut excitatory_synapses = 0u64;
        let mut inhibitory_synapses = 0u64;
        let mut in_syn = vec![0u64; n];
        let mut out_syn = vec![0u64; n];
        for (pre, sum) in out_syn.iter_mut().enumerate() {
            for edge in self.outgoing(pre) {
                let count = edge.syn_count as u64;
                *sum += count;
                in_syn[edge.post as usize] += count;
                if edge.sign > 0 {
                    excitatory_synapses += count;
                } else {
                    inhibitory_synapses += count;
                }
            }
        }
        let total_synapses = excitatory_synapses + inhibitory_synapses;
        Stats {
            n,
            e: self.edges.len(),
            total_synapses,
            counts_per_super_class,
            in_degree: Distribution::new(self.in_offsets.windows(2).map(|x| (x[1] - x[0]) as u64).collect()),
            out_degree: Distribution::new(self.out_offsets.windows(2).map(|x| (x[1] - x[0]) as u64).collect()),
            in_synapses: Distribution::new(in_syn),
            out_synapses: Distribution::new(out_syn),
            excitatory_synapses,
            inhibitory_synapses,
            excitatory_synapse_fraction: (total_synapses > 0)
                .then(|| excitatory_synapses as f64 / total_synapses as f64),
            inhibitory_synapse_fraction: (total_synapses > 0)
                .then(|| inhibitory_synapses as f64 / total_synapses as f64),
            weak_components: self.weak_components(),
            strong_components: self.strong_components(),
        }
    }

    pub fn weak_components(&self) -> Components {
        let mut seen = vec![false; self.neurons.len()];
        let mut stack = Vec::new();
        let mut result = Components::default();
        for start in 0..seen.len() {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            stack.push(start);
            let mut size = 0;
            while let Some(i) = stack.pop() {
                size += 1;
                for j in self
                    .outgoing(i)
                    .iter()
                    .map(|e| e.post as usize)
                    .chain(self.incoming(i).iter().map(|e| e.pre as usize))
                {
                    if !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
            result.add(size);
        }
        result
    }

    /// Kosaraju, using explicit DFS stacks in both passes (safe for long paths).
    pub fn strong_components(&self) -> Components {
        let mut seen = vec![false; self.neurons.len()];
        let mut finish = Vec::with_capacity(seen.len());
        let mut frames = Vec::new();
        for start in 0..seen.len() {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            frames.push((start, self.out_offsets[start]));
            while let Some((i, cursor)) = frames.last_mut() {
                if *cursor == self.out_offsets[*i + 1] {
                    finish.push(*i);
                    frames.pop();
                } else {
                    let j = self.edges[*cursor].post as usize;
                    *cursor += 1;
                    if !seen[j] {
                        seen[j] = true;
                        frames.push((j, self.out_offsets[j]));
                    }
                }
            }
        }
        seen.fill(false);
        let mut stack = Vec::new();
        let mut result = Components::default();
        for &start in finish.iter().rev() {
            if seen[start] {
                continue;
            }
            seen[start] = true;
            stack.push(start);
            let mut size = 0;
            while let Some(i) = stack.pop() {
                size += 1;
                for edge in self.incoming(i) {
                    let j = edge.pre as usize;
                    if !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                }
            }
            result.add(size);
        }
        result
    }
}

fn prefix_sum(offsets: &mut [usize]) {
    for i in 1..offsets.len() {
        offsets[i] += offsets[i - 1];
    }
}

fn load_neurons(path: &Path) -> Result<Vec<Neuron>> {
    let mut lines = BufReader::new(File::open(path).context("open neurons.tsv")?).lines();
    let header = lines.next().context("empty neurons.tsv")??;
    let header_fields: Vec<_> = header.split('\t').collect();
    ensure!(
        header_fields.iter().collect::<HashSet<_>>().len() == header_fields.len(),
        "duplicate neurons.tsv header columns"
    );
    let columns: Vec<_> = COLUMNS
        .iter()
        .map(|name| {
            header_fields
                .iter()
                .position(|field| field == name)
                .with_context(|| format!("missing neurons.tsv column {name}"))
        })
        .collect::<Result<_>>()?;
    let mut result = Vec::new();
    let mut ids = HashSet::new();
    for (line_number, line) in lines.enumerate() {
        let line = line?;
        let all_fields: Vec<_> = line.split('\t').collect();
        ensure!(
            all_fields.len() == header_fields.len(),
            "neurons.tsv line {} has {} columns, expected {}",
            line_number + 2,
            all_fields.len(),
            header_fields.len()
        );
        let fields: Vec<_> = columns.iter().map(|&i| all_fields[i]).collect();
        ensure!(
            fields[0].parse::<usize>()? == result.len(),
            "neuron indices must be contiguous from zero"
        );
        let root_id = fields[1].parse().context("invalid root_id")?;
        ensure!(ids.insert(root_id), "duplicate root_id {root_id}");
        let top_nt_conf = if fields[10].is_empty() {
            None
        } else {
            let conf: f64 = fields[10].parse().context("invalid top_nt_conf")?;
            ensure!(conf.is_finite(), "non-finite top_nt_conf");
            Some(conf)
        };
        let in_shiu = match fields[11] {
            "1" | "true" | "True" => true,
            "0" | "false" | "False" | "" => false,
            value => bail!("invalid in_shiu {value:?}"),
        };
        result.push(Neuron {
            root_id,
            super_class: fields[2].into(),
            cell_class: fields[3].into(),
            cell_sub_class: fields[4].into(),
            cell_type: fields[5].into(),
            side: fields[6].into(),
            flow: fields[7].into(),
            nerve: fields[8].into(),
            top_nt: fields[9].into(),
            top_nt_conf,
            in_shiu,
        });
    }
    Ok(result)
}

#[derive(Debug, Serialize)]
pub struct Stats {
    pub n: usize,
    pub e: usize,
    pub total_synapses: u64,
    pub counts_per_super_class: BTreeMap<String, usize>,
    pub in_degree: Distribution,
    pub out_degree: Distribution,
    pub in_synapses: Distribution,
    pub out_synapses: Distribution,
    pub excitatory_synapses: u64,
    pub inhibitory_synapses: u64,
    pub excitatory_synapse_fraction: Option<f64>,
    pub inhibitory_synapse_fraction: Option<f64>,
    pub weak_components: Components,
    pub strong_components: Components,
}

#[derive(Debug, Serialize)]
pub struct Distribution {
    pub min: u64,
    pub max: u64,
    pub mean: f64,
    pub p50: u64,
    pub p90: u64,
    pub p95: u64,
    pub p99: u64,
    pub histogram: BTreeMap<u64, usize>,
}
impl Distribution {
    fn new(mut values: Vec<u64>) -> Self {
        values.sort_unstable();
        let mut histogram = BTreeMap::new();
        for &v in &values {
            *histogram.entry(v).or_insert(0) += 1;
        }
        let q = |p: f64| {
            values
                .get(((values.len().saturating_sub(1)) as f64 * p).floor() as usize)
                .copied()
                .unwrap_or(0)
        };
        Self {
            min: values.first().copied().unwrap_or(0),
            max: values.last().copied().unwrap_or(0),
            mean: if values.is_empty() {
                0.
            } else {
                values.iter().map(|&x| x as f64).sum::<f64>() / values.len() as f64
            },
            p50: q(0.50),
            p90: q(0.90),
            p95: q(0.95),
            p99: q(0.99),
            histogram,
        }
    }
}

#[derive(Debug, Default, Serialize)]
pub struct Components {
    pub count: usize,
    pub largest: usize,
    pub singleton_count: usize,
}
impl Components {
    fn add(&mut self, size: usize) {
        self.count += 1;
        self.largest = self.largest.max(size);
        self.singleton_count += usize::from(size == 1);
    }
}

#[derive(Debug, Serialize)]
pub struct TargetDistance {
    pub idx: usize,
    pub root_id: String,
    pub hops: Option<u32>,
}
#[derive(Debug, Serialize)]
pub struct ReachReport {
    pub source_count: usize,
    pub target_count: usize,
    pub reachable_targets: usize,
    pub unreachable_targets: usize,
    pub reachable_neurons: usize,
    pub hop_histogram: BTreeMap<u32, usize>,
    pub targets: Vec<TargetDistance>,
}
