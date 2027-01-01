//! Phase-1 frozen-brain symbolic battery and reference comparison tables.

use crate::battery_readout::{self, Samples};
use crate::connectome::Connectome;
use crate::engine::AnyEngine;
use crate::exp::World;
use crate::nprng::NpRng;
use crate::p1::Engine;
use crate::rate::{P1Brain, Sets, TAU_S, W_SYN};
use crate::readout::ReadoutCfg;
use crate::tasks::{self, OldMbSets, SYMBOLIC_TASKS};
use anyhow::{bail, ensure, Context, Result};
use half::f16;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const HOLDOUT_TASKS: [&str; 7] = [
    "xor2",
    "parity3",
    "equal3",
    "add3x3_mod8",
    "listops1",
    "digits_sum_mod10",
    "digits_sum",
];
pub const SELECTED_TASKS: [&str; 8] = [
    "xor2",
    "parity4",
    "parity5",
    "parity8",
    "random_table8",
    "add3x3_mod8",
    "listops1",
    "digits_sum_mod10",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "snake_case")]
#[value(rename_all = "snake_case")]
pub enum Variant {
    Full,
    MbOnly,
    ShuffleDeg,
    SignShuffle,
}
impl Variant {
    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::MbOnly => "mb_only",
            Self::ShuffleDeg => "shuffle_deg",
            Self::SignShuffle => "sign_shuffle",
        }
    }
}

#[derive(Debug, Clone, clap::Args)]
pub struct BatteryArgs {
    #[arg(long)]
    pub data: PathBuf,
    #[arg(long)]
    pub mb: PathBuf,
    #[arg(long, value_enum, default_value = "full")]
    pub variant: Variant,
    #[arg(long, default_value = "cpu")]
    pub backend: String,
    #[arg(long, default_value_t = 0)]
    pub device: usize,
    #[arg(long, default_value_t = 1.0)]
    pub gain: f32,
    #[arg(long, default_value_t = 25600)]
    pub n_train: usize,
    #[arg(long, default_value_t = 10240)]
    pub n_val: usize,
    #[arg(long, default_value_t = 30)]
    pub epochs: usize,
    #[arg(long, default_value_t = 512)]
    pub batch: usize,
    #[arg(long, default_value = "0,1", value_delimiter = ',')]
    pub seeds: Vec<u64>,
    #[arg(long, default_value = "out/battery")]
    pub out: PathBuf,
    /// Optional directory of reference symbolic_<variant>_g1.0.json files.
    #[arg(long)]
    pub reference: Option<PathBuf>,
}

#[derive(Debug, serde::Serialize)]
pub struct GraphInfo {
    #[serde(rename = "E")]
    pub edges: usize,
    pub coalesced_edges: usize,
    pub self_loops: usize,
    pub inh_syn_frac: f64,
}

/// Apply the control before coalescing, in original `(pre, post)` edge order.
/// The returned graph is wholly frozen, including KC->MBON connections of either sign.
pub fn variant_brain(
    con: &Connectome,
    sets: Sets,
    variant: Variant,
    gain: f32,
    seed: u64,
) -> Result<(P1Brain, GraphInfo)> {
    let n = con.neurons.len();
    let mut cls = vec![0; n];
    for (&k, set) in [1, 2, 3].iter().zip([&sets.alpn, &sets.kc, &sets.mbon]) {
        for &i in set {
            cls[i] = k;
        }
    }
    let mut edges: Vec<(u32, u32, f32, f32)> = Vec::with_capacity(con.edges.len());
    for pre in 0..n {
        for e in con.outgoing(pre) {
            let post = e.post as usize;
            if variant == Variant::MbOnly && !matches!((cls[pre], cls[post]), (1, 2) | (2, 3) | (3, 2) | (3, 3)) {
                continue;
            }
            edges.push((pre as u32, e.post, e.syn_count as f32, e.sign as f32));
        }
    }
    let mut rng = NpRng::new(seed);
    if variant == Variant::ShuffleDeg {
        let post: Vec<u32> = edges.iter().map(|e| e.1).collect();
        for (e, p) in edges.iter_mut().zip(rng.permutation(post.len())) {
            e.1 = post[p];
        }
    }
    if variant == Variant::SignShuffle {
        let mut signs = vec![1.0; n];
        let mut has = vec![false; n];
        for &(pre, _, _, sign) in &edges {
            signs[pre as usize] = sign;
            has[pre as usize] = true;
        }
        let has: Vec<usize> = has.iter().enumerate().filter_map(|(i, &v)| v.then_some(i)).collect();
        let shuffled = rng.permutation(has.len());
        let old = signs.clone();
        for (i, p) in has.iter().zip(shuffled) {
            signs[*i] = old[has[p]];
        }
        for e in &mut edges {
            e.3 = signs[e.0 as usize];
        }
    }
    let counts: Vec<f32> = edges.iter().map(|e| e.2).collect();
    let inhibitory: Vec<f32> = edges.iter().filter(|e| e.3 < 0.0).map(|e| e.2).collect();
    let mut info = GraphInfo {
        edges: edges.len(),
        coalesced_edges: 0,
        self_loops: edges.iter().filter(|e| e.0 == e.1).count(),
        inh_syn_frac: (pairwise_sum(&inhibitory) / pairwise_sum(&counts)) as f64,
    };
    let weighted = edges
        .into_iter()
        .map(|(pre, post, count, sign)| (pre, post, sign * count * W_SYN * gain * TAU_S))
        .collect();
    let brain = P1Brain::from_frozen_edges(n, sets, gain, weighted)?;
    info.coalesced_edges = brain.e_frozen;
    Ok((brain, info))
}

// Float32 contiguous pairwise sum with eight accumulators and 128-element recursion blocks.
fn pairwise_sum(x: &[f32]) -> f32 {
    if x.len() < 8 {
        return x.iter().fold(-0.0, |a, &b| a + b);
    }
    if x.len() <= 128 {
        let mut r: [f32; 8] = x[..8].try_into().unwrap();
        let end = x.len() - x.len() % 8;
        for row in x[8..end].chunks_exact(8) {
            for i in 0..8 {
                r[i] += row[i];
            }
        }
        let mut sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &x[end..] {
            sum += v;
        }
        sum
    } else {
        let mut mid = x.len() / 2;
        mid -= mid % 8;
        pairwise_sum(&x[..mid]) + pairwise_sum(&x[mid..])
    }
}

pub struct Stimuli {
    pub patterns: Vec<u8>,
    pub drive: Vec<f32>,
    pub rates: Vec<f32>,
    pub labels: Vec<i64>,
    pub n_classes: Vec<usize>,
    pub rail_load: [usize; 16],
}

/// Exactly one pattern draw for all rows, followed by sample-major normal noise, seed seven.
pub fn stimuli(mb: &OldMbSets, n_train: usize, n_val: usize) -> Result<Stimuli> {
    let (rail, rail_load) = tasks::rails(&mb.alpn_type, &mb.alpn_order)?;
    let n = n_train.checked_add(n_val).context("sample count overflow")?;
    ensure!(n > 0 && !rail.is_empty(), "empty stimuli");
    let mut rng = NpRng::new(7);
    let patterns: Vec<u8> = rng.integers(0, 256, n).iter().map(|&v| v as u8).collect();
    let mut drive = Vec::with_capacity(n * rail.len());
    let mut labels = Vec::with_capacity(n * SYMBOLIC_TASKS.len());
    let mut n_classes = vec![0; SYMBOLIC_TASKS.len()];
    for &p in &patterns {
        for &r in &rail {
            let on = ((p >> (r / 2)) & 1) == u8::from(r % 2 == 0);
            drive.push((0.1 + 0.8 * f64::from(on) + rng.normal(0.0, 0.15)).clamp(0.0, 1.0) as f32);
        }
        for (h, task) in SYMBOLIC_TASKS.iter().enumerate() {
            let y = tasks::label(task, p);
            labels.push(y);
            n_classes[h] = n_classes[h].max((y + 1) as usize);
        }
    }
    let rates = drive.iter().map(|&v| 150.0 * v).collect();
    Ok(Stimuli {
        patterns,
        drive,
        rates,
        labels,
        n_classes,
        rail_load,
    })
}

/// Population sets in reference insertion order; draw order is part of the protocol.
pub fn readouts(world: &World, seed: u64) -> Result<Vec<(String, Vec<usize>)>> {
    let con = &world.con;
    let n = con.neurons.len();
    let mut isin = vec![false; n];
    for &i in &world.mb.alpn {
        isin[i] = true;
    }
    for (i, neuron) in con.neurons.iter().enumerate() {
        if matches!(neuron.cell_type.as_str(), "R7" | "R8" | "R1-6") {
            isin[i] = true;
        }
    }
    let exclude = |s: &[usize]| s.iter().copied().filter(|&i| !isin[i]).collect::<Vec<_>>();
    let by_class = |class: &str| {
        con.neurons
            .iter()
            .enumerate()
            .filter_map(|(i, n)| (n.super_class == class && !isin[i]).then_some(i))
            .collect::<Vec<_>>()
    };
    let central = by_class("central");
    let optic = by_class("optic");
    let non_in: Vec<usize> = (0..n).filter(|&i| !isin[i]).collect();
    ensure!(
        central.len() >= 5177 && optic.len() >= 5177 && non_in.len() >= central.len(),
        "readout populations too small for battery"
    );
    let mut rng = NpRng::new(1000 + seed);
    let mut choose = |set: &[usize], k| {
        let mut v = rng.choice_without_replacement(set, k);
        v.sort_unstable();
        v
    };
    let central_rand = choose(&central, 5177);
    let all_rand = choose(&non_in, 5177);
    let all32k = choose(&non_in, central.len());
    let optic_rand = choose(&optic, 5177);
    Ok(vec![
        ("KC".into(), exclude(&world.mb.kc)),
        ("MBON".into(), exclude(&world.mb.mbon)),
        ("DN".into(), by_class("descending")),
        ("central".into(), central),
        ("central_rand5177".into(), central_rand),
        ("all_rand5177".into(), all_rand),
        ("all_rand32k".into(), all32k),
        ("VPN".into(), by_class("visual_projection")),
        ("optic_rand5177".into(), optic_rand),
    ])
}

fn save(path: &Path, value: &Value) -> Result<()> {
    let temp = path.with_extension("json.tmp");
    std::fs::write(&temp, serde_json::to_vec_pretty(value)?)?;
    std::fs::rename(temp, path)?;
    Ok(())
}

/// Run one variant, writing a partial JSON after every completed seed and held-out task.
pub fn run(args: &BatteryArgs) -> Result<Value> {
    ensure!(
        args.n_train > 0 && args.n_val > 0 && args.epochs > 0 && !args.seeds.is_empty(),
        "empty training configuration"
    );
    ensure!((1..=512).contains(&args.batch), "batch must be in 1..=512");
    let wall = Instant::now();
    let world = World::load(&args.data, &args.mb)?;
    let ro = readouts(&world, 0)?;
    let (brain, info) = variant_brain(&world.con, world.sets.clone(), args.variant, args.gain, 0)?;
    let eng = AnyEngine::new(brain, &args.backend, args.device)?;
    let stim = stimuli(&world.mb, args.n_train, args.n_val)?;
    let n = stim.patterns.len();
    let ni = world.mb.alpn.len();
    let hn = SYMBOLIC_TASKS.len();
    let all: Vec<usize> = (0..world.con.neurons.len()).collect();
    let mut feats: Vec<Vec<f32>> = ro.iter().map(|(_, set)| Vec::with_capacity(n * set.len())).collect();
    let mut activity = BTreeMap::<String, f64>::new();
    let mut activity_sets: Vec<(&str, Vec<usize>)> = vec![("KC", world.mb.kc.clone()), ("MBON", world.mb.mbon.clone())];
    for (name, class) in [
        ("DN", "descending"),
        ("central", "central"),
        ("VPN", "visual_projection"),
        ("optic", "optic"),
        ("motor", "motor"),
    ] {
        activity_sets.push((
            name,
            world
                .con
                .neurons
                .iter()
                .enumerate()
                .filter_map(|(i, n)| (n.super_class == class).then_some(i))
                .collect(),
        ));
    }
    activity_sets.push((
        "R7R8",
        world
            .con
            .neurons
            .iter()
            .enumerate()
            .filter_map(|(i, n)| matches!(n.cell_type.as_str(), "R7" | "R8").then_some(i))
            .collect(),
    ));
    println!(
        "{} graph {} edges ({} coalesced), {} samples",
        args.variant.name(),
        info.edges,
        info.coalesced_edges,
        n
    );
    let path = args
        .out
        .join(format!("symbolic_{}_g{:.1}.json", args.variant.name(), args.gain));
    std::fs::create_dir_all(&args.out)?;
    let mut result = json!({"variant": args.variant.name(), "gain": args.gain, "E": info.edges,
        "coalesced_edges": info.coalesced_edges, "self_loops": info.self_loops, "inh_syn_frac": info.inh_syn_frac,
        "rail_load": stim.rail_load, "n_train": args.n_train, "n_val": args.n_val,
        "sim_seconds": 0.0, "activity": {}, "tasks": SYMBOLIC_TASKS, "n_classes": stim.n_classes,
        "readouts": {}, "engine": "rust", "backend": args.backend, "epochs": args.epochs, "seeds": args.seeds,
        "feature_precision": "f16 rounded, stored f32", "readout_shuffle": "CPU MT19937 randperm", "complete": false,
        "moment_reduction": "reference A6000 CUDA layout: 84 SM, 1536 resident threads/SM",
        "readout_threads": rayon::current_num_threads(),
        "simulation_samples": 0, "simulation_complete": false});
    save(&path, &result)?;
    let sim = Instant::now();
    let mut batches = 0;
    for start in (0..n).step_by(args.batch) {
        let end = (start + args.batch).min(n);
        let b = end - start;
        let out = eng.forward(&world.mb.alpn, &stim.rates[start * ni..end * ni], b, &[&all], true)?;
        let raw = &out.extra[0];
        let width = all.len();
        let st = out.stats.context("missing activity statistics")?;
        ensure!(!st.nan && raw.iter().all(|v| v.is_finite()), "nonfinite rate output");
        for (key, value) in [
            ("frac_active", st.frac_active),
            (
                "mean_rate",
                raw.iter().map(|&x| x as f64).sum::<f64>() / raw.len() as f64,
            ),
            ("max_rate", st.max_rate),
            ("frac_saturated(>400Hz)", st.frac_sat),
            ("settle_delta", st.settle_delta),
        ] {
            *activity.entry(key.into()).or_default() += value;
        }
        for (name, set) in &activity_sets {
            let active: usize = raw
                .par_chunks(width)
                .map(|row| set.iter().filter(|&&i| row[i] > 0.5).count())
                .sum();
            *activity.entry(format!("active_{name}")).or_default() += active as f64 / (b * set.len()) as f64;
        }
        feats.par_iter_mut().zip(ro.par_iter()).for_each(|(f, (_, set))| {
            for row in raw.chunks_exact(width) {
                f.extend(set.iter().map(|&i| f16::from_f32(row[i]).to_f32()));
            }
        });
        batches += 1;
        println!(
            "{} features {end}/{n} {:.1}s",
            args.variant.name(),
            sim.elapsed().as_secs_f64()
        );
        result["simulation_samples"] = json!(end);
        result["sim_seconds"] = json!(sim.elapsed().as_secs_f64());
        result["wall_seconds"] = json!(wall.elapsed().as_secs_f64());
        result["activity"] = json!(activity
            .iter()
            .map(|(k, v)| (k.clone(), v / batches as f64))
            .collect::<BTreeMap<_, _>>());
        save(&path, &result)?;
    }
    for value in activity.values_mut() {
        *value /= batches as f64;
    }
    let sim_seconds = sim.elapsed().as_secs_f64();
    drop(eng); // Dense readouts use CPU GEMM; release device memory after simulation.
    result["sim_seconds"] = json!(sim_seconds);
    result["activity"] = json!(activity);
    result["simulation_complete"] = json!(true);
    save(&path, &result)?;
    feats.push(stim.drive.iter().map(|&v| f16::from_f32(v).to_f32()).collect());
    let mut names: Vec<(String, usize)> = ro.iter().map(|(nm, s)| (nm.clone(), s.len())).collect();
    names.push(("input_ALPN".into(), ni));
    let train_rows: Vec<usize> = (0..args.n_train).collect();
    let val_rows: Vec<usize> = (args.n_train..n).collect();
    let heads: Vec<usize> = (0..hn).collect();
    let mut jobs: Vec<_> = names.into_iter().zip(feats).collect();
    // Each fit has an independent generator and zero initialization. Prioritize the
    // milestone's central readout for the final, potentially time-limited control.
    if args.variant == Variant::SignShuffle {
        let central = jobs.iter().position(|((name, _), _)| name == "central").unwrap();
        jobs.swap(0, central);
    }
    result["fit_order"] = json!(jobs.iter().map(|((name, _), _)| name).collect::<Vec<_>>());
    save(&path, &result)?;
    for ((name, dim), full_features) in jobs {
        let (f, effective_dim) = battery_readout::compact_zero_columns(&full_features, dim);
        drop(full_features);
        let mut entry = json!({"dim": dim, "effective_dim": effective_dim, "runs": [], "holdout25": {}});
        let samples = Samples {
            features: &f,
            dim: effective_dim,
            reference_dim: dim,
            labels: &stim.labels,
            heads: hn,
            rows: &[],
            selected_heads: &[],
        };
        for &seed in &args.seeds {
            let run = battery_readout::train(
                &samples.select(&train_rows, &heads),
                &samples.select(&val_rows, &heads),
                &stim.n_classes,
                &ReadoutCfg {
                    epochs: args.epochs,
                    bs: args.batch,
                    seed,
                    ..Default::default()
                },
            );
            println!(
                "{} {name} dim={dim}/{effective_dim} seed={seed} {:.1}s final_val={:?}",
                args.variant.name(),
                run.seconds,
                run.final_val
            );
            entry["runs"].as_array_mut().unwrap().push(serde_json::to_value(run)?);
            result["readouts"][&name] = entry.clone();
            result["wall_seconds"] = json!(wall.elapsed().as_secs_f64());
            save(&path, &result)?;
        }
        for task in HOLDOUT_TASKS {
            let h = SYMBOLIC_TASKS.iter().position(|&t| t == task).unwrap();
            let ho = tasks::ho_mask(task)?;
            let tr: Vec<usize> = train_rows
                .iter()
                .copied()
                .filter(|&s| !ho[stim.patterns[s] as usize] && stim.labels[s * hn + h] >= 0)
                .collect();
            let va: Vec<usize> = val_rows
                .iter()
                .copied()
                .filter(|&s| ho[stim.patterns[s] as usize] && stim.labels[s * hn + h] >= 0)
                .collect();
            if tr.is_empty() || va.is_empty() {
                bail!("empty holdout split for {task}; increase sample counts");
            }
            let run = battery_readout::train(
                &samples.select(&tr, &[h]),
                &samples.select(&va, &[h]),
                &[stim.n_classes[h]],
                &ReadoutCfg {
                    epochs: args.epochs,
                    bs: args.batch,
                    seed: 0,
                    ..Default::default()
                },
            );
            entry["holdout25"][task] = json!({"final_val": run.final_val[0], "best_val": run.best_val[0], "final_train": run.final_train[0],
                "n_heldout_combos": ho.iter().filter(|&&v| v).count(), "seconds": run.seconds});
            println!(
                "{} {name} holdout {task} {:.4} {:.1}s",
                args.variant.name(),
                run.final_val[0],
                run.seconds
            );
            result["readouts"][&name] = entry.clone();
            result["wall_seconds"] = json!(wall.elapsed().as_secs_f64());
            save(&path, &result)?;
        }
        entry["final_val_mean"] = json!((0..hn)
            .map(|h| entry["runs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["final_val"][h].as_f64().unwrap())
                .sum::<f64>()
                / args.seeds.len() as f64)
            .collect::<Vec<_>>());
        result["readouts"][&name] = entry;
        save(&path, &result)?;
        write_tables(&args.out, args.reference.as_deref())?;
    }
    result["complete"] = json!(true);
    result["wall_seconds"] = json!(wall.elapsed().as_secs_f64());
    save(&path, &result)?;
    write_tables(&args.out, args.reference.as_deref())?;
    Ok(result)
}

/// Build tables from available completed readout runs; absent results are shown explicitly.
pub fn write_tables(out: &Path, reference: Option<&Path>) -> Result<()> {
    let mut text = String::from("# Symbolic battery: Rust and reference\n\nFinal-epoch validation accuracy (%), mean over completed seeds. Each cell is Rust / reference; — means unavailable. Partial runs are explicitly identified below.\n\n");
    let columns = [
        ("full", "KC"),
        ("full", "DN"),
        ("full", "central"),
        ("full", "central_rand5177"),
        ("full", "all_rand32k"),
        ("mb_only", "KC"),
        ("shuffle_deg", "central"),
        ("sign_shuffle", "central"),
        ("full", "input_ALPN"),
    ];
    let load = |dir: &Path, variant| -> Option<Value> {
        serde_json::from_slice(&std::fs::read(dir.join(format!("symbolic_{variant}_g1.0.json"))).ok()?).ok()
    };
    let rust: BTreeMap<_, _> = ["full", "shuffle_deg", "mb_only", "sign_shuffle"]
        .into_iter()
        .filter_map(|v| load(out, v).map(|r| (v, r)))
        .collect();
    let refs: BTreeMap<_, _> = ["full", "shuffle_deg", "mb_only", "sign_shuffle"]
        .into_iter()
        .filter_map(|v| reference.and_then(|d| load(d, v)).map(|r| (v, r)))
        .collect();
    for (v, r) in &rust {
        text.push_str(&format!(
            "- {v}: {}, {:.1} s, {} train / {} validation, {} epochs; {} simulated samples.\n",
            if r["complete"].as_bool() == Some(true) {
                "complete"
            } else {
                "partial"
            },
            r["wall_seconds"].as_f64().unwrap_or(0.0),
            r["n_train"],
            r["n_val"],
            r["epochs"],
            r["simulation_samples"]
        ));
    }
    for holdout in [false, true] {
        if holdout {
            text.push_str("\n## Held-out relevant combinations\n\nFinal-epoch accuracy (%), readout seed 0.\n");
        }
        text.push_str("\n| task |");
        for (v, r) in &columns {
            text.push_str(&format!(" {v}:{r} |"));
        }
        text.push_str("\n|---|");
        for _ in columns {
            text.push_str("---:|");
        }
        text.push('\n');
        let tasks: &[&str] = if holdout { &HOLDOUT_TASKS } else { &SELECTED_TASKS };
        for &task in tasks {
            text.push_str(&format!("| {task} |"));
            for (v, readout) in columns {
                let acc = |map: &BTreeMap<&str, Value>| -> Option<f64> {
                    let r = map.get(v)?;
                    if holdout {
                        return r["readouts"][readout]["holdout25"][task]["final_val"].as_f64();
                    }
                    let h = r["tasks"].as_array()?.iter().position(|t| t.as_str() == Some(task))?;
                    let runs = r["readouts"][readout]["runs"].as_array()?;
                    if runs.is_empty() {
                        return None;
                    }
                    Some(runs.iter().filter_map(|r| r["final_val"][h].as_f64()).sum::<f64>() / runs.len() as f64)
                };
                let fmt = |a: Option<f64>| a.map(|v| format!("{:.1}", 100.0 * v)).unwrap_or_else(|| "—".into());
                text.push_str(&format!(" {} / {} |", fmt(acc(&rust)), fmt(acc(&refs))));
            }
            text.push('\n');
        }
    }
    text.push_str("\n## Activity\n\n| variant | edges | inhibitory synapse fraction | active | KC active | DN active | MBON active | settle delta Hz |\n|---|---:|---:|---:|---:|---:|---:|---:|\n");
    for (v, r) in rust {
        let a = &r["activity"];
        text.push_str(&format!(
            "| {v} | {} | {:.6} | {:.6} | {:.6} | {:.6} | {:.6} | {:.6} |\n",
            r["E"],
            r["inh_syn_frac"].as_f64().unwrap_or(f64::NAN),
            a["frac_active"].as_f64().unwrap_or(f64::NAN),
            a["active_KC"].as_f64().unwrap_or(f64::NAN),
            a["active_DN"].as_f64().unwrap_or(f64::NAN),
            a["active_MBON"].as_f64().unwrap_or(f64::NAN),
            a["settle_delta"].as_f64().unwrap_or(f64::NAN)
        ));
    }
    let temp = out.join(format!(".tables_symbolic_rust.{}.tmp", std::process::id()));
    std::fs::write(&temp, text)?;
    std::fs::rename(temp, out.join("tables_symbolic_rust.md"))?;
    Ok(())
}
