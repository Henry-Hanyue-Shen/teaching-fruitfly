//! Rate-trained checkpoint transfer into the full-brain Shiu LIF model.
//! Every presentation starts at rest. Calibration uses only training-input w0 spikes.
use crate::connectome::Connectome;
use crate::exp::{load_ckpt, World};
use crate::lif::{Config, Simulation, DT_MS, WEIGHT_MV};
use crate::npy::{read_npz, write_npz, Array};
use crate::p1::FixedDecoder;
use crate::rate::{Init, P1Brain, RunCfg};
use crate::tasks::TaskData;
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const DURATION_MS: f64 = 300.0;
const DURATION_S: f32 = 0.3;

#[derive(Clone, Debug, clap::Args)]
pub struct SpikeValidateArgs {
    #[arg(long)]
    pub data: PathBuf,
    #[arg(long)]
    pub mb: PathBuf,
    #[arg(long)]
    pub checkpoint: PathBuf,
    #[arg(long, default_value = ".")]
    pub out_dir: PathBuf,
    #[arg(long, default_value_t = 512)]
    pub n_test: usize,
    #[arg(long, default_value_t = 512)]
    pub n_calibration: usize,
    #[arg(long, default_value_t = 710000)]
    pub poisson_seed: u64,
    #[arg(long, default_value_t = 128)]
    pub rate_batch: usize,
}

/// Install only canonical KC→MBON magnitudes, in the checkpoint's edge order.
/// All other entries retain the CPU LIF's exact original f64 Shiu values.
pub fn replacement_weights(con: &Connectome, brain: &P1Brain, w: &[f32]) -> Result<Vec<f64>> {
    ensure!(w.len() == brain.n_plastic(), "plastic weight count mismatch");
    ensure!(
        w.iter().all(|v| v.is_finite() && *v >= 0.0),
        "invalid plastic magnitude"
    );
    let mut kpos = vec![None; con.neurons.len()];
    let mut mpos = kpos.clone();
    for (j, &i) in brain.sets.kc.iter().enumerate() {
        kpos[i] = Some(j as u32);
    }
    for (j, &i) in brain.sets.mbon.iter().enumerate() {
        mpos[i] = Some(j as u32);
    }
    let mut weights = Vec::with_capacity(con.edges.len());
    let mut ep = 0;
    for (pre, &kp) in kpos.iter().enumerate() {
        for edge in con.outgoing(pre) {
            let original = edge.sign as f64 * edge.syn_count as f64 * WEIGHT_MV;
            if let (Some(k), Some(m)) = (kp, mpos[edge.post as usize]) {
                ensure!(
                    ep < w.len() && brain.ek[ep] == k && brain.em[ep] == m && edge.sign == 1,
                    "canonical plastic topology mismatch"
                );
                weights.push(WEIGHT_MV * w[ep] as f64);
                ep += 1;
            } else {
                weights.push(original);
            }
        }
    }
    ensure!(ep == w.len(), "incomplete plastic block");
    Ok(weights)
}

fn validate_checkpoint(path: &Path, brain: &P1Brain, classes: &[usize]) -> Result<()> {
    let z = read_npz(path)?;
    let get = |key: &str| z.get(key).with_context(|| format!("missing checkpoint array {key}"));
    for (key, expected) in [("kc", &brain.sets.kc), ("mbon", &brain.sets.mbon)] {
        let a = get(key)?;
        ensure!(matches!(a, Array::I64(..)), "{key} must contain integer indices");
        ensure!(a.shape() == [expected.len()], "invalid {key} shape");
        ensure!(
            a.to_i64() == expected.iter().map(|&i| i as i64).collect::<Vec<_>>(),
            "{key} ordering differs"
        );
    }
    for (key, expected) in [("ek", &brain.ek), ("em", &brain.em)] {
        let a = get(key)?;
        ensure!(matches!(a, Array::I64(..)), "{key} must contain integer indices");
        ensure!(a.shape() == [expected.len()], "invalid {key} shape");
        ensure!(
            a.to_i64() == expected.iter().map(|&i| i as i64).collect::<Vec<_>>(),
            "{key} topology differs"
        );
    }
    for key in ["w", "w0"] {
        let a = get(key)?;
        ensure!(a.shape() == [brain.n_plastic()], "invalid {key} shape");
        ensure!(
            a.to_f32().iter().all(|v| v.is_finite() && *v >= 0.0),
            "invalid {key} magnitude"
        );
    }
    let m = brain.sets.mbon.len();
    for key in ["dec_mu", "dec_sd"] {
        let a = get(key)?.to_f32();
        ensure!(a.len() == m && a.iter().all(|v| v.is_finite()), "invalid {key}");
        ensure!(key != "dec_sd" || a.iter().all(|v| *v > 0.0), "nonpositive decoder SD");
    }
    for (h, &c) in classes.iter().enumerate() {
        let key = format!("dec_D{h}");
        let a = get(&key)?;
        ensure!(
            a.shape() == [c, m] && a.to_f32().iter().all(|v| v.is_finite()),
            "invalid {key}"
        );
    }
    Ok(())
}

#[derive(Default)]
struct SpikeFeatures {
    mbon: Vec<i64>,
    alpn: Vec<i64>,
    kc: Vec<i64>,
    wall_seconds: f64,
}

fn spike_features(
    world: &World,
    data: &TaskData,
    ids: &[usize],
    weights: &[f64],
    seed: u64,
    label: &str,
) -> Result<SpikeFeatures> {
    let start = Instant::now();
    let completed = AtomicUsize::new(0);
    let rows = ids
        .par_iter()
        .map(|&id| -> Result<_> {
            let cfg = Config {
                rate_hz: 0.0,
                duration_ms: DURATION_MS,
                seed,
                trial: id as u64,
                threads: 1,
            };
            let mut sim = Simulation::new_with_rates(
                &world.con,
                cfg,
                &data.in_idx,
                &data.x[id * data.n_in..(id + 1) * data.n_in],
                &[],
                &[],
            )?;
            sim.set_edge_weights_mv(weights)?;
            sim.run()?;
            let gather = |set: &[usize]| set.iter().map(|&i| sim.state(i).spike_count as i64).collect::<Vec<_>>();
            let row = (
                gather(&world.sets.mbon),
                gather(&world.sets.alpn),
                gather(&world.sets.kc),
            );
            let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
            if done.is_multiple_of(8) || done == ids.len() {
                eprintln!(
                    "{label}: {done}/{} samples, {:.1} s, {:.3} samples/s",
                    ids.len(),
                    start.elapsed().as_secs_f64(),
                    done as f64 / start.elapsed().as_secs_f64()
                );
            }
            Ok(row)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut out = SpikeFeatures::default();
    for (mbon, alpn, kc) in rows {
        out.mbon.extend(mbon);
        out.alpn.extend(alpn);
        out.kc.extend(kc);
    }
    out.wall_seconds = start.elapsed().as_secs_f64();
    Ok(out)
}

fn rate_features(brain: &P1Brain, data: &TaskData, ids: &[usize], batch: usize) -> (Vec<f32>, f64) {
    let start = Instant::now();
    let mut rates = Vec::new();
    for (bno, chunk) in ids.chunks(batch).enumerate() {
        let x: Vec<_> = chunk
            .iter()
            .flat_map(|&id| data.x[id * data.n_in..(id + 1) * data.n_in].iter().copied())
            .collect();
        let (out, _) = brain.run(&data.in_idx, &x, chunk.len(), &RunCfg::default(), &[], false, false);
        rates.extend(out.mbon);
        eprintln!(
            "rate: {}/{} samples, {:.1} s",
            ((bno + 1) * batch).min(ids.len()),
            ids.len(),
            start.elapsed().as_secs_f64()
        );
    }
    (rates, start.elapsed().as_secs_f64())
}

fn count_rates(counts: &[i64]) -> Vec<f32> {
    counts.iter().map(|&c| c as f32 / DURATION_S).collect()
}

/// Training-only mean and sample SD, floored at 1 Hz. Decoder matrices are cloned unchanged.
pub fn recalibrate(dec: &FixedDecoder, features: &[f32]) -> Result<FixedDecoder> {
    ensure!(
        dec.m > 0 && features.len().is_multiple_of(dec.m),
        "calibration shape mismatch"
    );
    let n = features.len() / dec.m;
    ensure!(
        n >= 2 && features.iter().all(|v| v.is_finite()),
        "invalid calibration features"
    );
    let mut out = dec.clone();
    out.mu.fill(0.0);
    for row in features.chunks_exact(dec.m) {
        for (sum, &v) in out.mu.iter_mut().zip(row) {
            *sum += v;
        }
    }
    out.mu.iter_mut().for_each(|v| *v /= n as f32);
    out.sd.fill(0.0);
    for row in features.chunks_exact(dec.m) {
        for j in 0..dec.m {
            out.sd[j] += (row[j] - out.mu[j]).powi(2);
        }
    }
    out.sd
        .iter_mut()
        .for_each(|v| *v = (*v / (n - 1) as f32).sqrt().max(1.0));
    Ok(out)
}

fn score(dec: &FixedDecoder, features: &[f32], labels: &[i64], tasks: &[String]) -> (Value, Vec<i64>) {
    let n = features.len() / dec.m;
    let heads = tasks.len();
    let accuracy = dec.acc(features, labels, heads);
    let logits = dec.logits(features);
    let mut predictions = vec![0; n * heads];
    let mut result = serde_json::Map::new();
    for (h, task) in tasks.iter().enumerate() {
        let c = dec.n_classes[h];
        let mut hist = BTreeMap::new();
        let mut correct = 0;
        let mut total = 0;
        for s in 0..n {
            let row = &logits[h][s * c..(s + 1) * c];
            let mut pred = 0;
            for j in 1..c {
                if row[j] > row[pred] {
                    pred = j;
                }
            }
            predictions[s * heads + h] = pred as i64;
            if labels[s * heads + h] >= 0 {
                total += 1;
                correct += usize::from(pred as i64 == labels[s * heads + h]);
                *hist.entry(pred).or_insert(0usize) += 1;
            }
        }
        let p = accuracy[h];
        let nn = total as f64;
        let denominator = 1.0 + 1.96f64.powi(2) / nn;
        let center = (p + 1.96f64.powi(2) / (2.0 * nn)) / denominator;
        let radius = 1.96 * (p * (1.0 - p) / nn + 1.96f64.powi(2) / (4.0 * nn * nn)).sqrt() / denominator;
        result.insert(
            task.clone(),
            json!({
                "accuracy": p, "correct": correct, "n": total,
                "wilson_95": if total > 0 { Some([center - radius, center + radius]) } else { None },
                "uniform_chance": 1.0 / c as f64,
                "n_predicted_classes": hist.len(), "prediction_histogram": hist,
                "dominant_prediction_fraction": hist.values().max().map(|&k| k as f64 / nn),
            }),
        );
    }
    (Value::Object(result), predictions)
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn median(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    Some((sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) / 2.0)
}

/// Pearson coefficients across paired samples; exactly constant columns yield null.
pub fn correlations(rate: &[f32], spike: &[f32], indices: &[usize]) -> Value {
    let m = indices.len();
    assert!(m > 0 && rate.len() == spike.len() && rate.len().is_multiple_of(m));
    let n = rate.len() / m;
    assert!(n >= 2);
    let mut values = Vec::new();
    let mut varying = Vec::new();
    let mut per_mbon = Vec::new();
    for j in 0..m {
        let mx = (0..n).map(|s| rate[s * m + j] as f64).sum::<f64>() / n as f64;
        let my = (0..n).map(|s| spike[s * m + j] as f64).sum::<f64>() / n as f64;
        let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
        for s in 0..n {
            let x = rate[s * m + j] as f64 - mx;
            let y = spike[s * m + j] as f64 - my;
            xx += x * x;
            yy += y * y;
            xy += x * y;
        }
        let den = (xx * yy).sqrt();
        let corr = (den > 0.0).then(|| xy / den);
        let sx = (xx / n as f64).sqrt();
        let sy = (yy / n as f64).sqrt();
        if let Some(r) = corr {
            values.push(r);
            if sx >= 1.0 && sy >= 1.0 {
                varying.push(r);
            }
        }
        per_mbon.push(json!({"global_index": indices[j], "pearson": corr,
            "rate_mean_hz": mx, "spike_mean_hz": my, "rate_sd_hz": sx, "spike_sd_hz": sy}));
    }
    json!({"definition": "Pearson across the same test stimuli, separately for each MBON",
        "valid_mbons": values.len(), "undefined_constant_mbons": m - values.len(),
        "mean_valid": mean(&values), "median_valid": median(&values),
        "min_valid": values.iter().copied().reduce(f64::min), "max_valid": values.iter().copied().reduce(f64::max),
        "mbons_with_both_sd_ge_1hz": varying.len(), "mean_pearson_both_sd_ge_1hz": mean(&varying),
        "median_pearson_both_sd_ge_1hz": median(&varying), "per_mbon": per_mbon})
}

fn activity(features: &[f32], width: usize) -> Value {
    json!({"mean_hz": features.iter().map(|&v| v as f64).sum::<f64>() / features.len() as f64,
        "max_hz": features.iter().copied().reduce(f32::max),
        "nonzero_fraction": features.iter().filter(|&&v| v > 0.0).count() as f64 / features.len() as f64,
        "silent_samples": features.chunks_exact(width).filter(|r| r.iter().all(|&v| v == 0.0)).count()})
}

fn add_counts(artifact: &mut BTreeMap<String, Array>, prefix: &str, features: SpikeFeatures, n: usize, world: &World) {
    for (name, counts, width) in [
        ("mbon", features.mbon, world.sets.mbon.len()),
        ("alpn", features.alpn, world.sets.alpn.len()),
        ("kc", features.kc, world.sets.kc.len()),
    ] {
        artifact.insert(
            format!("{prefix}_spike_counts_{name}"),
            Array::I64(counts, vec![n, width]),
        );
    }
}

/// Run the symbolic transfer protocol and write JSON, Markdown and an auditable feature archive.
/// The pool bounds both rate parallelism and independent single-threaded LIF samples.
pub fn run_spike_validate(args: &SpikeValidateArgs, threads: usize) -> Result<Value> {
    ensure!((1..=12).contains(&threads), "spike validation requires 1..=12 threads");
    ensure!((2..=2048).contains(&args.n_test), "n-test must be 2..=2048");
    ensure!(
        (2..=4096).contains(&args.n_calibration),
        "n-calibration must be 2..=4096"
    );
    ensure!((1..=128).contains(&args.rate_batch), "rate-batch must be 1..=128");
    ensure!(args.poisson_seed <= u64::MAX - 100000, "Poisson seed overflow");
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    pool.install(|| run_inner(args, threads))
}

fn run_inner(args: &SpikeValidateArgs, threads: usize) -> Result<Value> {
    let start = Instant::now();
    std::fs::create_dir_all(&args.out_dir)?;
    let stem = args
        .checkpoint
        .file_stem()
        .context("checkpoint has no filename")?
        .to_string_lossy();
    let name = format!("spike_validate_{stem}");
    let json_path = args.out_dir.join(format!("{name}.json"));
    let artifact_path = args.out_dir.join(format!("{name}_features.npz"));
    let snapshot_path = args.out_dir.join(format!("{name}_checkpoint.npz"));
    ensure!(
        snapshot_path != args.checkpoint,
        "snapshot must differ from source checkpoint"
    );
    std::fs::write(&snapshot_path, std::fs::read(&args.checkpoint)?)?;
    eprintln!("Loading full brain and symbolic data");
    let world = World::load(&args.data, &args.mb)?;
    let data = world.data("symbolic")?;
    let mut brain = P1Brain::new(&world.con, world.sets.clone(), Init::Counts, 1.0, None)?;
    validate_checkpoint(&snapshot_path, &brain, &data.n_classes)?;
    let (w, w0, dec) = load_ckpt(&snapshot_path, &brain, &data.n_classes)?;
    let train = data.split("train").context("missing train split")?;
    let test = data.split("test").context("missing test split")?;
    ensure!(
        train.start == 0 && train.end == 4096 && test.start == 5120,
        "unexpected symbolic splits"
    );
    let train_ids: Vec<_> = (train.start..train.start + args.n_calibration).collect();
    let test_ids: Vec<_> = (test.start..test.start + args.n_test).collect();
    let m = world.sets.mbon.len();
    let labels: Vec<_> = test_ids
        .iter()
        .flat_map(|&i| data.y[i * data.n_heads..(i + 1) * data.n_heads].iter().copied())
        .collect();
    let input: Vec<_> = test_ids
        .iter()
        .flat_map(|&i| data.x[i * data.n_in..(i + 1) * data.n_in].iter().copied())
        .collect();
    let requested_mean = input.iter().map(|&v| v as f64).sum::<f64>() / input.len() as f64;
    let mut artifact = BTreeMap::new();
    artifact.insert(
        "test_sample_ids".into(),
        Array::I64(test_ids.iter().map(|&i| i as i64).collect(), vec![args.n_test]),
    );
    artifact.insert(
        "calibration_sample_ids".into(),
        Array::I64(train_ids.iter().map(|&i| i as i64).collect(), vec![args.n_calibration]),
    );
    artifact.insert(
        "test_labels".into(),
        Array::I64(labels.clone(), vec![args.n_test, data.n_heads]),
    );
    artifact.insert(
        "test_patterns".into(),
        Array::I64(test_ids.iter().map(|&i| data.p[i] as i64).collect(), vec![args.n_test]),
    );
    artifact.insert(
        "input_alpn_hz".into(),
        Array::F32(input.clone(), vec![args.n_test, data.n_in]),
    );
    artifact.insert(
        "mbon_global_indices".into(),
        Array::I64(world.sets.mbon.iter().map(|&i| i as i64).collect(), vec![m]),
    );
    for (h, d) in dec.d.iter().enumerate() {
        artifact.insert(format!("dec_D{h}"), Array::F32(d.clone(), vec![dec.n_classes[h], m]));
    }
    let weights0 = replacement_weights(&world.con, &brain, &w0)?;
    eprintln!("Calibrating with {} training samples at w0", args.n_calibration);
    let calibration = spike_features(
        &world,
        &data,
        &train_ids,
        &weights0,
        args.poisson_seed + 100000,
        "calibration",
    )?;
    let cal_rates = count_rates(&calibration.mbon);
    let cal_seconds = calibration.wall_seconds;
    let recalibrated = recalibrate(&dec, &cal_rates)?;
    for (key, v) in [
        ("fixed_mu", &dec.mu),
        ("fixed_sd", &dec.sd),
        ("recalibrated_mu", &recalibrated.mu),
        ("recalibrated_sd", &recalibrated.sd),
    ] {
        artifact.insert(key.into(), Array::F32(v.clone(), vec![1, m]));
    }
    add_counts(&mut artifact, "calibration", calibration, args.n_calibration, &world);
    write_npz(&artifact_path, &artifact)?;
    let mut arms = serde_json::Map::new();
    let mut performance = json!({"calibration": {"spike_wall_seconds": cal_seconds, "samples_per_second": args.n_calibration as f64 / cal_seconds}});
    for (arm, weight) in [("w0", &w0), ("trained", &w)] {
        eprintln!("Evaluating {arm} on {} test samples", args.n_test);
        let trained_weights;
        let weights = if arm == "w0" {
            &weights0
        } else {
            trained_weights = replacement_weights(&world.con, &brain, weight)?;
            &trained_weights
        };
        let spikes = spike_features(&world, &data, &test_ids, weights, args.poisson_seed, arm)?;
        brain.set_plastic(weight);
        let (rates, rate_seconds) = rate_features(&brain, &data, &test_ids, args.rate_batch);
        let spike_rates = count_rates(&spikes.mbon);
        let alpn_rates = count_rates(&spikes.alpn);
        let kc_rates = count_rates(&spikes.kc);
        let mut result = json!({});
        for (mode, f, decoder) in [
            ("rate_fixed_z", &rates, &dec),
            ("spiking_fixed_z", &spike_rates, &dec),
            ("spiking_recalibrated_z", &spike_rates, &recalibrated),
        ] {
            let (scores, preds) = score(decoder, f, &labels, &data.tasks);
            result[mode] = scores;
            artifact.insert(
                format!("{arm}_{mode}_predictions"),
                Array::I64(preds, vec![args.n_test, data.n_heads]),
            );
        }
        result["per_mbon_rate_correlation"] = correlations(&rates, &spike_rates, &world.sets.mbon);
        result["rate_activity"] = activity(&rates, m);
        result["spiking_activity"] = activity(&spike_rates, m);
        result["kc_spiking_activity"] = activity(&kc_rates, world.sets.kc.len());
        result["input_activity"] = json!({"requested_mean_hz": requested_mean,
            "observed_mean_hz": alpn_rates.iter().map(|&v| v as f64).sum::<f64>() / alpn_rates.len() as f64,
            "mean_absolute_rate_error_hz": alpn_rates.iter().zip(&input).map(|(&a, &b)| (a as f64 - b as f64).abs()).sum::<f64>() / input.len() as f64});
        performance[arm] = json!({"spike_wall_seconds": spikes.wall_seconds, "rate_wall_seconds": rate_seconds,
            "samples_per_second": args.n_test as f64 / spikes.wall_seconds});
        artifact.insert(format!("{arm}_rate_mbon"), Array::F32(rates, vec![args.n_test, m]));
        add_counts(&mut artifact, arm, spikes, args.n_test, &world);
        write_npz(&artifact_path, &artifact)?;
        arms.insert(arm.into(), result);
    }
    let spike_seconds = cal_seconds
        + performance["w0"]["spike_wall_seconds"].as_f64().unwrap()
        + performance["trained"]["spike_wall_seconds"].as_f64().unwrap();
    let result = json!({
        "schema_version": "p1-spiking-rust-v1", "name": name, "checkpoint": args.checkpoint,
        "checkpoint_snapshot": snapshot_path, "feature_artifact": artifact_path, "json_path": json_path,
        "tasks": data.tasks, "arms": arms, "performance": performance,
        "protocol": {"n_test": args.n_test, "n_calibration": args.n_calibration, "duration_ms": DURATION_MS,
            "spike_dt_ms": DT_MS, "rate_steps": 100, "rate_dt": 0.004, "rate_batch": args.rate_batch,
            "test_first": test_ids[0], "test_last": test_ids[args.n_test - 1],
            "test_sample_ids": test_ids, "calibration_sample_ids": train_ids,
            "dataset_seed": 7, "dataset_default_sizes": [4096, 1024, 2048],
            "poisson_seed_test": args.poisson_seed, "poisson_seed_calibration": args.poisson_seed + 100000,
            "poisson_stream": "ChaCha8Rng; SplitMix64-derived mix_seed(seed, trial=global sample ID); stream=global neuron index; one f64 uniform per input neuron per tick",
            "paired_poisson_streams": true, "recalibration": "w0 spikes on training inputs only; f32 mean and sample SD ddof=1 floored at 1 Hz; stored decoder matrices unchanged"},
        "graph_audit": {"neurons": brain.n, "edges": world.con.edges.len(), "plastic_edges": brain.n_plastic(),
            "frozen_edges": world.con.edges.len() - brain.n_plastic(), "all_nonplastic_values_unchanged": true,
            "checkpoint_topology_matches": true, "plastic_signs_positive": true,
            "w0_equals_original_synapse_counts": w0 == brain.counts_orig, "w_equals_w0": w == w0,
            "weight_relative_l2_change": (w.iter().zip(&w0).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / w0.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().max(1e-60)).sqrt(),
            "spiking_units": "mV per spike; plastic magnitude * 0.275; no tau_syn factor"},
        "calibration": {"weight_arm": "w0", "split": "train", "labels_used": false, "activity": activity(&cal_rates, m)},
        "environment": {"engine": "Rust CPU", "sample_threads": threads, "lif_threads_per_sample": 1, "lif_precision": "f64", "rate_precision": "f32"},
        "limitations": ["Poisson streams differ from torch; comparisons with the reference are statistical, not bitwise.",
            "CPU LIF uses f64 states and weights, while the GPU reference uses f32 and different sparse reductions.",
            "Spikes count the full 300 ms from rest; rate features average the second half of 100 steps at 4 ms.",
            "External ALPN event rates are not clamped ALPN output rates.",
            "One Poisson realization per stimulus; Wilson intervals cover finite-sample uncertainty only.",
            "Training-input rate features and trained-weight calibration trials are omitted because neither enters calibration or test scoring."],
        "spike_samples_per_second": (args.n_calibration + 2 * args.n_test) as f64 / spike_seconds,
        "wall_seconds": start.elapsed().as_secs_f64(),
    });
    std::fs::write(&json_path, serde_json::to_string_pretty(&result)? + "\n")?;
    std::fs::write(args.out_dir.join(format!("{name}.md")), markdown_report(&result))?;
    eprintln!(
        "Complete: {}, wall {:.1} s",
        json_path.display(),
        start.elapsed().as_secs_f64()
    );
    Ok(result)
}

/// Six-column comparison plus the input and constant-prediction diagnostics.
pub fn markdown_report(result: &Value) -> String {
    let mut out = format!("# Rate-trained, spiking-evaluated checkpoint\n\nCheckpoint: `{}`.\n\n{} test samples (IDs {}–{}), {} separate training calibration samples.\n\n",
        result["checkpoint"].as_str().unwrap_or(""), result["protocol"]["n_test"], result["protocol"]["test_first"], result["protocol"]["test_last"], result["protocol"]["n_calibration"]);
    out.push_str("| Head | Rate w0 | Rate trained | Spikes w0, fixed z | Spikes trained, fixed z | Spikes w0, recalibrated z | Spikes trained, recalibrated z |\n|---|---:|---:|---:|---:|---:|---:|\n");
    for task in result["tasks"].as_array().unwrap() {
        let task = task.as_str().unwrap();
        let _ = write!(out, "| {task} |");
        for mode in ["rate_fixed_z", "spiking_fixed_z", "spiking_recalibrated_z"] {
            for arm in ["w0", "trained"] {
                let _ = write!(
                    out,
                    " {:.2}% |",
                    100.0 * result["arms"][arm][mode][task]["accuracy"].as_f64().unwrap()
                );
            }
        }
        out.push('\n');
    }
    out.push_str("\n| Weights | Mean rate MBON Hz | Mean spiking MBON Hz | Valid Pearson features | Mean Pearson | ALPN requested Hz | ALPN observed Hz |\n|---|---:|---:|---:|---:|---:|---:|\n");
    for arm in ["w0", "trained"] {
        let a = &result["arms"][arm];
        let correlation = a["per_mbon_rate_correlation"]["mean_valid"]
            .as_f64()
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "undefined".into());
        let _ = writeln!(
            out,
            "| {arm} | {:.3} | {:.3} | {} | {} | {:.3} | {:.3} |",
            a["rate_activity"]["mean_hz"].as_f64().unwrap(),
            a["spiking_activity"]["mean_hz"].as_f64().unwrap(),
            a["per_mbon_rate_correlation"]["valid_mbons"],
            correlation,
            a["input_activity"]["requested_mean_hz"].as_f64().unwrap(),
            a["input_activity"]["observed_mean_hz"].as_f64().unwrap()
        );
    }
    out.push_str("\n| Trained spiking head | Fixed z classes | Fixed z dominant fraction | Recalibrated z classes | Recalibrated z dominant fraction |\n|---|---:|---:|---:|---:|\n");
    for task in result["tasks"].as_array().unwrap() {
        let task = task.as_str().unwrap();
        let _ = write!(out, "| {task} |");
        for mode in ["spiking_fixed_z", "spiking_recalibrated_z"] {
            let d = &result["arms"]["trained"][mode][task];
            let _ = write!(
                out,
                " {} | {:.2}% |",
                d["n_predicted_classes"],
                100.0 * d["dominant_prediction_fraction"].as_f64().unwrap()
            );
        }
        out.push('\n');
    }
    out.push_str("\nA single predicted class reflects label frequencies rather than stimulus-dependent classification. Per-head histograms, Wilson intervals and per-MBON correlations are in the JSON; constant-feature correlations are null.\n\nCalibration uses only w0 training-input spike features, sample SD (ddof=1) floored at 1 Hz, and unchanged checkpoint decoder matrices.\n\n");
    let _ = writeln!(out, "Wall time: {:.1} s; spiking throughput: {:.3} samples/s; {} sample threads. Test seed {}; calibration seed {}. Global sample IDs domain-separate trials; global neuron indices select ChaCha8 streams.\n", result["wall_seconds"].as_f64().unwrap(), result["spike_samples_per_second"].as_f64().unwrap(), result["environment"]["sample_threads"], result["protocol"]["poisson_seed_test"], result["protocol"]["poisson_seed_calibration"]);
    for limit in result["limitations"].as_array().unwrap() {
        let _ = writeln!(out, "- {}", limit.as_str().unwrap());
    }
    out
}
