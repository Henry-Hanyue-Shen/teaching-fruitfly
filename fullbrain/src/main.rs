use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, Subcommand};
use fruitfly_fullbrain::connectome::Connectome;
use fruitfly_fullbrain::engine::AnyEngine;
use fruitfly_fullbrain::exp::{eval_ckpt, run_p1, run_search, P1Args, World};
use fruitfly_fullbrain::lif::{Config, Simulation, DT_MS};
use fruitfly_fullbrain::rate::P1Brain;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "ffb",
    version,
    about = "Full FlyWire v783 graph analysis and Shiu LIF simulation"
)]
struct Cli {
    #[arg(long, global = true, default_value_t = default_threads())]
    threads: usize,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Phase-1 frozen-brain symbolic battery and linear readouts.
    Battery(fruitfly_fullbrain::battery::BatteryArgs),
    /// Structural statistics as JSON on stdout.
    Stats {
        #[arg(long)]
        data: PathBuf,
    },
    /// Multi-source directed BFS; selectors match super_class or cell_type.
    Reach {
        #[arg(long)]
        data: PathBuf,
        #[arg(long, value_delimiter = ',', num_args = 1..)]
        from: Vec<String>,
        #[arg(long, value_delimiter = ',', num_args = 1..)]
        to: Vec<String>,
    },
    /// Independent trials; .json or .tsv output plus a metadata sidecar for TSV.
    Sim {
        #[arg(long)]
        data: PathBuf,
        #[arg(long)]
        stim_root_ids: PathBuf,
        #[arg(long)]
        silence_root_ids: Option<PathBuf>,
        #[arg(long, default_value_t = 150.0)]
        rate: f64,
        #[arg(long, default_value_t = 1000.0)]
        t_ms: f64,
        #[arg(long, default_value_t = 30)]
        trials: u32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, requires = "raster_out")]
        raster_root_ids: Option<PathBuf>,
        #[arg(long, requires = "raster_root_ids")]
        raster_out: Option<PathBuf>,
        #[arg(long)]
        trial_counts_out: Option<PathBuf>,
    },
    /// Rebuild FlyWire v783 neurons, binary edges, and provenance manifest.
    #[cfg(feature = "convert")]
    Convert {
        #[arg(long)]
        raw: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Phase-2 arm on the full brain: frozen floor + reservoir controls, BPTT, or a local rule.
    P1 {
        #[command(flatten)]
        common: P1Common,
        #[arg(long)]
        arm: String,
        #[arg(long, default_value = "counts")]
        init: String,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value_t = 8)]
        epochs: usize,
        #[arg(long, default_value_t = 256)]
        bs: usize,
        #[arg(long, default_value_t = 0.1)]
        lr: f32,
        #[arg(long, default_value_t = 1e-3)]
        l2log: f32,
        #[arg(long, default_value_t = 5.0)]
        sur: f32,
        #[arg(long, default_value = "pre*da")]
        expr: String,
        #[arg(long, default_value_t = 1.0)]
        eta: f32,
        #[arg(long, default_value_t = 0.0)]
        decay: f32,
        #[arg(long, default_value = "const")]
        sched: String,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long, default_value_t = 30)]
        ro_epochs: usize,
        #[arg(long)]
        name: Option<String>,
        /// Selection runs: evaluate only the validation split.
        #[arg(long)]
        no_test: bool,
        #[arg(long)]
        n_train: Option<usize>,
    },
    /// Equal-budget local-rule search on the symbolic task (validation only): `hl` asks an external
    /// proposer (default `codex exec`, read-only sandbox) for rules; `cma` and `random` search the
    /// parametric rule family.
    Search {
        #[command(flatten)]
        common: P1Common,
        #[arg(long)]
        mode: String,
        #[arg(long, default_value_t = 10)]
        budget: usize,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long, default_value = "v1")]
        tag: String,
        /// Replacement proposer command line (placeholders {prompt}, {response_path}, {work_dir}).
        #[arg(long)]
        proposer_cmd: Option<String>,
    },
    /// Evaluate a rate-trained symbolic checkpoint with the CPU Shiu LIF model.
    SpikeValidate(fruitfly_fullbrain::spiking::SpikeValidateArgs),
    /// Markdown tables from a directory of Phase-2 run JSON files.
    Tables {
        #[arg(long)]
        runs: PathBuf,
    },
    /// Evaluate saved checkpoints (learned weights + their stored fixed decoder).
    P1Eval {
        #[command(flatten)]
        common: P1Common,
        /// Checkpoint .npz files.
        #[arg(num_args = 1..)]
        ckpts: Vec<PathBuf>,
        #[arg(long, default_value = "counts")]
        init: String,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
}

#[derive(clap::Args, Clone)]
struct P1Common {
    /// Derived connectome directory (neurons.tsv, edges.bin, manifest.json).
    #[arg(long)]
    data: PathBuf,
    /// Old mushroom-body neuron sets (neurons.csv, alpn_type_order_seed11.csv).
    #[arg(long)]
    mb: PathBuf,
    #[arg(long, default_value = "symbolic")]
    task: String,
    /// cpu or cuda
    #[arg(long, default_value = "cpu")]
    backend: String,
    #[arg(long, default_value_t = 0)]
    device: usize,
    /// Output directory (run JSON, logs/, ckpt/).
    #[arg(long, default_value = "runs")]
    out_dir: PathBuf,
}

fn with_engine<F>(brain: P1Brain, common: &P1Common, f: F) -> Result<()>
where
    F: FnOnce(&mut AnyEngine) -> Result<()>,
{
    let mut eng = AnyEngine::new(brain, &common.backend, common.device)?;
    f(&mut eng)
}

fn default_threads() -> usize {
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(12)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    ensure!(
        (1..=256).contains(&cli.threads),
        "--threads / RAYON_NUM_THREADS must be in 1..=256"
    );
    if matches!(
        cli.command,
        Command::P1 { .. } | Command::P1Eval { .. } | Command::Search { .. } | Command::Battery(_)
    ) {
        rayon::ThreadPoolBuilder::new()
            .num_threads(cli.threads)
            .build_global()?;
    }
    match cli.command {
        Command::Battery(args) => {
            fruitfly_fullbrain::battery::run(&args)?;
        }
        Command::P1 {
            common,
            arm,
            init,
            seed,
            epochs,
            bs,
            lr,
            l2log,
            sur,
            expr,
            eta,
            decay,
            sched,
            resume,
            ro_epochs,
            name,
            no_test,
            n_train,
        } => {
            let world = World::load(&common.data, &common.mb)?;
            let d = world.data(&common.task)?;
            let args = P1Args {
                arm,
                task: common.task.clone(),
                init: init.clone(),
                seed,
                epochs,
                bs,
                lr,
                l2log,
                sur,
                expr,
                eta,
                decay,
                sched,
                resume,
                ro_epochs,
                name,
                no_test,
                n_train,
                backend: common.backend.clone(),
            };
            let brain = world.brain(init.parse()?, seed)?;
            drop(world);
            with_engine(brain, &common, |eng| {
                run_p1(eng, &d, &args, &common.out_dir).map(|_| ())
            })?;
        }
        Command::SpikeValidate(args) => {
            fruitfly_fullbrain::spiking::run_spike_validate(&args, cli.threads)?;
        }
        Command::Tables { runs } => {
            print!("{}", fruitfly_fullbrain::tables::tables(&runs)?);
        }
        Command::Search {
            common,
            mode,
            budget,
            seed,
            tag,
            proposer_cmd,
        } => {
            let world = World::load(&common.data, &common.mb)?;
            let d = world.data(&common.task)?;
            let brain = world.brain(fruitfly_fullbrain::rate::Init::Counts, seed)?;
            drop(world);
            fs::create_dir_all(&common.out_dir)?;
            with_engine(brain, &common, |eng| {
                let r = run_search(
                    eng,
                    &d,
                    &mode,
                    budget,
                    seed,
                    proposer_cmd.as_deref(),
                    &tag,
                    &common.out_dir,
                )?;
                println!("BEST {}", r["best"]);
                Ok(())
            })?;
        }
        Command::P1Eval {
            common,
            ckpts,
            init,
            seed,
            out,
        } => {
            let world = World::load(&common.data, &common.mb)?;
            let d = world.data(&common.task)?;
            let brain = world.brain(init.parse()?, seed)?;
            drop(world);
            let mut all = vec![];
            with_engine(brain, &common, |eng| {
                for c in &ckpts {
                    let r = eval_ckpt(eng, &d, &common.task, c)?;
                    println!("{r}");
                    all.push(r);
                }
                Ok(())
            })?;
            fs::write(&out, serde_json::to_string_pretty(&all)?)?;
        }
        #[cfg(feature = "convert")]
        Command::Convert { raw, out } => {
            let manifest = fruitfly_fullbrain::convert::run_convert(&raw, &out)?;
            serde_json::to_writer_pretty(std::io::stdout().lock(), &manifest)?;
            println!();
        }
        Command::Stats { data } => {
            let graph = Connectome::load(&data)?;
            serde_json::to_writer_pretty(std::io::stdout().lock(), &graph.stats())?;
            println!();
        }
        Command::Reach { data, from, to } => {
            let graph = Connectome::load(&data)?;
            let result = graph.reach(&graph.select(&from)?, &graph.select(&to)?)?;
            serde_json::to_writer_pretty(std::io::stdout().lock(), &result)?;
            println!();
        }
        Command::Sim {
            data,
            stim_root_ids,
            silence_root_ids,
            rate,
            t_ms,
            trials,
            seed,
            out,
            raster_root_ids,
            raster_out,
            trial_counts_out,
        } => {
            ensure!(trials > 0, "--trials must be positive");
            let config = Config {
                rate_hz: rate,
                duration_ms: t_ms,
                seed,
                trial: 0,
                threads: cli.threads,
            };
            config.steps()?;
            let format = out.extension().and_then(|s| s.to_str()).unwrap_or("");
            ensure!(format == "json" || format == "tsv", "--out must end in .json or .tsv");
            let load_start = Instant::now();
            let graph = Connectome::load(&data)?;
            let load_seconds = load_start.elapsed().as_secs_f64();
            let stim = read_root_ids(&stim_root_ids, &graph)?;
            let silence = silence_root_ids
                .as_deref()
                .map(|p| read_root_ids(p, &graph))
                .transpose()?
                .unwrap_or_default();
            let raster_selection = raster_root_ids
                .as_deref()
                .map(|p| read_root_ids(p, &graph))
                .transpose()?
                .unwrap_or_default();
            // Avoid accidental overwrite between requested artifacts or source files.
            let sidecar = out.with_extension("metadata.json");
            let mut output_paths = vec![out.as_path()];
            output_paths.extend(raster_out.as_deref());
            output_paths.extend(trial_counts_out.as_deref());
            if format == "tsv" {
                output_paths.push(&sidecar);
            }
            let output_paths: Vec<_> = output_paths.iter().map(|p| absolute_path(p)).collect::<Result<_>>()?;
            ensure!(
                output_paths.iter().collect::<HashSet<_>>().len() == output_paths.len(),
                "output paths must be distinct"
            );
            let mut input_paths = vec![
                stim_root_ids.clone(),
                data.join("neurons.tsv"),
                data.join("edges.bin"),
                data.join("manifest.json"),
            ];
            input_paths.extend(silence_root_ids);
            input_paths.extend(raster_root_ids);
            for input in input_paths {
                ensure!(
                    !output_paths.contains(&absolute_path(&input)?),
                    "output would overwrite input {}",
                    input.display()
                );
            }
            let mut raster_file = raster_out.as_deref().map(writer).transpose()?;
            if let Some(f) = &mut raster_file {
                writeln!(f, "trial\tidx\troot_id\tstep\ttime_ms")?;
            }
            let mut trial_file = trial_counts_out.as_deref().map(writer).transpose()?;
            if let Some(f) = &mut trial_file {
                writeln!(f, "trial\tidx\troot_id\tspike_count\trate_hz")?;
            }
            let mut totals = vec![0u64; graph.neurons.len()];
            let mut means = vec![0.0; graph.neurons.len()];
            let mut m2 = vec![0.0; graph.neurons.len()];
            let mut trial_seconds = Vec::new();
            let mut trial_total_spikes = Vec::new();
            let sim_start = Instant::now();
            for trial in 0..trials {
                let start = Instant::now();
                let mut trial_config = config.clone();
                trial_config.trial = trial as u64;
                let mut simulation = Simulation::new(&graph, trial_config, &stim, &silence, &raster_selection)?;
                simulation.run()?;
                trial_seconds.push(start.elapsed().as_secs_f64());
                let counts = simulation.spike_counts();
                trial_total_spikes.push(counts.iter().sum::<u64>());
                for (i, count) in counts.into_iter().enumerate() {
                    totals[i] = totals[i].checked_add(count).context("spike count overflow")?;
                    let rate_hz = count as f64 * 1000.0 / t_ms;
                    let delta = rate_hz - means[i];
                    means[i] += delta / (trial + 1) as f64;
                    m2[i] += delta * (rate_hz - means[i]);
                    if let Some(f) = &mut trial_file {
                        writeln!(f, "{trial}\t{i}\t{}\t{count}\t{rate_hz:.9}", graph.neurons[i].root_id)?;
                    }
                }
                if let Some(f) = &mut raster_file {
                    for spike in simulation.raster() {
                        writeln!(
                            f,
                            "{trial}\t{}\t{}\t{}\t{:.6}",
                            spike.neuron, graph.neurons[spike.neuron].root_id, spike.step, spike.time_ms
                        )?;
                    }
                }
                eprintln!(
                    "trial {}/{trials}: {:.3} s, {} spikes",
                    trial + 1,
                    trial_seconds.last().unwrap(),
                    trial_total_spikes.last().unwrap()
                );
            }
            if let Some(f) = &mut raster_file {
                f.flush()?;
            }
            if let Some(f) = &mut trial_file {
                f.flush()?;
            }
            let simulation_and_optional_output_seconds = sim_start.elapsed().as_secs_f64();
            let rows: Vec<_> = graph
                .neurons
                .iter()
                .enumerate()
                .map(|(idx, neuron)| RateRow {
                    idx,
                    root_id: neuron.root_id.to_string(),
                    super_class: neuron.super_class.clone(),
                    total_spikes: totals[idx],
                    mean_spike_count: totals[idx] as f64 / trials as f64,
                    mean_rate_hz: means[idx],
                    sample_sd_rate_hz: if trials > 1 {
                        Some((m2[idx] / (trials - 1) as f64).sqrt())
                    } else {
                        None
                    },
                })
                .collect();
            let metadata = serde_json::json!({
                "model": "Shiu LIF; exact linear steps; Brian schedule; N=1 Bernoulli PoissonInput",
                "crate_version": env!("CARGO_PKG_VERSION"), "dt_ms": DT_MS, "config": config,
                "trials": trials, "n": graph.neurons.len(), "e": graph.edges.len(),
                "stimulated_root_ids": stim.iter().map(|&i| graph.neurons[i].root_id.to_string()).collect::<Vec<_>>(),
                "silenced_root_ids": silence.iter().map(|&i| graph.neurons[i].root_id.to_string()).collect::<Vec<_>>(),
                "input_manifest": graph.manifest, "load_seconds": load_seconds,
                "trial_seconds": trial_seconds, "trial_total_spikes": trial_total_spikes,
                "simulation_and_optional_output_seconds": simulation_and_optional_output_seconds,
                "sd_definition": "sample standard deviation across trial rates; null/empty for one trial"
            });
            let mut output = writer(&out)?;
            if format == "json" {
                serde_json::to_writer(&mut output, &serde_json::json!({"metadata":metadata, "neurons": rows}))?;
                writeln!(output)?;
            } else {
                writeln!(
                    output,
                    "idx\troot_id\tsuper_class\ttotal_spikes\tmean_spike_count\tmean_rate_hz\tsample_sd_rate_hz"
                )?;
                for row in rows {
                    writeln!(
                        output,
                        "{}\t{}\t{}\t{}\t{:.9}\t{:.9}\t{}",
                        row.idx,
                        row.root_id,
                        row.super_class,
                        row.total_spikes,
                        row.mean_spike_count,
                        row.mean_rate_hz,
                        row.sample_sd_rate_hz.map(|sd| format!("{sd:.9}")).unwrap_or_default()
                    )?;
                }
                let mut meta_file = writer(&sidecar)?;
                serde_json::to_writer_pretty(&mut meta_file, &metadata)?;
                meta_file.flush()?;
            }
            output.flush()?;
            eprintln!(
                "loaded {:.3} s; simulation and optional output {:.3} s; wrote {}",
                load_seconds,
                simulation_and_optional_output_seconds,
                out.display()
            );
        }
    }
    Ok(())
}

fn writer(path: &Path) -> Result<BufWriter<File>> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    Ok(BufWriter::new(
        File::create(path).with_context(|| format!("create {}", path.display()))?,
    ))
}

fn absolute_path(path: &Path) -> Result<PathBuf> {
    if path.exists() {
        return Ok(path.canonicalize()?);
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut normalized = PathBuf::new();
    for part in absolute.components() {
        match part {
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            std::path::Component::CurDir => {}
            value => normalized.push(value.as_os_str()),
        }
    }
    Ok(normalized)
}

fn read_root_ids(path: &Path, graph: &Connectome) -> Result<Vec<usize>> {
    let lookup: HashMap<_, _> = graph.neurons.iter().enumerate().map(|(i, n)| (n.root_id, i)).collect();
    let contents = fs::read_to_string(path).with_context(|| format!("read root IDs {}", path.display()))?;
    let mut ids = Vec::new();
    for line in contents.lines() {
        let line = line.split('#').next().unwrap_or("");
        for token in line
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|t| !t.is_empty())
        {
            if token == "root_id" {
                continue;
            }
            let root: u64 = token.parse().with_context(|| format!("invalid root ID {token:?}"))?;
            match lookup.get(&root) {
                Some(&i) => ids.push(i),
                None => bail!("root ID {root} is not present in neurons.tsv"),
            }
        }
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

#[derive(Serialize)]
struct RateRow {
    idx: usize,
    root_id: String,
    super_class: String,
    total_spikes: u64,
    mean_spike_count: f64,
    mean_rate_hz: f64,
    sample_sd_rate_hz: Option<f64>,
}
