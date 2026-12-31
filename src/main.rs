//! `fruitfly` command-line interface.

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use teaching_fruitfly::bench::{self, Condition, KcMbonWiring, Overrides};
use teaching_fruitfly::dataset::{AlpnKcWiring, DataConfig, Dataset};
use teaching_fruitfly::flywire::Connectome;
use teaching_fruitfly::interface::{RailAssignment, RailCode, TypeOrder};
use teaching_fruitfly::metrics::{append_jsonl, write_summary_csv, RunRecord};
use teaching_fruitfly::model::{KcMbonWeights, KcResponse};
use teaching_fruitfly::tasks;
use teaching_fruitfly::train::{self, Rule};

#[derive(Parser)]
#[command(
    name = "fruitfly",
    version,
    about = "Teaching a fixed FlyWire mushroom-body circuit logical/symbolic tasks (feasibility, not gain)"
)]
struct Cli {
    /// Connectome export directory (default: $FRUITFLY_DATA_DIR or the committed data/flywire_mb_v783).
    #[arg(long, global = true)]
    data: Option<PathBuf>,
    /// Worker threads (default: min(8, available cores); the host may be shared).
    #[arg(long, global = true)]
    threads: Option<usize>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(clap::Args, Clone, Debug)]
struct SizeArgs {
    /// Seeds (comma-separated). Seed = minibatch order + noise draw + decoder draw.
    #[arg(long)]
    seeds: Option<String>,
    /// Override epochs.
    #[arg(long)]
    epochs: Option<usize>,
    /// Override learning rate.
    #[arg(long)]
    lr: Option<f32>,
    /// Override number of noisy training samples (reference: 51,200).
    #[arg(long)]
    n_train: Option<usize>,
    /// Override number of noisy validation samples (reference: 10,240).
    #[arg(long)]
    n_val: Option<usize>,
    /// Override input noise sigma (reference: 0.15).
    #[arg(long)]
    sigma: Option<f32>,
    /// Use a Rust-native shuffled ALPN-type order with this seed instead of the declared seed-11 order.
    #[arg(long)]
    rail_seed: Option<u64>,
    /// Minibatch size (reference: 512).
    #[arg(long)]
    batch_size: Option<usize>,
}

impl SizeArgs {
    fn overrides(&self) -> Overrides {
        Overrides {
            epochs: self.epochs,
            lr: self.lr,
            n_train: self.n_train,
            n_val: self.n_val,
            sigma: self.sigma,
            rail_seed: self.rail_seed,
            batch_size: self.batch_size,
        }
    }
    fn seeds(&self, default: &[u64]) -> Result<Vec<u64>> {
        match &self.seeds {
            None => Ok(default.to_vec()),
            Some(s) => Ok(s
                .split(',')
                .map(|x| x.trim().parse())
                .collect::<std::result::Result<_, _>>()?),
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Print connectome, interface and initial-circuit statistics.
    Inspect {
        /// Also report KC activity under the noisy symbolic interface (n samples).
        #[arg(long, default_value_t = 2048)]
        samples: usize,
    },
    /// List the task battery, conditions and suites.
    Tasks,
    /// Train one condition on one or more tasks.
    Train {
        /// Task names (or groups: core, digits, controls, all), comma-separated.
        #[arg(long, default_value = "xor2")]
        tasks: String,
        #[arg(long, value_enum, default_value_t = Rule::Adamw)]
        rule: Rule,
        #[arg(long, value_enum, default_value_t = RailCode::Dual)]
        code: RailCode,
        #[arg(long, value_enum, default_value_t = AlpnKcWiring::Real)]
        alpn_kc: AlpnKcWiring,
        #[arg(long, value_enum, default_value_t = KcResponse::Lif)]
        kc_response: KcResponse,
        #[arg(long, value_enum, default_value_t = KcMbonWiring::Real)]
        kc_mbon: KcMbonWiring,
        /// Keep only this many random KCs active (lesion).
        #[arg(long)]
        kc_subset: Option<usize>,
        /// Fraction of patterns held out from training.
        #[arg(long, default_value_t = 0.0)]
        holdout: f64,
        #[arg(long)]
        shuffle_labels: bool,
        #[arg(long)]
        frozen: bool,
        #[command(flatten)]
        size: SizeArgs,
        /// Append run records here (JSONL).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Print per-epoch progress.
        #[arg(long)]
        verbose: bool,
    },
    /// Run a named suite (or explicit conditions x tasks) and write runs.jsonl + summary.csv.
    Bench {
        /// smoke | core | controls | digits | long | interface
        #[arg(long, default_value = "smoke")]
        suite: String,
        /// Explicit conditions (comma-separated presets) - replaces the suite's items.
        #[arg(long)]
        conditions: Option<String>,
        /// Task list for --conditions (default: controls subset).
        #[arg(long, default_value = "controls")]
        tasks: String,
        #[command(flatten)]
        size: SizeArgs,
        /// Output directory.
        #[arg(long, default_value = "work/bench")]
        out_dir: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let threads = cli.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
    });
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    match cli.cmd {
        Cmd::Tasks => {
            println!(
                "{:<20} {:<14} {:<12} {:>3}  {:<8} description",
                "task", "legacy name", "family", "C", "patterns"
            );
            for t in tasks::all_tasks() {
                println!(
                    "{:<20} {:<14} {:<12} {:>3}  {:<8} {}",
                    t.name,
                    t.legacy,
                    t.family,
                    t.n_classes,
                    format!("{:?}", t.patterns),
                    t.description
                );
            }
            println!("\nconditions:");
            for (n, d) in bench::CONDITIONS {
                println!("  {n:<24} {d}");
            }
            println!("\nsuites:");
            for s in bench::suites() {
                println!("  {:<10} {} (default seeds {:?})", s.name, s.description, s.seeds);
            }
            Ok(())
        }
        Cmd::Inspect { samples } => inspect(cli.data, samples),
        Cmd::Train {
            tasks,
            rule,
            code,
            alpn_kc,
            kc_response,
            kc_mbon,
            kc_subset,
            holdout,
            shuffle_labels,
            frozen,
            size,
            out,
            verbose,
        } => {
            let conn = Connectome::load(cli.data.as_deref())?;
            let mut cond = Condition::plastic();
            cond.name = "custom".into();
            cond.rule = rule;
            cond.code = code;
            cond.alpn_kc = alpn_kc;
            cond.kc_response = kc_response;
            cond.kc_mbon = kc_mbon;
            cond.kc_subset = kc_subset;
            cond.holdout = holdout;
            cond.shuffle_labels = shuffle_labels;
            cond.frozen = frozen;
            let seeds = size.seeds(&[0])?;
            let mut jobs = Vec::new();
            for &seed in &seeds {
                for task in tasks::parse_list(&tasks)? {
                    jobs.push(bench::Job {
                        suite: "train".into(),
                        condition: cond.clone(),
                        task,
                        seed,
                    });
                }
            }
            let ov = size.overrides();
            if verbose {
                // per-epoch progress for a single job
                if jobs.len() == 1 {
                    let j = &jobs[0];
                    let ds = Dataset::build(&conn, &bench::data_config(j, &ov));
                    let w0 = KcMbonWeights::from_projection(&bench::kc_mbon_projection(&conn, j.condition.kc_mbon));
                    let (ytr, yva) = ds.labels(j.task.name);
                    let d = train::TrainConfig::default();
                    let cfg = train::TrainConfig {
                        epochs: ov.epochs.unwrap_or(d.epochs),
                        lr: ov.lr.unwrap_or(d.lr),
                        seed: j.seed,
                        readout_seed: 20_270_000 + j.seed,
                        rule,
                        shuffle_labels,
                        frozen,
                        ..d
                    };
                    train::train(&w0, &ds.train_kc, &ytr, &ds.val_kc, &yva, j.task.n_classes, &cfg, |e| {
                        eprintln!(
                            "epoch {:>3}  val {:.4}  val_loss {:.4}  train_loss {:.4}  train_acc {:.4}",
                            e.epoch, e.val_acc, e.val_loss, e.train_loss, e.train_acc
                        )
                    });
                }
            }
            let mut recs: Vec<RunRecord> = Vec::new();
            bench::run_jobs(&conn, jobs, &ov, true, |r| {
                if let Some(p) = &out {
                    append_jsonl(p, &r).expect("write jsonl");
                }
                recs.push(r);
            })?;
            println!("task,seed,pre_val_acc,best_val_acc,best_epoch,final_val_acc,final_train_acc,secs");
            for r in &recs {
                println!(
                    "{},{},{:.4},{:.4},{},{:.4},{:.4},{}",
                    r.task,
                    r.seed,
                    r.pre_val_acc,
                    r.best_val_acc,
                    r.best_epoch,
                    r.final_val_acc,
                    r.final_train_acc.unwrap_or(f64::NAN),
                    r.secs
                );
            }
            Ok(())
        }
        Cmd::Bench {
            suite,
            conditions,
            tasks,
            size,
            out_dir,
        } => {
            let conn = Connectome::load(cli.data.as_deref())?;
            let all = bench::suites();
            let (name, items, seeds, mut ov) = if let Some(cs) = conditions {
                let items: Vec<(String, String)> =
                    cs.split(',').map(|c| (c.trim().to_string(), tasks.clone())).collect();
                (suite.clone(), items, size.seeds(&[0, 1, 2])?, size.overrides())
            } else {
                let Some(s) = all.iter().find(|s| s.name == suite) else {
                    bail!("unknown suite '{suite}' (see `fruitfly tasks`)");
                };
                let items = s.items.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
                let mut ov = size.overrides();
                ov.epochs = ov.epochs.or(s.epochs);
                ov.n_train = ov.n_train.or(s.n_train);
                ov.n_val = ov.n_val.or(s.n_val);
                (s.name.to_string(), items, size.seeds(s.seeds)?, ov)
            };
            if ov.batch_size == Some(0) {
                ov.batch_size = None;
            }
            let jobs = bench::expand(&name, &items, &seeds)?;
            std::fs::create_dir_all(&out_dir)?;
            let runs = out_dir.join("runs.jsonl");
            eprintln!(
                "suite {name}: {} jobs, seeds {:?}, threads {threads} -> {}",
                jobs.len(),
                seeds,
                runs.display()
            );
            let mut recs = Vec::new();
            bench::run_jobs(&conn, jobs, &ov, true, |r| {
                append_jsonl(&runs, &r).expect("write jsonl");
                recs.push(r);
            })?;
            let table = write_summary_csv(&out_dir.join("summary.csv"), &recs)?;
            print!("{table}");
            Ok(())
        }
    }
}

fn inspect(data: Option<PathBuf>, samples: usize) -> Result<()> {
    let conn = Connectome::load(data.as_deref())?;
    println!("source: {}", conn.source);
    println!(
        "neurons: ALPN {}  KC {}  MBON {}  (ALPN cell types: {})",
        conn.n_alpn,
        conn.n_kc,
        conn.n_mbon,
        conn.alpn_type_order_seed11.len()
    );
    for (name, p) in [
        ("ALPN->KC", &conn.alpn_to_kc),
        ("KC->MBON", &conn.kc_to_mbon),
        ("MBON->KC", &conn.mbon_to_kc),
        ("MBON->MBON", &conn.mbon_to_mbon),
    ] {
        let indeg = p.in_degree();
        let n_post_conn = indeg.iter().filter(|&&d| d > 0).count();
        println!(
            "{name:<11} edges {:>6}  signed synapses {:>7}  inhibitory edges {:>5}  posts with input {}/{}  mean in-degree {:.1}",
            p.n_edges(),
            p.synapse_sum(),
            p.n_inhibitory(),
            n_post_conn,
            p.n_post,
            p.n_edges() as f64 / p.n_post as f64
        );
    }
    for code in [RailCode::Dual, RailCode::Single] {
        let a = RailAssignment::new(&conn, code, TypeOrder::DeclaredSeed11);
        println!(
            "{code:?}-rail interface (declared seed-11 type order): ALPNs per rail {:?}",
            a.load
        );
    }
    let cfg = DataConfig {
        n_train: samples,
        n_val: 256,
        ..Default::default()
    };
    let ds = Dataset::build(&conn, &cfg);
    println!(
        "noisy dual-rail interface ({} samples, sigma {}): KC active fraction {:.4}, mean KC rate {:.2} Hz",
        samples,
        cfg.sigma,
        ds.train_kc.active_fraction(),
        ds.train_kc.mean_value()
    );
    let w0 = KcMbonWeights::from_projection(&conn.kc_to_mbon);
    let rows: Vec<usize> = (0..ds.train_kc.n_rows()).collect();
    let r0 = train::mbon_rates(&w0, &ds.train_kc, &rows);
    let (_, _, n_silent) = train::standardisation(&r0, conn.n_mbon);
    let mean_rate = r0.iter().map(|&x| x as f64).sum::<f64>() / r0.len() as f64;
    println!(
        "initial KC->MBON (real counts x {:.6}): {} plastic edges, mean MBON rate {:.2} Hz, silent MBONs {}",
        teaching_fruitfly::model::KC_MBON_INIT_SCALE,
        w0.n_edges(),
        mean_rate,
        n_silent
    );
    Ok(())
}
