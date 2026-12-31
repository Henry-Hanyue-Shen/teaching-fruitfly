//! Named experimental conditions and benchmark suites (the declared battery).

use crate::dataset::{AlpnKcWiring, DataConfig, Dataset};
use crate::flywire::{self, Connectome};
use crate::interface::RailCode;
use crate::metrics::{RunRecord, SCHEMA};
use crate::model::{KcMbonWeights, KcResponse};
use crate::tasks::{self, Task};
use crate::train::{self, Rule, TrainConfig};
use anyhow::{bail, Result};
use serde::Serialize;
use std::time::Instant;

/// KC->MBON wiring used to initialise (and mask) the plastic synapses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum KcMbonWiring {
    /// Real FlyWire topology and synapse counts.
    Real,
    /// Legacy "rewire" control: counts permuted among each KC's *real* targets (topology unchanged).
    ShuffleWeights,
    /// True topology control: each KC's targets redrawn uniformly (out-degree + counts preserved).
    Rewired,
}

pub const KC_MBON_CONTROL_SEED: u64 = 1234;

/// Everything that distinguishes one experimental condition from the main condition.
#[derive(Clone, Debug, Serialize)]
pub struct Condition {
    pub name: String,
    pub code: RailCode,
    pub alpn_kc: AlpnKcWiring,
    pub kc_response: KcResponse,
    pub kc_subset: Option<usize>,
    pub kc_mbon: KcMbonWiring,
    pub holdout: f64,
    pub rule: Rule,
    pub shuffle_labels: bool,
    pub frozen: bool,
    pub epochs: Option<usize>,
    pub lr: Option<f32>,
}

impl Condition {
    pub fn plastic() -> Self {
        Condition {
            name: "plastic".into(),
            code: RailCode::Dual,
            alpn_kc: AlpnKcWiring::Real,
            kc_response: KcResponse::Lif,
            kc_subset: None,
            kc_mbon: KcMbonWiring::Real,
            holdout: 0.0,
            rule: Rule::Adamw,
            shuffle_labels: false,
            frozen: false,
            epochs: None,
            lr: None,
        }
    }

    /// Named presets (legacy group names in brackets in `describe_conditions`).
    pub fn preset(name: &str) -> Result<Self> {
        let mut c = Condition::plastic();
        c.name = name.to_string();
        match name {
            "plastic" => {}
            "frozen" => c.frozen = true,
            "shuffled_labels" => c.shuffle_labels = true,
            "local_rule" => c.rule = Rule::Local,
            "linear_kc" => c.kc_response = KcResponse::Linear,
            "alpn_kc_rewired" => c.alpn_kc = AlpnKcWiring::Rewired,
            "kc_mbon_shuffle_weights" => c.kc_mbon = KcMbonWiring::ShuffleWeights,
            "kc_mbon_rewired" => c.kc_mbon = KcMbonWiring::Rewired,
            "holdout25" => c.holdout = 0.25,
            "single_rail" => c.code = RailCode::Single,
            "kc_subset1000" => c.kc_subset = Some(1000),
            "long200" => {
                c.epochs = Some(200);
                c.lr = Some(3e-3);
            }
            _ => bail!("unknown condition '{name}' (see `fruitfly bench --help`)"),
        }
        Ok(c)
    }
}

pub const CONDITIONS: [(&str, &str); 12] = [
    (
        "plastic",
        "main condition: only KC->MBON numeric weights plastic (legacy group: main)",
    ),
    ("frozen", "no plasticity; pre-training accuracy (frozen)"),
    ("shuffled_labels", "train labels permuted, seed 777 (shuffle)"),
    (
        "local_rule",
        "local three-factor rule instead of the backprop oracle (local_rule)",
    ),
    ("linear_kc", "KC f-I nonlinearity removed (linear_kc)"),
    (
        "alpn_kc_rewired",
        "ALPN->KC presynaptic partners redrawn, degrees kept (pnkc_rewire)",
    ),
    (
        "kc_mbon_shuffle_weights",
        "KC->MBON counts permuted within real targets (legacy kcmbon_rewire)",
    ),
    (
        "kc_mbon_rewired",
        "KC->MBON targets redrawn, degrees + counts kept (new true topology control)",
    ),
    ("holdout25", "25% of bit patterns never seen in training (holdout25)"),
    ("single_rail", "single-rail code instead of dual-rail (single_rail)"),
    ("kc_subset1000", "only 1,000 random KCs keep their activity (kcsub1000)"),
    ("long200", "extended effort: 200 epochs, lr 3e-3 (long200)"),
];

/// A suite = list of (condition, task list) plus default sizes.
pub struct Suite {
    pub name: &'static str,
    pub description: &'static str,
    pub items: Vec<(&'static str, &'static str)>,
    pub epochs: Option<usize>,
    pub n_train: Option<usize>,
    pub n_val: Option<usize>,
    pub seeds: &'static [u64],
}

pub fn suites() -> Vec<Suite> {
    let ctrl = "controls";
    vec![
        Suite {
            name: "smoke",
            description: "seconds-scale end-to-end check (3 epochs, 4,096 train / 1,024 val samples)",
            items: vec![("plastic", "and2,xor2,parity3"), ("frozen", "xor2")],
            epochs: Some(3),
            n_train: Some(4096),
            n_val: Some(1024),
            seeds: &[0],
        },
        Suite {
            name: "core",
            description: "main symbolic battery, plastic + frozen, all 24 core tasks (30 epochs)",
            items: vec![("plastic", "core"), ("frozen", "core")],
            epochs: None,
            n_train: None,
            n_val: None,
            seeds: &[0, 1, 2],
        },
        Suite {
            name: "controls",
            description: "11-task control subset under every control condition",
            items: vec![
                ("shuffled_labels", ctrl),
                ("local_rule", ctrl),
                ("linear_kc", ctrl),
                ("alpn_kc_rewired", ctrl),
                ("kc_mbon_shuffle_weights", ctrl),
                ("kc_mbon_rewired", ctrl),
                ("holdout25", ctrl),
            ],
            epochs: None,
            n_train: None,
            n_val: None,
            seeds: &[0, 1, 2],
        },
        Suite {
            name: "digits",
            description: "two clean symbolic digits (100 patterns) under main and control conditions",
            items: vec![
                ("plastic", "digits"),
                ("frozen", "digits"),
                ("shuffled_labels", "digits"),
                ("local_rule", "digits"),
                ("linear_kc", "digits"),
                ("kc_mbon_shuffle_weights", "digits"),
                ("kc_mbon_rewired", "digits"),
                ("holdout25", "digits"),
            ],
            epochs: None,
            n_train: None,
            n_val: None,
            seeds: &[0, 1, 2],
        },
        Suite {
            name: "long",
            description: "extended-effort check for the hard tasks (200 epochs, lr 3e-3)",
            items: vec![("long200", "parity5,parity8,random_table8,listops1")],
            epochs: None,
            n_train: None,
            n_val: None,
            seeds: &[0, 1, 2],
        },
        Suite {
            name: "interface",
            description: "interface findings: single-rail code, KC-subset lesion",
            items: vec![
                ("single_rail", "copy_b0,and2,or2,xor2,xnor2,parity3,parity4,parity5,parity8,majority5,formula,mux2to1,random_table4,random_table8,decode3,add2x2,add3x3_mod8,greater3,equal3"),
                ("kc_subset1000", "xor2,parity3,parity5,add3x3_mod8"),
            ],
            epochs: None,
            n_train: None,
            n_val: None,
            seeds: &[0],
        },
    ]
}

/// One unit of work.
#[derive(Clone)]
pub struct Job {
    pub suite: String,
    pub condition: Condition,
    pub task: Task,
    pub seed: u64,
}

/// Global size/effort overrides for a run.
#[derive(Clone, Debug, Default)]
pub struct Overrides {
    pub epochs: Option<usize>,
    pub lr: Option<f32>,
    pub n_train: Option<usize>,
    pub n_val: Option<usize>,
    pub sigma: Option<f32>,
    pub rail_seed: Option<u64>,
    pub batch_size: Option<usize>,
}

pub fn data_config(job: &Job, ov: &Overrides) -> DataConfig {
    let d = DataConfig::default();
    DataConfig {
        patterns: job.task.patterns,
        code: job.condition.code,
        rail_seed: ov.rail_seed,
        sigma: ov.sigma.unwrap_or(d.sigma),
        n_train: ov.n_train.unwrap_or(d.n_train),
        n_val: ov.n_val.unwrap_or(d.n_val),
        holdout: job.condition.holdout,
        alpn_kc: job.condition.alpn_kc,
        kc_response: job.condition.kc_response,
        kc_subset: job.condition.kc_subset,
        seed: job.seed,
    }
}

fn data_key(c: &DataConfig) -> String {
    serde_json::to_string(c).unwrap()
}

fn label_name<T: Serialize>(v: &T) -> String {
    serde_json::to_value(v).unwrap().as_str().unwrap_or("?").to_string()
}

/// Run jobs, reusing each frozen dataset across all tasks/conditions that share it.
pub fn run_jobs(
    conn: &Connectome,
    mut jobs: Vec<Job>,
    ov: &Overrides,
    verbose: bool,
    mut sink: impl FnMut(RunRecord),
) -> Result<()> {
    jobs.sort_by_cached_key(|j| data_key(&data_config(j, ov)));
    let mut cached: Option<(String, Dataset)> = None;
    let total = jobs.len();
    for (n, job) in jobs.into_iter().enumerate() {
        let dc = data_config(&job, ov);
        let key = data_key(&dc);
        if cached.as_ref().map(|c| &c.0) != Some(&key) {
            let t0 = Instant::now();
            drop(cached.take()); // free memory before building the next dataset
            let ds = Dataset::build(conn, &dc);
            if verbose {
                eprintln!(
                    "[data] seed {} {:?} {:?} alpn_kc={:?} kc={:?} holdout={} -> {} train / {} val samples, KC active {:.4}, rails {:?} ({:.1}s)",
                    dc.seed,
                    dc.patterns,
                    dc.code,
                    dc.alpn_kc,
                    dc.kc_response,
                    dc.holdout,
                    ds.train_kc.n_rows(),
                    ds.val_kc.n_rows(),
                    ds.train_kc.active_fraction(),
                    ds.rails.load,
                    t0.elapsed().as_secs_f64()
                );
            }
            cached = Some((key, ds));
        }
        let ds = &cached.as_ref().unwrap().1;
        let rec = run_one(conn, ds, &job, ov)?;
        if verbose {
            eprintln!(
                "[{}/{}] {}/{}/{} s{}: pre {:.4} -> best {:.4} (ep {}) final {:.4} train {:.4} ({:.1}s)",
                n + 1,
                total,
                rec.suite,
                rec.condition,
                rec.task,
                rec.seed,
                rec.pre_val_acc,
                rec.best_val_acc,
                rec.best_epoch,
                rec.final_val_acc,
                rec.final_train_acc.unwrap_or(f64::NAN),
                rec.secs
            );
        }
        sink(rec);
    }
    Ok(())
}

pub fn kc_mbon_projection(conn: &Connectome, wiring: KcMbonWiring) -> flywire::Projection {
    match wiring {
        KcMbonWiring::Real => conn.kc_to_mbon.clone(),
        KcMbonWiring::ShuffleWeights => flywire::shuffle_weights_within_targets(&conn.kc_to_mbon, KC_MBON_CONTROL_SEED),
        KcMbonWiring::Rewired => flywire::rewire_targets(&conn.kc_to_mbon, KC_MBON_CONTROL_SEED),
    }
}

pub fn run_one(conn: &Connectome, ds: &Dataset, job: &Job, ov: &Overrides) -> Result<RunRecord> {
    let t0 = Instant::now();
    let c = &job.condition;
    let w0 = KcMbonWeights::from_projection(&kc_mbon_projection(conn, c.kc_mbon));
    let (ytr, yva) = ds.labels(job.task.name);
    let d = TrainConfig::default();
    let cfg = TrainConfig {
        epochs: ov.epochs.or(c.epochs).unwrap_or(d.epochs),
        lr: ov.lr.or(c.lr).unwrap_or(d.lr),
        batch_size: ov.batch_size.unwrap_or(d.batch_size),
        seed: job.seed,
        readout_seed: 20_270_000 + job.seed,
        rule: c.rule,
        shuffle_labels: c.shuffle_labels,
        frozen: c.frozen,
        ..d
    };
    let out = train::train(
        &w0,
        &ds.train_kc,
        &ytr,
        &ds.val_kc,
        &yva,
        job.task.n_classes,
        &cfg,
        |_| {},
    );
    let mut counts = vec![0usize; job.task.n_classes];
    yva.iter().for_each(|&y| counts[y as usize] += 1);
    let dc = &ds.config;
    Ok(RunRecord {
        schema: SCHEMA,
        implementation: "rust",
        version: env!("CARGO_PKG_VERSION"),
        run_id: format!("{}/{}/{}/s{}", job.suite, c.name, job.task.name, job.seed),
        suite: job.suite.clone(),
        condition: c.name.clone(),
        task: job.task.name.to_string(),
        legacy_task: job.task.legacy.to_string(),
        n_classes: job.task.n_classes,
        seed: job.seed,
        interface: "symbolic_glomerular_8bit",
        code: label_name(&dc.code),
        patterns: label_name(&dc.patterns),
        rail_order: dc
            .rail_seed
            .map(|s| format!("chacha8_seed{s}"))
            .unwrap_or_else(|| "declared_seed11".into()),
        sigma: dc.sigma,
        alpn_kc: label_name(&dc.alpn_kc),
        kc_response: label_name(&dc.kc_response),
        kc_subset: dc.kc_subset,
        kc_mbon: label_name(&c.kc_mbon),
        holdout: dc.holdout,
        rule: label_name(&cfg.rule),
        labels: if cfg.shuffle_labels {
            "shuffled".into()
        } else {
            "true".into()
        },
        frozen: cfg.frozen,
        epochs: cfg.epochs,
        lr: cfg.lr,
        weight_decay: cfg.weight_decay,
        batch_size: cfg.batch_size,
        readout_seed: cfg.readout_seed,
        n_train: ds.train_kc.n_rows(),
        n_val: ds.val_kc.n_rows(),
        n_train_patterns: ds.n_train_patterns,
        n_val_patterns: ds.n_val_patterns,
        kc_active_frac: ds.train_kc.active_fraction(),
        majority_baseline: *counts.iter().max().unwrap() as f64 / yva.len() as f64,
        n_trainable_edges: out.n_trainable_edges,
        n_silent_mbon_init: out.n_silent_mbon_init,
        calib_kappa: out.calib_kappa,
        pre_val_acc: out.pre_val_acc,
        best_val_acc: out.best_val_acc,
        best_epoch: out.best_epoch,
        final_val_acc: out.final_val_acc,
        final_train_acc: out.final_train_acc,
        delta_fro_rel: out.delta_fro_rel,
        frac_zero_after: out.frac_zero_after,
        secs: (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        epoch_trace: out.epoch_trace,
        step_trace: out.step_trace,
    })
}

/// Expand (condition, task-spec) items into jobs for the given seeds.
pub fn expand(suite: &str, items: &[(String, String)], seeds: &[u64]) -> Result<Vec<Job>> {
    let mut jobs = Vec::new();
    for &seed in seeds {
        for (cname, tspec) in items {
            let cond = Condition::preset(cname)?;
            for task in tasks::parse_list(tspec)? {
                jobs.push(Job {
                    suite: suite.to_string(),
                    condition: cond.clone(),
                    task,
                    seed,
                });
            }
        }
    }
    Ok(jobs)
}
