//! Run records (one JSON object per trained task x condition x seed) and summary tables.

use serde::Serialize;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use crate::train::{EpochRecord, StepRecord};

#[derive(Clone, Debug, Serialize)]
pub struct RunRecord {
    pub schema: &'static str,
    pub implementation: &'static str,
    pub version: &'static str,
    pub run_id: String,
    pub suite: String,
    pub condition: String,
    pub task: String,
    pub legacy_task: String,
    pub n_classes: usize,
    pub seed: u64,
    // declared interface / circuit
    pub interface: &'static str,
    pub code: String,
    pub patterns: String,
    pub rail_order: String,
    pub sigma: f32,
    pub alpn_kc: String,
    pub kc_response: String,
    pub kc_subset: Option<usize>,
    pub kc_mbon: String,
    pub holdout: f64,
    // plasticity
    pub rule: String,
    pub labels: String,
    pub frozen: bool,
    pub epochs: usize,
    pub lr: f32,
    pub weight_decay: f32,
    pub batch_size: usize,
    pub readout_seed: u64,
    // data
    pub n_train: usize,
    pub n_val: usize,
    pub n_train_patterns: usize,
    pub n_val_patterns: usize,
    pub kc_active_frac: f64,
    pub majority_baseline: f64,
    // outcome
    pub n_trainable_edges: usize,
    pub n_silent_mbon_init: usize,
    pub calib_kappa: f64,
    pub pre_val_acc: f64,
    pub best_val_acc: f64,
    pub best_epoch: i64,
    pub final_val_acc: f64,
    pub final_train_acc: Option<f64>,
    pub delta_fro_rel: f64,
    pub frac_zero_after: f64,
    pub secs: f64,
    pub epoch_trace: Vec<EpochRecord>,
    pub step_trace: Vec<StepRecord>,
}

pub const SCHEMA: &str = "teaching-fruitfly/run/v1";

pub fn append_jsonl(path: &Path, rec: &RunRecord) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{}", serde_json::to_string(rec).expect("serialisable record"))
}

/// Mean and sample standard deviation (0 for a single value).
pub fn mean_sd(x: &[f64]) -> (f64, f64) {
    let n = x.len() as f64;
    let m = x.iter().sum::<f64>() / n;
    let sd = if x.len() > 1 {
        (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
    } else {
        0.0
    };
    (m, sd)
}

/// Aggregate records by (condition, task) into a CSV table (accuracies in %).
pub fn write_summary_csv(path: &Path, recs: &[RunRecord]) -> std::io::Result<String> {
    let mut groups: BTreeMap<(String, String), Vec<&RunRecord>> = BTreeMap::new();
    for r in recs {
        groups.entry((r.condition.clone(), r.task.clone())).or_default().push(r);
    }
    let mut out = String::from(
        "condition,task,n_classes,n_seeds,seeds,majority_pct,pre_pct,best_mean_pct,best_sd_pct,final_mean_pct,final_sd_pct,final_train_mean_pct,epochs,rule,n_train,n_val\n",
    );
    for ((cond, task), rs) in &groups {
        let best: Vec<f64> = rs.iter().map(|r| 100.0 * r.best_val_acc).collect();
        let fin: Vec<f64> = rs.iter().map(|r| 100.0 * r.final_val_acc).collect();
        let pre: Vec<f64> = rs.iter().map(|r| 100.0 * r.pre_val_acc).collect();
        let tra: Vec<f64> = rs.iter().filter_map(|r| r.final_train_acc.map(|a| 100.0 * a)).collect();
        let seeds: Vec<String> = rs.iter().map(|r| r.seed.to_string()).collect();
        let (bm, bs) = mean_sd(&best);
        let (fm, fs) = mean_sd(&fin);
        let tm = if tra.is_empty() { f64::NAN } else { mean_sd(&tra).0 };
        let r0 = rs[0];
        out.push_str(&format!(
            "{cond},{task},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{},{}\n",
            r0.n_classes,
            rs.len(),
            seeds.join(" "),
            100.0 * r0.majority_baseline,
            mean_sd(&pre).0,
            bm,
            bs,
            fm,
            fs,
            tm,
            r0.epochs,
            r0.rule,
            r0.n_train,
            r0.n_val
        ));
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, &out)?;
    Ok(out)
}
