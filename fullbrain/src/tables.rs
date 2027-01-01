//! Markdown tables from Phase-2 run JSON files (`ffb tables`).

use anyhow::{Context, Result};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::Path;

fn load_runs(dir: &Path) -> Result<BTreeMap<String, Value>> {
    let mut out = BTreeMap::new();
    for e in std::fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let p = e?.path();
        if p.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&p)?)?;
        if v.get("final_eval").is_some() {
            out.insert(v["name"].as_str().unwrap_or_default().to_string(), v);
        }
    }
    Ok(out)
}

fn accs(v: &Value) -> Option<Vec<f64>> {
    v.as_array()
        .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect())
}

fn row(label: &str, params: &str, a: &[f64]) -> String {
    let mean = a.iter().sum::<f64>() / a.len() as f64;
    let cells: Vec<String> = a.iter().map(|x| format!("{:.1}", 100.0 * x)).collect();
    format!("| {label} | {params} | {} | {:.1} |\n", cells.join(" | "), 100.0 * mean)
}

/// Arm label for a run name.
fn label(name: &str, v: &Value) -> String {
    let arm = v["args"]["arm"].as_str().unwrap_or("");
    let init = v["args"]["init"].as_str().unwrap_or("");
    if arm == "bptt" {
        let base = match init {
            "randmag" => "P1 BPTT, randomised magnitudes",
            "rewire" => "P1 BPTT, KC→MBON rewired",
            _ => "P1 BPTT, counts init",
        };
        if name.contains("resume") {
            format!("{base} (+5 epochs resume)")
        } else {
            base.to_string()
        }
    } else if arm == "rule" {
        if name.ends_with("_hw_s0") || name.contains("rule_hw") {
            "P1 local rule: hand-written pre·da".into()
        } else if name.contains("rule_hl") {
            "P1 local rule: HL-selected".into()
        } else if name.contains("rule_cma") {
            "P1 local rule: CMA-ES-selected".into()
        } else {
            format!("P1 local rule: {name}")
        }
    } else {
        "frozen brain, fixed decoder (floor)".into()
    }
}

const ORDER: [&str; 8] = [
    "floor",
    "counts init",
    "randomised",
    "rewired",
    "resume",
    "hand-written",
    "HL-selected",
    "CMA-ES",
];

fn rank(l: &str) -> usize {
    ORDER.iter().position(|k| l.contains(k)).unwrap_or(99)
}

/// Accuracy tables per task and split, frozen-readout controls and health statistics.
pub fn tables(dir: &Path) -> Result<String> {
    let runs = load_runs(dir)?;
    let mut s = String::new();
    for task in ["symbolic", "calculus"] {
        let trs: Vec<(&String, &Value)> = runs.iter().filter(|(_, v)| v["args"]["task"] == task).collect();
        if trs.is_empty() {
            continue;
        }
        let heads: Vec<String> = trs[0].1["tasks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect();
        let splits: Vec<String> = trs[0].1["final_eval"].as_object().unwrap().keys().cloned().collect();
        let mut order: Vec<String> = vec!["val".into()];
        order.extend(splits.iter().filter(|x| *x != "val").cloned());
        for sp in &order {
            writeln!(s, "#### {task} — split `{sp}` (accuracy %, final weights)\n")?;
            writeln!(s, "| arm | trainable params | {} | mean |", heads.join(" | "))?;
            writeln!(s, "|---|---:|{}---:|", "---:|".repeat(heads.len()))?;
            let mut lines: Vec<(usize, String)> = vec![];
            let mut floor_done = false;
            for (name, v) in &trs {
                let l = label(name, v);
                if !floor_done && v["args"]["arm"] == "frozen" {
                    if let Some(a) = accs(&v["init_eval"][sp.as_str()]["acc"]) {
                        lines.push((0, row("frozen brain, fixed decoder (floor)", "0", &a)));
                        floor_done = true;
                    }
                    continue;
                }
                if v["args"]["arm"] == "frozen" {
                    continue;
                }
                if let Some(a) = accs(&v["final_eval"][sp.as_str()]["acc"]) {
                    let p = v["Ep_trainable"].to_string();
                    lines.push((rank(&l), row(&l, &p, &a)));
                }
            }
            for (name, v) in &trs {
                if v["args"]["arm"] != "frozen" {
                    continue;
                }
                let fr = &v["frozen_readouts"];
                for ro in [
                    "KC",
                    "MBON",
                    "param_matched_KC",
                    "param_matched_active",
                    "param_matched_rand",
                    "DN",
                    "input",
                ] {
                    if let Some(a) = accs(&fr[ro][sp.as_str()]) {
                        let p = fr["param_counts"][ro].to_string();
                        lines.push((
                            100,
                            row(&format!("frozen brain + TRAINED linear readout: {ro}"), &p, &a),
                        ));
                    }
                }
                let _ = name;
            }
            lines.sort_by_key(|x| x.0);
            for (_, l) in lines {
                s.push_str(&l);
            }
            s.push('\n');
        }
    }
    writeln!(s, "#### Weight / health statistics of trained arms\n")?;
    writeln!(s, "| run | drift ‖w−w0‖/‖w0‖ | Spearman(w,w0) | min w | max w | frac w≈0 | sign violations | NaN | frac_active (val) | active_KC | active_MBON | wall s |")?;
    writeln!(s, "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")?;
    for (name, v) in &runs {
        if v["args"]["arm"] == "frozen" {
            continue;
        }
        let w = &v["weights"];
        let h = &v["final_eval"]["val"]["health"];
        let f = |x: &Value, d: usize| x.as_f64().map(|y| format!("{y:.d$}")).unwrap_or_else(|| "—".into());
        writeln!(
            s,
            "| {name} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            f(&w["drift_rel_l2"], 3),
            f(&w["spearman_w_vs_w0"], 3),
            f(&w["min_w"], 2),
            f(&w["max_w"], 1),
            f(&w["frac_zero(<1e-3)"], 3),
            w["sign_violations"],
            w["nan"],
            f(&h["frac_active"], 4),
            f(&h["active_KC"], 3),
            f(&h["active_MBON"], 3),
            f(&v["wall_s"], 1)
        )?;
    }
    // learning curves
    writeln!(s, "\n#### Learning curves (val mean over heads, %)\n")?;
    for (name, v) in &runs {
        if let Some(h) = v["history"].as_array() {
            if h.is_empty() {
                continue;
            }
            let c: Vec<String> = h
                .iter()
                .filter_map(|e| accs(&e["val_acc"]))
                .filter(|a| !a.is_empty())
                .map(|a| format!("{:.1}", 100.0 * a.iter().sum::<f64>() / a.len() as f64))
                .collect();
            writeln!(s, "- {name}: {}", c.join(", "))?;
        }
    }
    Ok(s)
}
