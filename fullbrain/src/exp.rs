//! Phase-2 experiment runner: frozen floor + reservoir controls, BPTT and local-rule arms, and
//! evaluation of saved checkpoints. Writes one JSON per run (+ an `.npz` checkpoint).

use crate::connectome::Connectome;
use crate::nprng::NpRng;
use crate::npy::{read_npz, write_npz, Array};
use crate::p1::*;
use crate::rate::{Init, P1Brain, Sets};
use crate::readout::{train_readout, ReadoutCfg};
use crate::rules;
use crate::tasks::{self, OldMbSets, TaskData};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Debug, serde::Serialize)]
pub struct P1Args {
    pub arm: String,
    pub task: String,
    pub init: String,
    pub seed: u64,
    pub epochs: usize,
    pub bs: usize,
    pub lr: f32,
    pub l2log: f32,
    pub sur: f32,
    pub expr: String,
    pub eta: f32,
    pub decay: f32,
    pub sched: String,
    pub resume: Option<PathBuf>,
    pub ro_epochs: usize,
    pub name: Option<String>,
    pub no_test: bool,
    pub n_train: Option<usize>,
    pub backend: String,
}

pub struct World {
    pub con: Connectome,
    pub mb: OldMbSets,
    pub sets: Sets,
}

impl World {
    pub fn load(data: &Path, mb_dir: &Path) -> Result<Self> {
        let con = Connectome::load(data)?;
        let mb = tasks::old_mb_sets(&data.join("neurons.tsv"), mb_dir)?;
        let by_class = |c: &str| -> Vec<usize> {
            con.neurons
                .iter()
                .enumerate()
                .filter(|(_, n)| n.super_class == c)
                .map(|(i, _)| i)
                .collect()
        };
        let sets = Sets {
            alpn: mb.alpn.clone(),
            kc: mb.kc.clone(),
            mbon: mb.mbon.clone(),
            dn: by_class("descending"),
            central: by_class("central"),
        };
        Ok(Self { con, mb, sets })
    }

    pub fn brain(&self, init: Init, seed: u64) -> Result<P1Brain> {
        let ep = P1Brain::new(&self.con, self.sets.clone(), Init::Counts, 1.0, None)?.n_plastic();
        let perm = match init {
            Init::Counts => None,
            _ => Some(NpRng::new(seed).permutation(ep)),
        };
        P1Brain::new(&self.con, self.sets.clone(), init, 1.0, perm.as_deref())
    }

    pub fn data(&self, task: &str) -> Result<TaskData> {
        match task {
            "symbolic" => tasks::symbolic_data(&self.mb, &tasks::SymbolicConfig::default()),
            "calculus" => tasks::calculus_data(&self.mb),
            _ => bail!("unknown task {task}"),
        }
    }
}

pub fn eval_sets(task: &str) -> Vec<&'static str> {
    if task == "symbolic" {
        vec!["val", "test"]
    } else {
        vec!["val", "iid", "family", "parameter", "composition"]
    }
}

fn pct(v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| (x * 1000.0).round() / 10.0).collect()
}

pub fn save_ckpt(path: &Path, eng_brain: &P1Brain, w: &[f32], w0: &[f32], dec: &FixedDecoder) -> Result<()> {
    let mut m = BTreeMap::new();
    let n = w.len();
    m.insert("w".into(), Array::F32(w.to_vec(), vec![n]));
    m.insert("w0".into(), Array::F32(w0.to_vec(), vec![n]));
    m.insert(
        "ek".into(),
        Array::I64(eng_brain.ek.iter().map(|&v| v as i64).collect(), vec![n]),
    );
    m.insert(
        "em".into(),
        Array::I64(eng_brain.em.iter().map(|&v| v as i64).collect(), vec![n]),
    );
    let kc = &eng_brain.sets.kc;
    let mbon = &eng_brain.sets.mbon;
    m.insert(
        "kc".into(),
        Array::I64(kc.iter().map(|&v| v as i64).collect(), vec![kc.len()]),
    );
    m.insert(
        "mbon".into(),
        Array::I64(mbon.iter().map(|&v| v as i64).collect(), vec![mbon.len()]),
    );
    m.insert("dec_mu".into(), Array::F32(dec.mu.clone(), vec![1, dec.m]));
    m.insert("dec_sd".into(), Array::F32(dec.sd.clone(), vec![1, dec.m]));
    for (h, d) in dec.d.iter().enumerate() {
        m.insert(
            format!("dec_D{h}"),
            Array::F32(d.clone(), vec![dec.n_classes[h], dec.m]),
        );
    }
    write_npz(path, &m)
}

/// Load `(w, w0, decoder)` from a checkpoint and check its edge order against the brain.
pub fn load_ckpt(path: &Path, brain: &P1Brain, n_classes: &[usize]) -> Result<(Vec<f32>, Vec<f32>, FixedDecoder)> {
    let z = read_npz(path)?;
    let get = |k: &str| z.get(k).with_context(|| format!("{k} missing in {}", path.display()));
    let ek = get("ek")?.to_i64();
    let em = get("em")?.to_i64();
    ensure!(ek.len() == brain.ek.len(), "plastic edge count differs");
    ensure!(
        ek.iter().zip(&brain.ek).all(|(a, &b)| *a == b as i64)
            && em.iter().zip(&brain.em).all(|(a, &b)| *a == b as i64),
        "plastic edge order differs from this brain"
    );
    let m = brain.sets.mbon.len();
    let d = (0..n_classes.len())
        .map(|h| get(&format!("dec_D{h}")).map(|a| a.to_f32()))
        .collect::<Result<Vec<_>>>()?;
    let dec = FixedDecoder {
        mu: get("dec_mu")?.to_f32(),
        sd: get("dec_sd")?.to_f32(),
        d,
        n_classes: n_classes.to_vec(),
        m,
    };
    Ok((get("w")?.to_f32(), get("w0")?.to_f32(), dec))
}

fn calibrate<E: Engine>(eng: &mut E, w0: &[f32], d: &TaskData, seed: u64) -> Result<FixedDecoder> {
    eng.set_plastic(w0)?;
    let (a, _) = split(d, "train");
    let idx: Vec<usize> = (a..a + 1024).collect();
    let f = features(eng, d, &idx, &[], false, false)?;
    Ok(FixedDecoder::calibrate(
        &f.mbon,
        eng.brain().sets.mbon.len(),
        &d.n_classes,
        seed,
    ))
}

fn eval_json(e: &BTreeMap<String, SplitEval>) -> Value {
    serde_json::to_value(e).unwrap()
}

/// Run one Phase-2 arm. Returns the result JSON (also written to `out/<name>.json`).
pub fn run_p1<E: Engine>(eng: &mut E, d: &TaskData, args: &P1Args, out: &Path) -> Result<Value> {
    let t0 = Instant::now();
    let init: Init = args.init.parse()?;
    let name = args
        .name
        .clone()
        .unwrap_or_else(|| format!("{}_{}_full_{}_s{}", args.task, args.arm, args.init, args.seed));
    std::fs::create_dir_all(out.join("logs"))?;
    std::fs::create_dir_all(out.join("ckpt"))?;
    let mut logf = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out.join("logs").join(format!("{name}.log")))?;
    let mut log = |v: Value| {
        let s = v.to_string();
        println!("{s}");
        let _ = writeln!(logf, "{s}");
    };
    let w0 = eng.brain().w0.clone();
    let dec = calibrate(eng, &w0, d, args.seed)?;
    let mut sets = eval_sets(&args.task);
    if args.no_test {
        sets = vec!["val"];
    }
    let br = eng.brain();
    let mut res = json!({
        "name": name, "args": args, "engine": "rust", "backend": args.backend,
        "Ep_trainable": if args.arm == "frozen" { 0 } else { br.n_plastic() },
        "E_frozen": br.e_frozen, "tasks": d.tasks, "n_classes": d.n_classes,
        "decoder": "fixed Gaussian 96->C per head, frozen MBON z-score",
        "splits": d.splits.iter().map(|(k, a, b)| (k.clone(), json!([a, b]))).collect::<serde_json::Map<_, _>>(),
        "init": format!("{init:?}"),
    });
    let ie = evaluate(eng, &w0, &dec, d, &sets)?;
    log(json!({"init_eval": ie.iter().map(|(k, v)| (k.clone(), json!(v.acc))).collect::<serde_json::Map<_,_>>()}));
    res["init_eval"] = eval_json(&ie);
    let (tr0, tr1) = split(d, "train");
    let y_train = d.y.clone();
    let (w, hist) = match args.arm.as_str() {
        "frozen" => {
            res["frozen_readouts"] = frozen_controls(eng, d, args)?;
            (w0.clone(), vec![])
        }
        "bptt" => {
            let w_init = match &args.resume {
                Some(p) => {
                    let (w, w0c, _) = load_ckpt(p, eng.brain(), &d.n_classes)?;
                    ensure!(w0c.iter().zip(&w0).all(|(a, b)| (a - b).abs() < 1e-4));
                    w
                }
                None => w0.clone(),
            };
            let n = tr1 - tr0;
            let mut rng = NpRng::new(args.seed);
            let perms: Vec<Vec<usize>> = (0..args.epochs).map(|_| rng.permutation(n)).collect();
            let cfg = BpttCfg {
                epochs: args.epochs,
                bs: args.bs,
                lr: args.lr,
                l2log: args.l2log,
                sur: args.sur,
            };
            let mut lg = |e: &EpochLog| log(serde_json::to_value(e).unwrap());
            train_bptt(eng, d, &y_train, &dec, &w0, &w_init, &cfg, &perms, &mut lg)?
        }
        "rule" => {
            let rule = rules::compile_rule(&args.expr).map_err(|e| anyhow::anyhow!("{e}"))?;
            let n = args.n_train.unwrap_or(tr1 - tr0);
            let mut rng = NpRng::new(args.seed);
            let perms: Vec<Vec<usize>> = (0..args.epochs).map(|_| rng.permutation(n)).collect();
            let cfg = RuleCfg {
                epochs: args.epochs,
                bs: args.bs,
                eta: args.eta,
                decay: args.decay,
                cos: args.sched == "cos",
                n_train: args.n_train,
            };
            let f =
                move |w: &[f32], w0: &[f32], pre: &[f32], post: &[f32], da: &[f32], us: &[f32], b: usize, ep: usize| {
                    rules::apply_rule(&rule, w, w0, pre, post, da, us, b, ep)
                };
            let mut lg = |e: &EpochLog| log(serde_json::to_value(e).unwrap());
            train_rule(eng, d, &y_train, &dec, &w0, &f, &cfg, &perms, true, &mut lg)?
        }
        a => bail!("unknown arm {a}"),
    };
    res["history"] = serde_json::to_value(&hist)?;
    let fe = evaluate(eng, &w, &dec, d, &sets)?;
    res["final_eval"] = eval_json(&fe);
    let ws = weight_stats(&w, &w0, &eng.brain().counts_orig);
    res["weights"] = serde_json::to_value(&ws)?;
    res["wall_s"] = json!((t0.elapsed().as_secs_f64() * 10.0).round() / 10.0);
    log(
        json!({"final_eval": fe.iter().map(|(k, v)| (k.clone(), json!(pct(&v.acc)))).collect::<serde_json::Map<_,_>>(), "weights": res["weights"]}),
    );
    if args.arm != "frozen" {
        save_ckpt(
            &out.join("ckpt").join(format!("{name}.npz")),
            eng.brain(),
            &w,
            &w0,
            &dec,
        )?;
    }
    std::fs::write(out.join(format!("{name}.json")), serde_json::to_string_pretty(&res)?)?;
    Ok(res)
}

/// Round to IEEE binary16 and back.
fn to_f16(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}

/// Frozen brain: trained linear readouts (reservoir controls), incl. parameter-matched ones.
fn frozen_controls<E: Engine>(eng: &mut E, d: &TaskData, args: &P1Args) -> Result<Value> {
    let w0 = eng.brain().w0.clone();
    eng.set_plastic(&w0)?;
    let br = eng.brain();
    let n = br.n;
    let mut rng = NpRng::new(1000 + args.seed);
    let mut isin = vec![false; n];
    for &i in &br.sets.alpn {
        isin[i] = true;
    }
    let non_in: Vec<usize> = (0..n).filter(|&i| !isin[i]).collect();
    let c: usize = d.n_classes.iter().sum();
    let n_match = br.n_plastic().div_ceil(c);
    let mut pm_rand = rng.choice_without_replacement(&non_in, n_match);
    pm_rand.sort();
    let kc = br.sets.kc.clone();
    let mut pm_kc = rng.choice_without_replacement(&kc, n_match.min(kc.len()));
    pm_kc.sort();
    let dn = br.sets.dn.clone();
    // active neurons: train SD over 512 samples > 1e-3 (unbiased SD)
    let (tr0, _) = split(d, "train");
    let idx512: Vec<usize> = (tr0..tr0 + 512).collect();
    let fp = features(eng, d, &idx512, &[&non_in], false, false)?;
    let nn = non_in.len();
    // extra readouts are stored at half precision, as in the reference controls
    let all: Vec<f32> = fp.extra[0].iter().map(|&v| to_f16(v)).collect();
    let active: Vec<usize> = (0..nn)
        .filter(|&j| {
            let mean = (0..512).map(|s| all[s * nn + j] as f64).sum::<f64>() / 512.0;
            let var = (0..512).map(|s| (all[s * nn + j] as f64 - mean).powi(2)).sum::<f64>() / 511.0;
            var.sqrt() > 1e-3
        })
        .map(|j| non_in[j])
        .collect();
    let mut pm_active = rng.choice_without_replacement(&active, n_match.min(active.len()));
    pm_active.sort();
    drop(fp);
    let extra_sets: Vec<(&str, Vec<usize>)> = vec![
        ("param_matched_rand", pm_rand),
        ("DN", dn),
        ("param_matched_KC", pm_kc),
        ("param_matched_active", pm_active),
    ];
    let extra_refs: Vec<&[usize]> = extra_sets.iter().map(|(_, v)| v.as_slice()).collect();
    let split_names: Vec<String> = d.splits.iter().map(|s| s.0.clone()).collect();
    let mut feats: BTreeMap<String, BTreeMap<String, (Vec<f32>, usize)>> = BTreeMap::new();
    let mut ys: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    for s in &split_names {
        let (a, b) = split(d, s);
        let idx: Vec<usize> = (a..b).collect();
        let f = features(eng, d, &idx, &extra_refs, true, false)?;
        let (x, y) = rows(d, &idx);
        let mut m = BTreeMap::new();
        m.insert("KC".to_string(), (f.kc, br.sets.kc.len()));
        m.insert("MBON".to_string(), (f.mbon, br.sets.mbon.len()));
        for ((nm, set), v) in extra_sets.iter().zip(f.extra) {
            let v: Vec<f32> = v.into_iter().map(to_f16).collect();
            m.insert(nm.to_string(), (v, set.len()));
        }
        m.insert("input".to_string(), (x.iter().map(|v| v / 150.0).collect(), d.n_in));
        feats.insert(s.clone(), m);
        ys.insert(s.clone(), y);
    }
    let mut res = json!({"param_matched_n": n_match, "param_counts": {}, "readout_epochs": args.ro_epochs,
                         "n_active_non_input": active.len()});
    let es = eval_sets(&args.task);
    for name in [
        "KC",
        "MBON",
        "param_matched_rand",
        "param_matched_KC",
        "param_matched_active",
        "DN",
        "input",
    ] {
        let (ftr, f) = &feats["train"][name];
        res["param_counts"][name] = json!(f * c + c);
        let evals: Vec<(&[f32], &[i64])> = es
            .iter()
            .map(|s| (feats[*s][name].0.as_slice(), ys[*s].as_slice()))
            .collect();
        let r = train_readout(
            ftr,
            &ys["train"],
            *f,
            &evals,
            &d.n_classes,
            &ReadoutCfg {
                epochs: args.ro_epochs,
                seed: args.seed,
                ..Default::default()
            },
        );
        let mut m = serde_json::Map::new();
        for (s, a) in es.iter().zip(&r.final_acc) {
            m.insert(s.to_string(), json!(a));
        }
        println!(
            "{name} {}",
            es.iter()
                .zip(&r.final_acc)
                .map(|(s, a)| format!("{s}={:?}", pct(a)))
                .collect::<Vec<_>>()
                .join(" ")
        );
        res[name] = Value::Object(m);
    }
    Ok(res)
}

/// Evaluate a saved checkpoint (its weights and its stored decoder) on all evaluation splits,
/// for the initial weights `w0` and the learned weights `w`.
pub fn eval_ckpt<E: Engine>(eng: &mut E, d: &TaskData, task: &str, ckpt: &Path) -> Result<Value> {
    let (w, w0, dec) = load_ckpt(ckpt, eng.brain(), &d.n_classes)?;
    let sets = eval_sets(task);
    // decoder calibration check: recompute the MBON mean over the same 1024 calibration samples
    let fresh = calibrate(eng, &w0, d, 0)?;
    let mu_err = fresh
        .mu
        .iter()
        .zip(&dec.mu)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let sd_err = fresh
        .sd
        .iter()
        .zip(&dec.sd)
        .map(|(a, b)| (a - b).abs() / b)
        .fold(0f32, f32::max);
    let ie = evaluate(eng, &w0, &dec, d, &sets)?;
    let fe = evaluate(eng, &w, &dec, d, &sets)?;
    Ok(json!({"ckpt": ckpt.file_name().unwrap().to_string_lossy(),
              "calib_mbon_mean_max_abs_err_hz": mu_err, "calib_mbon_sd_max_rel_err": sd_err,
              "init_eval": eval_json(&ie), "final_eval": eval_json(&fe)}))
}

/// Equal-budget rule search (HL proposer, CMA-ES or random) where every candidate is one
/// full-brain learning run (2,048 training stimuli x 2 epochs, batch 128) scored on the
/// validation split only.
#[allow(clippy::too_many_arguments)]
pub fn run_search<E: Engine>(
    eng: &mut E,
    d: &TaskData,
    mode: &str,
    budget: usize,
    seed: u64,
    proposer_cmd: Option<&str>,
    tag: &str,
    out: &Path,
) -> Result<Value> {
    use crate::hl;
    let w0 = eng.brain().w0.clone();
    let dec = calibrate(eng, &w0, d, seed)?;
    let n_train = 2048;
    let epochs = 2;
    let counts_orig = eng.brain().counts_orig.clone();
    let eval = |spec: &hl::RuleSpec| -> Result<hl::EvalResult> {
        let rule = rules::compile_rule(&spec.expr).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut rng = NpRng::new(seed);
        let perms: Vec<Vec<usize>> = (0..epochs).map(|_| rng.permutation(n_train)).collect();
        let cfg = RuleCfg {
            epochs,
            bs: 128,
            eta: spec.eta as f32,
            decay: spec.decay as f32,
            cos: spec.sched == "cos",
            n_train: Some(n_train),
        };
        let f = |w: &[f32], w0: &[f32], pre: &[f32], post: &[f32], da: &[f32], us: &[f32], b: usize, ep: usize| {
            rules::apply_rule(&rule, w, w0, pre, post, da, us, b, ep)
        };
        let t0 = Instant::now();
        let (w, _) = train_rule(eng, d, &d.y, &dec, &w0, &f, &cfg, &perms, false, &mut |_| {})?;
        let va = evaluate(eng, &w, &dec, d, &["val"])?.remove("val").unwrap();
        let health = serde_json::to_value(va.health.as_ref().unwrap())?
            .as_object()
            .cloned()
            .unwrap();
        let mut r = hl::EvalResult::from_validation(va.acc.clone(), health)?;
        r.weights = Some(serde_json::to_value(weight_stats(&w, &w0, &counts_orig))?);
        println!(
            "{}",
            json!({"expr": spec.expr, "eta": spec.eta, "decay": spec.decay, "sched": spec.sched,
                   "val_acc": pct(&va.acc), "score": r.score, "sec": t0.elapsed().as_secs_f64()})
        );
        Ok(r)
    };
    let cfg = hl::SearchConfig {
        budget,
        seed,
        ..Default::default()
    };
    let log = match mode {
        "hl" => {
            let art = out.join("hl_prompts");
            std::fs::create_dir_all(&art)?;
            let mut p = hl::CommandProposer::codex(&art, &art, tag);
            if let Some(cmd) = proposer_cmd {
                // whitespace-separated program and arguments; placeholders {prompt},
                // {response_path} and {work_dir} are substituted per round
                let mut parts = cmd.split_whitespace().map(std::ffi::OsString::from);
                p.program = parts.next().context("empty proposer command")?;
                p.args = parts.collect();
            }
            hl::run_hl_with_config(&cfg, &mut p, eval)?
        }
        "cma" => hl::run_cma_with_config(&cfg, eval)?,
        "random" => hl::run_random_with_config(&cfg, eval)?,
        m => bail!("unknown search mode {m}"),
    };
    let path = out.join(format!("search_{mode}_{tag}.json"));
    log.write_json(&path)?;
    Ok(serde_json::from_str(&std::fs::read_to_string(&path)?)?)
}
