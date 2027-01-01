//! Equal-budget validation searches and an external text-proposer bridge.

use crate::rules::{self, DeterministicRng, MiniCma, SearchRng, DIM, HI, LO};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const CODEX_PROMPT: &str = r#"You are the Heuristic-Learning teacher for a simulated fruit-fly brain (full FlyWire connectome rate model, 138,639 neurons).
ONLY the 62,261 KC->MBON synapse magnitudes are plastic; a FIXED random decoder reads 96 MBONs; you cannot change the decoder,
the inputs, or any other synapse. You design a LOCAL plasticity rule (and its schedule) that the brain then runs on its own.

Rule = one Python expression over these per-synapse quantities only:
  pre  = this synapse's KC rate/100Hz (time-mean, >=0; ~3.5% of KCs active per stimulus)
  post = this synapse's MBON rate/100Hz (>=0; ~16% of MBONs active)
  da   = error-coded dopamine scalar of this MBON's compartment: sum_c (onehot_c - p_c) * D[c,m] / sd_m  (signed, typically |da|~0.01-0.3)
  us   = valence-only dopamine scalar of this compartment: D[y,m] (depends only on the presented class, not on the prediction)
  w, w0 = current / initial weight in synapse-count units (w0 in [1,96], mean 4.1)
Allowed functions: relu, tanh, sign, abs, exp, sqrt, sigmoid, minimum, maximum; numeric constants; + - * / **.
No other names. Must use da or us. Update per mini-batch (128 stimuli):
  w <- clip(w + eta * sched * mean_batch(expr) - decay*(w - w0), 0, 200);  sched in {"const","cos"}.
Typical magnitude: pre*da averaged over a batch is ~1e-4..1e-3, so eta of order 1e2..1e4 is needed to move weights ~1 count/step.
Task (scored on validation; test is sealed): 5 heads trained jointly on noisy 8-bit symbols through the ALPN interface:
  xor2, parity4, add3x3_mod8 (8 classes), listops1 (8 classes), random_table8. Score = mean val accuracy over heads.
  Chance ~ 0.5,0.5,0.125,0.125,0.5. A frozen-brain trained linear readout of all 5,177 KCs reaches ~0.99,0.69,0.94,0.85,0.76 (reference only).
Each evaluation trains on 2,048 stimuli x 2 epochs. Budget is limited: propose exactly {K} NEW candidates that are diverse
yet informed by the history below. Health: frac_active should stay ~0.027 (runaway is penalised).

HISTORY (eval_id | expr | eta | decay | sched | val acc per head | mean | health frac_active):
{HISTORY}

Answer with ONLY a JSON list (no prose, no tools needed) of {K} objects:
[{"expr": "...", "eta": <float>, "decay": <float>, "sched": "const"|"cos", "why": "<=20 words"}]
"#;

pub type Health = Map<String, Value>;

fn constant_schedule() -> String {
    "const".into()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RuleSpec {
    pub expr: String,
    pub eta: f64,
    #[serde(default)]
    pub decay: f64,
    #[serde(default = "constant_schedule")]
    pub sched: String,
}

impl RuleSpec {
    pub fn audit(&self) -> Result<rules::Rule> {
        let rule = rules::audit(&self.expr)?;
        ensure!(
            self.eta.is_finite() && self.decay.is_finite(),
            "eta and decay must be finite"
        );
        ensure!(
            matches!(self.sched.as_str(), "const" | "cos"),
            "sched must be const or cos"
        );
        Ok(rule)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalResult {
    pub score: f64,
    pub val_acc: Vec<f64>,
    pub health: Health,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<Value>,
}

impl EvalResult {
    pub fn new(score: f64, val_acc: Vec<f64>, health: Health) -> Self {
        Self {
            score,
            val_acc,
            health,
            weights: None,
        }
    }
    pub fn from_validation(val_acc: Vec<f64>, health: Health) -> Result<Self> {
        Ok(Self::new(score_of(&val_acc, &health)?, val_acc, health))
    }
    fn validate(&self) -> Result<()> {
        ensure!(self.score.is_finite(), "non-finite validation score");
        ensure!(
            !self.val_acc.is_empty() && self.val_acc.iter().all(|x| x.is_finite()),
            "validation accuracies must be nonempty and finite"
        );
        Ok(())
    }
}

/// Reference health penalty: 0.2 unless activity is below 0.06 and the nan flag is false.
pub fn score_of(acc: &[f64], health: &Health) -> Result<f64> {
    ensure!(
        !acc.is_empty() && acc.iter().all(|x| x.is_finite()),
        "invalid validation accuracies"
    );
    let active = health
        .get("frac_active")
        .and_then(Value::as_f64)
        .context("missing health.frac_active")?;
    let nan = health
        .get("nan")
        .and_then(Value::as_bool)
        .context("missing health.nan")?;
    Ok(acc.iter().sum::<f64>() / acc.len() as f64 - if active < 0.06 && !nan { 0.0 } else { 0.2 })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchRecord {
    pub id: usize,
    pub source: String,
    pub expr: String,
    pub eta: Option<f64>,
    pub decay: Option<f64>,
    pub sched: Option<String>,
    #[serde(default)]
    pub why: Option<String>,
    pub score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_acc: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub health: Option<Health>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<Value>,
    #[serde(default)]
    pub error: Option<String>,
    pub sec: f64,
}

impl SearchRecord {
    pub fn used_brain_evaluation(&self) -> bool {
        self.val_acc.is_some() || self.score == Some(-1.0)
    }
    pub fn rule_spec(&self) -> Result<RuleSpec> {
        Ok(RuleSpec {
            expr: self.expr.clone(),
            eta: self.eta.context("missing eta")?,
            decay: self.decay.unwrap_or(0.0),
            sched: self.sched.clone().unwrap_or_else(constant_schedule),
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalProtocol {
    pub n_train: usize,
    pub epochs: usize,
    pub bs: usize,
}

impl Default for EvalProtocol {
    fn default() -> Self {
        Self {
            n_train: 2048,
            epochs: 2,
            bs: 128,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchLog {
    pub mode: String,
    pub budget_brain_evals: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_note: Option<String>,
    #[serde(default)]
    pub n_proposals_total: usize,
    pub n_locality_rejections: usize,
    pub best: Option<SearchRecord>,
    pub log: Vec<SearchRecord>,
    pub selection: String,
    #[serde(default)]
    pub eval_protocol: EvalProtocol,
}

impl SearchLog {
    pub fn write_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let mut file = BufWriter::new(File::create(path).with_context(|| format!("create {}", path.display()))?);
        serde_json::to_writer_pretty(&mut file, self)?;
        writeln!(file)?;
        file.flush()?;
        Ok(())
    }
}

fn general(x: f64, precision: usize) -> String {
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".into()
        } else if x.is_sign_negative() {
            "-inf".into()
        } else {
            "inf".into()
        };
    }
    let scientific = format!("{:.*e}", precision - 1, x);
    let (mantissa, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    fn trim(s: &str) -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').into()
        } else {
            s.into()
        }
    }
    if exponent < -4 || exponent >= precision as i32 {
        format!("{}e{exponent:+03}", trim(mantissa))
    } else {
        trim(&format!("{:.*}", (precision as i32 - exponent - 1).max(0) as usize, x))
    }
}

pub fn history_text(log: &[SearchRecord]) -> String {
    log.iter()
        .map(|r| match (&r.score, &r.val_acc) {
            (Some(_), Some(acc)) if !acc.is_empty() => {
                let mean = acc.iter().sum::<f64>() / acc.len() as f64;
                let frac = r
                    .health
                    .as_ref()
                    .and_then(|h| h.get("frac_active"))
                    .and_then(Value::as_f64)
                    .unwrap_or(f64::NAN);
                format!(
                    "{} | {} | {} | {} | {} | {} | {:.4} | {}",
                    r.id,
                    r.expr,
                    general(r.eta.unwrap_or(f64::NAN), 4),
                    general(r.decay.unwrap_or(f64::NAN), 3),
                    r.sched.as_deref().unwrap_or("None"),
                    acc.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(","),
                    mean,
                    if frac.is_nan() {
                        "nan".into()
                    } else {
                        format!("{frac:.4}")
                    }
                )
            }
            _ => format!(
                "{} | {} | REJECTED/FAILED: {}",
                r.id,
                r.expr,
                r.error.as_deref().unwrap_or("None")
            ),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn proposer_prompt(log: &[SearchRecord], k: usize) -> String {
    CODEX_PROMPT
        .replace("{K}", &k.to_string())
        .replace("{HISTORY}", &history_text(log))
}

/// Accept a JSON array directly or embedded in a fenced/prose response. Trailing text is ignored.
/// Individual malformed objects remain in the returned list for audit and rejection logging.
pub fn parse_proposals(text: &str, k: usize) -> Result<Vec<Value>> {
    ensure!(text.len() <= 1024 * 1024, "proposer response exceeds 1 MiB");
    if k == 0 {
        return Ok(Vec::new());
    }
    if let Ok(Value::Array(mut items)) = serde_json::from_str(text.trim()) {
        items.truncate(k);
        return Ok(items);
    }
    for (offset, _) in text.match_indices('[') {
        let mut stream = serde_json::Deserializer::from_str(&text[offset..]).into_iter::<Value>();
        if let Some(Ok(Value::Array(mut items))) = stream.next() {
            items.truncate(k);
            return Ok(items);
        }
    }
    bail!("proposer response contains no valid JSON array")
}

pub trait Proposer {
    fn propose(&mut self, prompt: &str, round: usize) -> Result<String>;
}

impl<F> Proposer for F
where
    F: FnMut(&str, usize) -> Result<String>,
{
    fn propose(&mut self, prompt: &str, round: usize) -> Result<String> {
        self(prompt, round)
    }
}

/// Arguments are passed directly, without shell interpolation. Whole-argument placeholders:
/// `{prompt}`, `{response_path}`, `{work_dir}`. Responses and prompts are retained for auditing.
pub struct CommandProposer {
    pub program: OsString,
    pub args: Vec<OsString>,
    pub work_dir: PathBuf,
    pub artifact_dir: PathBuf,
    pub tag: String,
    pub timeout: Duration,
}

impl CommandProposer {
    pub fn codex(work_dir: impl Into<PathBuf>, artifact_dir: impl Into<PathBuf>, tag: impl Into<String>) -> Self {
        Self {
            program: "codex".into(),
            args: [
                "exec",
                "-c",
                "model_reasoning_effort=xhigh",
                "--skip-git-repo-check",
                "-s",
                "read-only",
                "-C",
                "{work_dir}",
                "-o",
                "{response_path}",
                "{prompt}",
            ]
            .into_iter()
            .map(OsString::from)
            .collect(),
            work_dir: work_dir.into(),
            artifact_dir: artifact_dir.into(),
            tag: tag.into(),
            timeout: Duration::from_secs(900),
        }
    }
}

impl Proposer for CommandProposer {
    fn propose(&mut self, prompt: &str, round: usize) -> Result<String> {
        ensure!(
            !self.tag.is_empty()
                && self
                    .tag
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-')),
            "tag must contain only letters, digits, underscores or hyphens"
        );
        fs::create_dir_all(&self.artifact_dir)?;
        let artifact_dir = self.artifact_dir.canonicalize()?;
        let work_dir = self.work_dir.canonicalize().context("proposer working directory")?;
        let stem = format!("HL_{}_round{round}", self.tag);
        let response_path = artifact_dir.join(format!("{stem}.last.md"));
        let stdout_path = artifact_dir.join(format!("{stem}.stdout.log"));
        let stderr_path = artifact_dir.join(format!("{stem}.stderr.log"));
        fs::write(artifact_dir.join(format!("{stem}.prompt.md")), prompt)?;
        match fs::remove_file(&response_path) {
            Ok(()) => (),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
        let args: Vec<OsString> = self
            .args
            .iter()
            .map(|arg| match arg.to_str() {
                Some("{prompt}") => prompt.into(),
                Some("{response_path}") => response_path.as_os_str().into(),
                Some("{work_dir}") => work_dir.as_os_str().into(),
                _ => arg.clone(),
            })
            .collect();
        let mut child = Command::new(&self.program)
            .args(args)
            .current_dir(&work_dir)
            .stdin(Stdio::null())
            .stdout(File::create(&stdout_path)?)
            .stderr(File::create(&stderr_path)?)
            .spawn()
            .context("start proposer")?;
        let start = Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            if start.elapsed() >= self.timeout {
                let _ = child.kill();
                let _ = child.wait();
                bail!("proposer timed out after {:.3} seconds", self.timeout.as_secs_f64());
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        ensure!(
            status.success(),
            "proposer exited with {status}; see {}",
            stderr_path.display()
        );
        let path = if response_path.exists() {
            &response_path
        } else {
            &stdout_path
        };
        ensure!(
            fs::metadata(path)?.len() <= 1024 * 1024,
            "proposer response exceeds 1 MiB"
        );
        let response = fs::read_to_string(path)?;
        if path != &response_path {
            fs::write(&response_path, &response)?;
        }
        Ok(response)
    }
}

#[derive(Debug, Clone)]
pub struct SearchConfig {
    pub budget: usize,
    pub seed: u64,
    pub hw_eta: f64,
    pub proposals_per_round: usize,
    pub max_rounds: usize,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            budget: 24,
            seed: 0,
            hw_eta: 1000.0,
            proposals_per_round: 4,
            max_rounds: 20,
        }
    }
}

impl SearchConfig {
    fn validate(&self) -> Result<()> {
        ensure!(self.budget >= 1, "budget must include at least the anchor evaluation");
        ensure!(
            self.hw_eta.is_finite() && self.hw_eta > 0.0,
            "anchor eta must be positive and finite"
        );
        ensure!(
            self.proposals_per_round > 0 && self.max_rounds > 0,
            "round limits must be positive"
        );
        Ok(())
    }
}

fn evaluate<F>(raw: Value, source: String, log: &mut Vec<SearchRecord>, eval: &mut F)
where
    F: FnMut(&RuleSpec) -> Result<EvalResult>,
{
    let start = Instant::now();
    let mut record = SearchRecord {
        id: log.len(),
        source,
        expr: raw
            .get("expr")
            .and_then(Value::as_str)
            .unwrap_or("<invalid proposal>")
            .into(),
        eta: raw.get("eta").and_then(Value::as_f64),
        decay: raw.get("decay").and_then(Value::as_f64),
        sched: raw.get("sched").and_then(Value::as_str).map(str::to_owned),
        why: raw.get("why").and_then(Value::as_str).map(str::to_owned),
        score: None,
        val_acc: None,
        health: None,
        weights: None,
        error: None,
        sec: 0.0,
    };
    match serde_json::from_value::<RuleSpec>(raw) {
        Err(error) => record.error = Some(format!("proposal: {error}")),
        Ok(spec) => {
            record.decay = Some(spec.decay);
            record.sched = Some(spec.sched.clone());
            match spec.audit() {
                Err(error) => record.error = Some(format!("locality: {error}")),
                Ok(_) => match eval(&spec).and_then(|result| {
                    result.validate()?;
                    Ok(result)
                }) {
                    Ok(result) => {
                        record.score = Some(result.score);
                        record.val_acc = Some(result.val_acc);
                        record.health = Some(result.health);
                        record.weights = result.weights;
                    }
                    Err(error) => {
                        record.score = Some(-1.0);
                        record.error = Some(format!("evaluation: {error:#}").chars().take(300).collect());
                    }
                },
            }
        }
    }
    record.sec = (start.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    log.push(record);
}

fn used(log: &[SearchRecord]) -> usize {
    log.iter().filter(|r| r.used_brain_evaluation()).count()
}

fn anchor<F>(config: &SearchConfig, eval: &mut F) -> Result<Vec<SearchRecord>>
where
    F: FnMut(&RuleSpec) -> Result<EvalResult>,
{
    config.validate()?;
    let mut log = Vec::new();
    evaluate(
        serde_json::json!({"expr": rules::HANDWRITTEN_EXPR, "eta": config.hw_eta, "decay": 0.0, "sched": "const", "why": "hand-written anchor"}),
        "anchor".into(),
        &mut log,
        eval,
    );
    Ok(log)
}

fn finish(mode: &str, log: Vec<SearchRecord>, budget_note: Option<String>) -> SearchLog {
    let mut best: Option<SearchRecord> = None;
    for r in &log {
        if r.val_acc.is_some() && r.score.is_some() && best.as_ref().is_none_or(|b| r.score > b.score) {
            best = Some(r.clone());
        }
    }
    SearchLog {
        mode: mode.into(),
        budget_brain_evals: used(&log),
        budget_note,
        n_proposals_total: log.len(),
        n_locality_rejections: log.iter().filter(|r| r.score.is_none()).count(),
        best,
        log,
        selection: "validation split only; test sealed".into(),
        eval_protocol: EvalProtocol::default(),
    }
}

pub fn run_hl<P, F>(budget: usize, seed: u64, proposer: &mut P, eval: F) -> Result<SearchLog>
where
    P: Proposer + ?Sized,
    F: FnMut(&RuleSpec) -> Result<EvalResult>,
{
    run_hl_with_config(
        &SearchConfig {
            budget,
            seed,
            ..Default::default()
        },
        proposer,
        eval,
    )
}

pub fn run_hl_with_config<P, F>(config: &SearchConfig, proposer: &mut P, mut eval: F) -> Result<SearchLog>
where
    P: Proposer + ?Sized,
    F: FnMut(&RuleSpec) -> Result<EvalResult>,
{
    let mut log = anchor(config, &mut eval)?;
    let mut last_error = None;
    for round in 0..config.max_rounds {
        if used(&log) >= config.budget {
            break;
        }
        let k = config.proposals_per_round.min(config.budget - used(&log));
        let candidates = match proposer
            .propose(&proposer_prompt(&log, k), round)
            .and_then(|text| parse_proposals(&text, k))
        {
            Ok(candidates) => candidates,
            Err(error) => {
                last_error = Some(format!("round {round}: {error:#}"));
                continue;
            }
        };
        for candidate in candidates {
            if used(&log) >= config.budget {
                break;
            }
            evaluate(candidate, format!("hl_round{round}"), &mut log, &mut eval);
        }
    }
    let note = (used(&log) < config.budget).then(|| {
        let mut note = format!(
            "stopped after {} rounds with {} of {} brain evaluations",
            config.max_rounds,
            used(&log),
            config.budget
        );
        if let Some(error) = last_error {
            note.push_str(&format!("; last proposer error: {error}"));
        }
        note
    });
    Ok(finish("hl", log, note))
}

fn family_candidate(theta: &[f64; DIM]) -> Value {
    let params = rules::family_params(theta);
    serde_json::json!({"expr": rules::family_expr(theta), "eta": params.eta, "decay": params.decay, "sched": "const"})
}

pub fn run_cma<F>(budget: usize, seed: u64, eval: F) -> Result<SearchLog>
where
    F: FnMut(&RuleSpec) -> Result<EvalResult>,
{
    run_cma_with_config(
        &SearchConfig {
            budget,
            seed,
            ..Default::default()
        },
        eval,
    )
}

pub fn run_cma_with_config<F>(config: &SearchConfig, eval: F) -> Result<SearchLog>
where
    F: FnMut(&RuleSpec) -> Result<EvalResult>,
{
    run_cma_with_rng(config, DeterministicRng::new(config.seed), eval)
}

pub fn run_cma_with_rng<R, F>(config: &SearchConfig, rng: R, mut eval: F) -> Result<SearchLog>
where
    R: SearchRng,
    F: FnMut(&RuleSpec) -> Result<EvalResult>,
{
    let mut log = anchor(config, &mut eval)?;
    let mut x0 = [0.0; DIM];
    x0[0] = 1.0;
    x0[8] = config.hw_eta.log10() - 2.0;
    x0[9] = -5.0;
    let mut cma = MiniCma::with_rng(x0, 0.4, 6, rng).map_err(anyhow::Error::msg)?;
    let mut stalled = 0;
    while used(&log) < config.budget {
        let before = used(&log);
        let mut x = cma.ask().map_err(anyhow::Error::msg)?;
        x.truncate(config.budget - before);
        let mut f = Vec::new();
        for theta in &x {
            evaluate(
                family_candidate(theta),
                format!("cma_gen{}", cma.generation),
                &mut log,
                &mut eval,
            );
            f.push(-log.last().unwrap().score.unwrap_or(-1.0));
        }
        if x.len() == cma.lam {
            cma.tell(&x, &f).map_err(anyhow::Error::msg)?;
        }
        stalled = if used(&log) == before { stalled + 1 } else { 0 };
        if stalled == 20 {
            return Ok(finish(
                "cma",
                log,
                Some("stopped after 20 populations without a brain evaluation".into()),
            ));
        }
    }
    Ok(finish("cma", log, None))
}

pub fn run_random<F>(budget: usize, seed: u64, eval: F) -> Result<SearchLog>
where
    F: FnMut(&RuleSpec) -> Result<EvalResult>,
{
    run_random_with_config(
        &SearchConfig {
            budget,
            seed,
            ..Default::default()
        },
        eval,
    )
}

pub fn run_random_with_config<F>(config: &SearchConfig, eval: F) -> Result<SearchLog>
where
    F: FnMut(&RuleSpec) -> Result<EvalResult>,
{
    let seed = config
        .seed
        .checked_add(100)
        .context("random-search seed + 100 overflows u64")?;
    run_random_with_rng(config, DeterministicRng::new(seed), eval)
}

pub fn run_random_with_rng<R, F>(config: &SearchConfig, mut rng: R, mut eval: F) -> Result<SearchLog>
where
    R: SearchRng,
    F: FnMut(&RuleSpec) -> Result<EvalResult>,
{
    let mut log = anchor(config, &mut eval)?;
    let mut stalled = 0;
    while used(&log) < config.budget {
        let before = used(&log);
        let x = std::array::from_fn(|i| LO[i] + (HI[i] - LO[i]) * rng.uniform());
        evaluate(family_candidate(&x), "random".into(), &mut log, &mut eval);
        stalled = if used(&log) == before { stalled + 1 } else { 0 };
        if stalled == 120 {
            return Ok(finish(
                "random",
                log,
                Some("stopped after 120 proposals without a brain evaluation".into()),
            ));
        }
    }
    Ok(finish("random", log, None))
}
