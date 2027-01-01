use anyhow::{bail, Result};
use fruitfly_fullbrain::hl::*;
use fruitfly_fullbrain::rules;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn health() -> Health {
    json!({"frac_active":0.027,"nan":false}).as_object().unwrap().clone()
}
fn mock_eval(rule: &RuleSpec) -> Result<EvalResult> {
    Ok(EvalResult::new(-(rule.eta.log10() - 3.9).abs(), vec![0.5; 5], health()))
}

static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);
struct Temp(PathBuf);
impl Temp {
    fn new(label: &str) -> Self {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target").join(format!(
            "w3-{label}-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn robust_json_extraction_and_truncation() {
    for text in [
        r#"[{"expr":"pre*da","eta":8000}]"#,
        "```json\n[{\"expr\":\"pre*da\",\"eta\":8000}]\n```",
        "[not JSON] prose [{\"expr\":\"pre*da\",\"eta\":8000,\"why\":\"literal ] and [ symbols\"}] trailing [ignored]",
    ] {
        let parsed = parse_proposals(text, 4).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0]["eta"], 8000);
    }
    assert_eq!(parse_proposals("[1,2,3,4,5]", 4).unwrap().len(), 4);
    assert!(parse_proposals("[]", 4).unwrap().is_empty());
    assert!(parse_proposals("not JSON", 0).unwrap().is_empty());
    assert!(parse_proposals("{}", 4).is_err());
    assert!(parse_proposals("[{\"eta\":NaN}]", 4).is_err());
    assert!(parse_proposals(&" ".repeat(1024 * 1024 + 1), 4).is_err());
}

#[test]
fn archived_proposals_all_pass_locality() {
    for answer in [
        include_str!("fixtures/w3/hl_round0.json"),
        include_str!("fixtures/w3/hl_round1.json"),
        include_str!("fixtures/w3/hl_round2.json"),
    ] {
        let proposals = parse_proposals(answer, 4).unwrap();
        assert_eq!(proposals.len(), 4);
        for p in proposals {
            serde_json::from_value::<RuleSpec>(p).unwrap().audit().unwrap();
        }
    }
}

fn archived_log() -> SearchLog {
    let mut log: SearchLog = serde_json::from_str(include_str!("fixtures/w3/search_hl_reference.json")).unwrap();
    let activity = [
        0.0272, 0.0282, 0.0266, 0.0286, 0.0314, 0.0310, 0.0271, 0.0346, 0.0357, 0.027,
    ];
    for (r, frac) in log.log.iter_mut().zip(activity) {
        r.health = Some(json!({"frac_active":frac,"nan":false}).as_object().unwrap().clone());
    }
    log
}

#[test]
fn history_and_prompt_match_all_archived_rounds() {
    let reference = archived_log();
    for (n, prompt) in [
        (1, include_str!("fixtures/w3/hl_round0.prompt.txt")),
        (5, include_str!("fixtures/w3/hl_round1.prompt.txt")),
        (9, include_str!("fixtures/w3/hl_round2.prompt.txt")),
    ] {
        assert_eq!(proposer_prompt(&reference.log[..n], 4), prompt);
    }
    assert!(CODEX_PROMPT.contains("eta of order 1e2..1e4"));
}

#[test]
fn replay_saved_hl_responses_under_equal_ten_eval_cut() {
    let reference = archived_log();
    let mut eval_index = 0;
    let mut rounds = Vec::new();
    let answers = [
        include_str!("fixtures/w3/hl_round0.json"),
        include_str!("fixtures/w3/hl_round1.json"),
        include_str!("fixtures/w3/hl_round2.json"),
    ];
    let mut proposer = |prompt: &str, round: usize| -> Result<String> {
        assert_eq!(
            prompt,
            proposer_prompt(&reference.log[..1 + 4 * round], if round == 2 { 1 } else { 4 })
        );
        rounds.push(round);
        Ok(answers[round].into())
    };
    let log = run_hl(10, 0, &mut proposer, |rule| {
        let rec = &reference.log[eval_index];
        eval_index += 1;
        assert_eq!(*rule, rec.rule_spec()?);
        Ok(EvalResult::new(
            rec.score.unwrap(),
            rec.val_acc.clone().unwrap(),
            rec.health.clone().unwrap(),
        ))
    })
    .unwrap();
    assert_eq!(rounds, [0, 1, 2]);
    assert_eq!(eval_index, 10);
    assert_eq!(log.budget_brain_evals, 10);
    assert_eq!(log.n_proposals_total, 10);
    assert_eq!(log.n_locality_rejections, 0);
    assert_eq!(log.best.as_ref().unwrap().id, 1);
    assert_eq!(log.best.unwrap().score, Some(0.4673828125));
    assert_eq!(log.log[9].eta, Some(10000.));
    assert_eq!(log.log[9].source, "hl_round2");
}

#[test]
fn rejected_proposals_do_not_spend_brain_budget_and_failures_do() {
    let mut callback_count = 0;
    let mut proposer = |prompt: &str, round: usize| -> Result<String> {
        Ok(match round {
            0 => {
                assert!(prompt.contains("exactly 4 NEW"));
                json!([
                    {"expr":"__import__('os')+da","eta":1}, {"expr":"da","eta":"bad"},
                    {"expr":"pre*da","eta":2000}, {"expr":"pre*da","eta":3000}
                ])
                .to_string()
            }
            1 => {
                assert!(prompt.contains("exactly 2 NEW"));
                assert!(prompt.contains("REJECTED/FAILED"));
                json!([
                    {"expr":"pre*da","eta":8000}, {"expr":"pre*da","eta":10000}
                ])
                .to_string()
            }
            _ => panic!("unexpected round"),
        })
    };
    let log = run_hl(5, 0, &mut proposer, |r| {
        callback_count += 1;
        if r.eta == 2000. {
            bail!("mock training failure");
        }
        mock_eval(r)
    })
    .unwrap();
    assert_eq!(callback_count, 5);
    assert_eq!(log.budget_brain_evals, 5);
    assert_eq!(log.n_locality_rejections, 2);
    assert_eq!(log.n_proposals_total, 7);
    assert_eq!(log.log[3].score, Some(-1.));
    assert!(log.log[3].val_acc.is_none());
    assert_eq!(log.best.unwrap().eta, Some(8000.));
    for (id, rec) in log.log.iter().enumerate() {
        assert_eq!(rec.id, id);
    }
}

#[test]
fn proposer_failures_and_empty_responses_stop_at_round_limit() {
    let config = SearchConfig {
        budget: 5,
        max_rounds: 3,
        ..Default::default()
    };
    let mut calls = 0;
    let mut proposer = |_: &str, _: usize| -> Result<String> {
        calls += 1;
        bail!("offline");
    };
    let log = run_hl_with_config(&config, &mut proposer, mock_eval).unwrap();
    assert_eq!(calls, 3);
    assert_eq!(log.budget_brain_evals, 1);
    assert!(log.budget_note.as_ref().unwrap().contains("1 of 5"));
    assert!(log.budget_note.unwrap().contains("offline"));
    let mut empty = |_: &str, _: usize| -> Result<String> { Ok("[]".into()) };
    let log = run_hl_with_config(&config, &mut empty, mock_eval).unwrap();
    assert_eq!(log.budget_brain_evals, 1);
    let mut malformed = |_: &str, _: usize| -> Result<String> { Ok("broken JSON".into()) };
    let log = run_hl_with_config(&config, &mut malformed, mock_eval).unwrap();
    assert!(log.budget_note.unwrap().contains("no valid JSON array"));
}

#[test]
fn anchor_is_eval_zero_and_budget_one_does_not_propose() {
    let mut proposer = |_: &str, _: usize| -> Result<String> {
        panic!("no proposals needed");
    };
    for log in [
        run_hl(1, 7, &mut proposer, mock_eval).unwrap(),
        run_cma(1, 7, mock_eval).unwrap(),
        run_random(1, 7, mock_eval).unwrap(),
    ] {
        assert_eq!(log.budget_brain_evals, 1);
        let r = &log.log[0];
        assert_eq!(r.id, 0);
        assert_eq!(r.source, "anchor");
        assert_eq!(r.expr, "pre*da");
        assert_eq!(r.eta, Some(1000.));
        assert_eq!(r.decay, Some(0.));
        assert_eq!(r.sched.as_deref(), Some("const"));
    }
    assert!(run_cma(0, 0, mock_eval).is_err());
    assert!(run_random(0, 0, mock_eval).is_err());
    assert!(run_hl(0, 0, &mut proposer, mock_eval).is_err());
}

#[test]
fn all_callback_failures_preserve_budget_without_inventing_a_best() {
    let log = run_cma(10, 0, |_| bail!("failed")).unwrap();
    assert_eq!(log.budget_brain_evals, 10);
    assert!(log.best.is_none());
    assert_eq!(log.n_locality_rejections, 0);
    assert!(log.log.iter().all(|r| r.score == Some(-1.) && r.error.is_some()));
}

#[test]
fn cma_and_random_improve_mock_objective_and_respect_partial_generations() {
    let cma = run_cma(61, 0, mock_eval).unwrap();
    let random = run_random(61, 0, mock_eval).unwrap();
    for log in [&cma, &random] {
        assert_eq!(log.budget_brain_evals, 61);
        assert_eq!(log.n_proposals_total, 61);
        assert!(
            log.best.as_ref().unwrap().score.unwrap() > -0.05,
            "{} best {:?}",
            log.mode,
            log.best.as_ref().unwrap().score
        );
        for rec in &log.log {
            rules::audit(&rec.expr).unwrap();
        }
    }
    let partial = run_cma(10, 0, mock_eval).unwrap();
    assert_eq!(partial.log[6].source, "cma_gen0");
    assert_eq!(partial.log[7].source, "cma_gen1");
    assert_eq!(partial.log[9].source, "cma_gen1");
    let again = run_cma(10, 0, mock_eval).unwrap();
    for (a, b) in partial.log.iter().zip(&again.log) {
        assert_eq!(a.rule_spec().unwrap(), b.rule_spec().unwrap());
    }
}

#[test]
fn random_matches_reference_seed_offset_and_full_family_mapping() {
    let expected: Vec<RuleSpec> = serde_json::from_str(include_str!("fixtures/w3/random_reference.json")).unwrap();
    let log = run_random(11, 0, mock_eval).unwrap();
    for (actual, expected) in log.log[1..].iter().zip(expected) {
        let actual = actual.rule_spec().unwrap();
        assert_eq!(actual.expr, expected.expr);
        assert_eq!(actual.sched, expected.sched);
        assert!((actual.eta / expected.eta - 1.).abs() < 2e-15);
        assert!((actual.decay / expected.decay - 1.).abs() < 2e-15);
    }
}

#[test]
fn cma_first_generation_matches_archived_candidates() {
    let expected: SearchLog = serde_json::from_str(include_str!("fixtures/w3/search_cma_reference.json")).unwrap();
    let log = run_cma(7, 0, mock_eval).unwrap();
    for (actual, expected) in log.log.iter().zip(expected.log) {
        assert_eq!(actual.expr, expected.expr);
        assert_eq!(actual.source, expected.source);
        assert!((actual.eta.unwrap() / expected.eta.unwrap() - 1.).abs() < 2e-15);
        if expected.decay != Some(0.) {
            assert!((actual.decay.unwrap() / expected.decay.unwrap() - 1.).abs() < 2e-15);
        }
    }
}

#[test]
fn score_penalty_boundary_and_best_ties() {
    let mut h = health();
    assert_eq!(score_of(&[0.2, 0.6], &h).unwrap(), 0.4);
    h.insert("frac_active".into(), json!(0.06));
    assert_eq!(score_of(&[0.2, 0.6], &h).unwrap(), 0.2);
    h.insert("frac_active".into(), json!(0.01));
    h.insert("nan".into(), json!(true));
    assert_eq!(score_of(&[0.2, 0.6], &h).unwrap(), 0.2);
    assert!(score_of(&[], &h).is_err());
    let log = run_random(4, 0, |_| Ok(EvalResult::new(0.5, vec![0.5; 5], health()))).unwrap();
    assert_eq!(log.best.unwrap().id, 0);
}

#[test]
fn parameter_validation_and_nonfinite_callback_scores() {
    for (eta, decay, sched) in [(f64::INFINITY, 0., "const"), (1., f64::NAN, "const"), (1., 0., "other")] {
        assert!(RuleSpec {
            expr: "da".into(),
            eta,
            decay,
            sched: sched.into()
        }
        .audit()
        .is_err());
    }
    let log = run_random(2, 0, |_| Ok(EvalResult::new(f64::NAN, vec![0.5; 5], health()))).unwrap();
    assert_eq!(log.budget_brain_evals, 2);
    assert!(log.best.is_none());
    assert!(log.log.iter().all(|r| r.score == Some(-1.)));
}

#[test]
fn search_log_json_fields_round_trip() {
    let temp = Temp::new("log");
    let path = temp.0.join("search_hl_v1.json");
    let log = run_random(3, 0, mock_eval).unwrap();
    log.write_json(&path).unwrap();
    let value: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    for key in [
        "mode",
        "budget_brain_evals",
        "n_proposals_total",
        "n_locality_rejections",
        "best",
        "log",
        "selection",
        "eval_protocol",
    ] {
        assert!(value.get(key).is_some(), "missing {key}");
    }
    assert_eq!(value["eval_protocol"], json!({"n_train":2048,"epochs":2,"bs":128}));
    assert_eq!(value["selection"], "validation split only; test sealed");
    let decoded: SearchLog = serde_json::from_value(value).unwrap();
    assert_eq!(decoded.log.len(), 3);
}

#[test]
fn default_command_has_read_only_sandbox_and_exact_reasoning_setting() {
    let command = CommandProposer::codex(".", ".", "hl_test");
    let args: Vec<_> = command.args.iter().map(|s| s.to_str().unwrap()).collect();
    assert_eq!(command.program, "codex");
    assert_eq!(
        args[..7],
        [
            "exec",
            "-c",
            "model_reasoning_effort=xhigh",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-C"
        ]
    );
    assert_eq!(command.timeout, Duration::from_secs(900));
}

#[cfg(unix)]
#[test]
fn command_proposer_runs_offline_and_preserves_literal_prompt() {
    let temp = Temp::new("command");
    let mut proposer = CommandProposer::codex(&temp.0, &temp.0, "mock");
    proposer.program = "/bin/sh".into();
    proposer.args = ["-c", "printf '%s' \"$1\"", "mock", "{prompt}"]
        .into_iter()
        .map(Into::into)
        .collect();
    let prompt = r#"[{"expr":"pre*da","eta":1000,"why":"`literal` $(literal) ; [ ]"}]"#;
    assert_eq!(proposer.propose(prompt, 0).unwrap(), prompt);
    assert_eq!(
        std::fs::read_to_string(temp.0.join("HL_mock_round0.prompt.md")).unwrap(),
        prompt
    );
    assert_eq!(
        std::fs::read_to_string(temp.0.join("HL_mock_round0.last.md")).unwrap(),
        prompt
    );
    assert_eq!(parse_proposals(prompt, 4).unwrap().len(), 1);
    proposer.args = [
        "-c",
        "printf '%s' \"$2\" > \"$1\"",
        "mock",
        "{response_path}",
        "{prompt}",
    ]
    .into_iter()
    .map(Into::into)
    .collect();
    assert_eq!(proposer.propose(prompt, 1).unwrap(), prompt);
}

#[cfg(unix)]
#[test]
fn command_failures_timeouts_and_stale_outputs() {
    let temp = Temp::new("timeout");
    let mut proposer = CommandProposer::codex(&temp.0, &temp.0, "mock");
    proposer.program = "/bin/sh".into();
    std::fs::write(temp.0.join("HL_mock_round0.last.md"), "stale").unwrap();
    proposer.args = ["-c", "exit 7"].into_iter().map(Into::into).collect();
    assert!(proposer
        .propose("prompt", 0)
        .unwrap_err()
        .to_string()
        .contains("exited"));
    assert!(!temp.0.join("HL_mock_round0.last.md").exists());
    proposer.args = ["-c", "exec sleep 2"].into_iter().map(Into::into).collect();
    proposer.timeout = Duration::from_millis(25);
    assert!(proposer
        .propose("prompt", 1)
        .unwrap_err()
        .to_string()
        .contains("timed out"));
    proposer.tag = "../invalid".into();
    assert!(proposer.propose("prompt", 2).is_err());
}
