//! Parity of the Rust core against the Python reference (fixture from
//! `python/tools/export_parity_fixture.py`, torch autograd on CPU, float32).

use serde_json::Value;
use teaching_fruitfly::flywire::Connectome;
use teaching_fruitfly::interface::{RailAssignment, RailCode, TypeOrder};
use teaching_fruitfly::model::{AlpnKcLayer, KcMbonWeights, KcResponse, Readout, SparseRows};
use teaching_fruitfly::tasks;
use teaching_fruitfly::train::{self, Plasticity, Rule};

fn fixture() -> Value {
    let p = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/python_reference_parity.json"
    );
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn close(a: f64, b: f64, rel: f64, abs: f64) -> bool {
    (a - b).abs() <= rel * b.abs().max(a.abs()) + abs
}

#[test]
fn rail_assignment_matches_python() {
    let fx = fixture();
    let conn = Connectome::load(None).unwrap();
    for (code, key) in [(RailCode::Dual, "dual"), (RailCode::Single, "single")] {
        let a = RailAssignment::new(&conn, code, TypeOrder::DeclaredSeed11);
        let py: Vec<u16> = fx[format!("rails_{key}")]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u16)
            .collect();
        assert_eq!(a.rail_of_alpn, py, "{key} rail assignment differs from Python");
    }
}

#[test]
fn task_labels_match_python_on_all_256_patterns() {
    let fx = fixture();
    for (legacy, labels) in fx["labels"].as_object().unwrap() {
        let t = tasks::find(legacy).unwrap();
        for (p, y) in labels.as_array().unwrap().iter().enumerate() {
            assert_eq!(
                tasks::label(t.name, p as u8) as u64,
                y.as_u64().unwrap(),
                "task {legacy} pattern {p}"
            );
        }
    }
}

struct Setup {
    h: SparseRows,
    w0: KcMbonWeights,
    ro: Readout,
    y: Vec<u32>,
}

fn setup(fx: &Value) -> Setup {
    let conn = Connectome::load(None).unwrap();
    let rails = RailAssignment::new(&conn, RailCode::Dual, TypeOrder::DeclaredSeed11);
    let layer = AlpnKcLayer::new(&conn.alpn_to_kc);
    let pats: Vec<u8> = fx["patterns"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u8)
        .collect();
    let mut h = SparseRows::new(conn.n_kc);
    let mut scratch = vec![0.0; conn.n_kc];
    let (mut idx, mut val) = (Vec::new(), Vec::new());
    for &p in &pats {
        layer.kc_rates(&rails.clean_drive(p), KcResponse::Lif, &mut scratch, &mut idx, &mut val);
        h.push_row(&idx, &val);
    }
    let w0 = KcMbonWeights::from_projection(&conn.kc_to_mbon);
    let rows: Vec<usize> = (0..pats.len()).collect();
    let r0 = train::mbon_rates(&w0, &h, &rows);
    let (mu, s, _) = train::standardisation(&r0, conn.n_mbon);
    let c = fx["n_classes"].as_u64().unwrap() as usize;
    let mut r = f32s(&fx["readout_raw"]);
    let kappa = train::calibration_kappa(&r0, &mu, &s, &r, conn.n_mbon, c, pats.len());
    assert!(
        close(kappa, fx["calib_kappa"].as_f64().unwrap(), 1e-4, 0.0),
        "kappa {kappa}"
    );
    r.iter_mut().for_each(|x| *x /= kappa as f32);
    let task = fx["task"].as_str().unwrap();
    let y = pats
        .iter()
        .map(|&p| tasks::label(tasks::find(task).unwrap().name, p) as u32)
        .collect();
    Setup {
        h,
        w0,
        ro: Readout {
            n_mbon: conn.n_mbon,
            n_classes: c,
            mu,
            s,
            r,
        },
        y,
    }
}

#[test]
fn forward_pass_matches_python() {
    let fx = fixture();
    let st = setup(&fx);
    for i in 0..st.h.n_rows() {
        let (idx, val) = st.h.row(i);
        assert_eq!(
            idx.len() as u64,
            fx["kc_nnz"][i].as_u64().unwrap(),
            "KC active count, pattern {i}"
        );
        let sum: f64 = val.iter().map(|&v| v as f64).sum();
        assert!(
            close(sum, fx["kc_sum"][i].as_f64().unwrap(), 1e-5, 1e-3),
            "KC rate sum pattern {i}"
        );
    }
    let rows: Vec<usize> = (0..st.h.n_rows()).collect();
    let r0 = train::mbon_rates(&st.w0, &st.h, &rows);
    let py: Vec<f32> = fx["mbon_rates"].as_array().unwrap().iter().flat_map(f32s).collect();
    for (a, b) in r0.iter().zip(&py) {
        assert!(close(*a as f64, *b as f64, 1e-4, 1e-3), "MBON rate {a} vs {b}");
    }
    let mut lg = vec![0.0; st.ro.n_classes];
    for i in 0..rows.len() {
        st.ro.logits(&r0[i * 96..(i + 1) * 96], &mut lg);
        let py = f32s(&fx["logits"][i]);
        for (a, b) in lg.iter().zip(&py) {
            assert!(close(*a as f64, *b as f64, 1e-3, 1e-4), "logit {a} vs {b}");
        }
    }
    let (_, loss) = train::evaluate(&st.w0, &st.ro, &st.h, &st.y, rows.len());
    assert!(close(loss, fx["loss"].as_f64().unwrap(), 1e-4, 1e-6), "loss {loss}");
}

#[test]
fn gradient_and_three_update_steps_match_python() {
    let fx = fixture();
    let st = setup(&fx);
    let n = st.w0.w.len();
    let batch: Vec<usize> = (0..st.h.n_rows()).collect();
    let mut parts = vec![vec![0.0; n]; 4];
    let mut grad = vec![0.0; n];
    train::batch_gradient(&st.w0, &st.ro, &st.h, &st.y, &batch, Rule::Adamw, &mut parts, &mut grad);
    let edges: Vec<(usize, usize)> = fx["sample_edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| (e[0].as_u64().unwrap() as usize, e[1].as_u64().unwrap() as usize))
        .collect();
    let gpy = f32s(&fx["grad_sample"]);
    let gmax = gpy.iter().fold(0.0f32, |a, &b| a.max(b.abs())) as f64;
    for (j, &(k, m)) in edges.iter().enumerate() {
        let a = grad[k * 96 + m] as f64;
        assert!(
            close(a, gpy[j] as f64, 1e-3, 1e-5 * gmax),
            "grad edge ({k},{m}): rust {a} python {}",
            gpy[j]
        );
    }
    let abs_sum: f64 = st.w0.edge_index.iter().map(|&i| grad[i].abs() as f64).sum();
    assert!(
        close(abs_sum, fx["grad_abs_sum"].as_f64().unwrap(), 1e-3, 0.0),
        "|grad| sum {abs_sum}"
    );

    for (rule, key) in [(Rule::Adamw, "adamw"), (Rule::Local, "local")] {
        let spec = &fx[key];
        let lr = spec["lr"].as_f64().unwrap() as f32;
        let mut opt = match rule {
            Rule::Adamw => Plasticity::new(
                rule,
                lr,
                spec["weight_decay"].as_f64().unwrap() as f32,
                n,
                spec["total_steps"].as_u64().unwrap() as usize,
            ),
            Rule::Local => Plasticity::new(rule, lr, 0.0, n, 1),
        };
        let mut w = st.w0.clone();
        for (t, py_loss) in f32s(&spec["losses"]).iter().enumerate() {
            let loss = train::batch_gradient(&w, &st.ro, &st.h, &st.y, &batch, rule, &mut parts, &mut grad);
            assert!(
                close(loss, *py_loss as f64, 1e-3, 1e-5),
                "{key} step {t}: loss {loss} vs {py_loss}"
            );
            opt.apply(&mut w, &grad);
        }
        let wpy = f32s(&spec["w_sample"]);
        let mut mismatched = 0;
        for (j, &(k, m)) in edges.iter().enumerate() {
            if !close(w.w[k * 96 + m] as f64, wpy[j] as f64, 1e-3, 1e-6) {
                mismatched += 1;
            }
        }
        // Adam-normalised steps amplify sign flips of near-zero gradients; allow a tiny fraction.
        assert!(
            mismatched * 100 <= edges.len(),
            "{key}: {mismatched}/{} sampled weights differ",
            edges.len()
        );
        let wsum: f64 = w.edge_index.iter().map(|&i| w.w[i] as f64).sum();
        assert!(
            close(wsum, spec["w_sum"].as_f64().unwrap(), 1e-4, 0.0),
            "{key}: weight sum {wsum}"
        );
    }
}
