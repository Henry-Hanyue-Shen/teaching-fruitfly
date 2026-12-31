//! End-to-end smoke training on the real connectome (small sizes; runs in seconds).

use teaching_fruitfly::bench::{self, Overrides};
use teaching_fruitfly::flywire::Connectome;

fn run(items: &[(&str, &str)], ov: &Overrides) -> Vec<teaching_fruitfly::metrics::RunRecord> {
    let conn = Connectome::load(None).unwrap();
    let items: Vec<(String, String)> = items.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
    let jobs = bench::expand("test", &items, &[0]).unwrap();
    let mut recs = Vec::new();
    bench::run_jobs(&conn, jobs, ov, false, |r| recs.push(r)).unwrap();
    recs
}

#[test]
fn plastic_circuit_acquires_and_and_xor_frozen_does_not() {
    let ov = Overrides {
        epochs: Some(3),
        n_train: Some(4096),
        n_val: Some(1024),
        ..Default::default()
    };
    let recs = run(&[("plastic", "and2,xor2"), ("frozen", "xor2")], &ov);
    let get = |c: &str, t: &str| recs.iter().find(|r| r.condition == c && r.task == t).unwrap();
    assert!(get("plastic", "and2").best_val_acc > 0.99);
    assert!(get("plastic", "xor2").best_val_acc > 0.85);
    let fz = get("frozen", "xor2");
    assert!(fz.best_val_acc < 0.6 && fz.epoch_trace.is_empty());
    assert_eq!(get("plastic", "xor2").n_trainable_edges, 62_261);
}

#[test]
fn runs_are_reproducible_for_a_seed() {
    let ov = Overrides {
        epochs: Some(1),
        n_train: Some(2048),
        n_val: Some(512),
        ..Default::default()
    };
    let a = run(&[("plastic", "parity3")], &ov);
    let b = run(&[("plastic", "parity3")], &ov);
    assert_eq!(a[0].best_val_acc, b[0].best_val_acc);
    assert_eq!(a[0].epoch_trace[0].train_loss, b[0].epoch_trace[0].train_loss);
}

#[test]
fn controls_change_what_they_claim() {
    let conn = Connectome::load(None).unwrap();
    use teaching_fruitfly::bench::{kc_mbon_projection, KcMbonWiring};
    let real = kc_mbon_projection(&conn, KcMbonWiring::Real);
    let sh = kc_mbon_projection(&conn, KcMbonWiring::ShuffleWeights);
    let rw = kc_mbon_projection(&conn, KcMbonWiring::Rewired);
    let set = |p: &teaching_fruitfly::flywire::Projection| {
        let mut v: Vec<(u32, u32)> = p.edges.iter().map(|e| (e.pre, e.post)).collect();
        v.sort();
        v
    };
    let real_set = set(&real);
    assert_eq!(real_set, set(&sh), "weight shuffle keeps the real topology");
    let overlap = set(&rw).iter().filter(|e| real_set.binary_search(e).is_ok()).count();
    assert!(
        (overlap as f64) < 0.5 * real.n_edges() as f64,
        "true rewire must change most edges ({overlap})"
    );
    assert_eq!(rw.out_degree(), real.out_degree());
}
