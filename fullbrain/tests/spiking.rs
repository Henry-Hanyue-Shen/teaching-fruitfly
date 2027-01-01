use fruitfly_fullbrain::connectome::{Connectome, Edge, IncomingEdge, Neuron};
use fruitfly_fullbrain::lif::{Config, Simulation, DELAY_STEPS, POISSON_WEIGHT_MV, V_REST_MV, WEIGHT_MV};
use fruitfly_fullbrain::p1::FixedDecoder;
use fruitfly_fullbrain::rate::{Init, P1Brain, Sets};
use fruitfly_fullbrain::spiking::{correlations, recalibrate, replacement_weights};

fn graph() -> Connectome {
    Connectome {
        neurons: (0..3)
            .map(|i| Neuron {
                root_id: i,
                super_class: String::new(),
                cell_class: String::new(),
                cell_sub_class: String::new(),
                cell_type: String::new(),
                side: String::new(),
                flow: String::new(),
                nerve: String::new(),
                top_nt: String::new(),
                top_nt_conf: None,
                in_shiu: true,
            })
            .collect(),
        edges: vec![
            Edge {
                post: 1,
                syn_count: 10,
                sign: 1,
            },
            Edge {
                post: 2,
                syn_count: 20,
                sign: -1,
            },
        ],
        out_offsets: vec![0, 2, 2, 2],
        in_offsets: vec![0, 0, 1, 2],
        incoming: vec![
            IncomingEdge { pre: 0, edge_index: 0 },
            IncomingEdge { pre: 0, edge_index: 1 },
        ],
        manifest: serde_json::json!({}),
    }
}

fn config(threads: usize) -> Config {
    Config {
        rate_hz: 0.0,
        duration_ms: 10.0,
        seed: 710000,
        trial: 5120,
        threads,
    }
}

#[test]
fn heterogeneous_inputs_use_voltage_kicks_and_zero_target_refractory() {
    let con = graph();
    let mut sim = Simulation::new_with_rates(&con, config(1), &[0, 1], &[10000.0, 0.0], &[], &[0, 1]).unwrap();
    sim.step();
    assert_eq!(sim.state(0).v_mv, V_REST_MV + POISSON_WEIGHT_MV);
    assert_eq!(sim.spike_counts(), [0, 0, 0]);
    sim.step();
    assert_eq!(sim.spike_counts(), [1, 0, 0]);
    assert_eq!(sim.state(0).v_mv, V_REST_MV);
    assert_eq!(sim.state(0).g_mv, 0.0);
    sim.step();
    assert_eq!(sim.state(0).v_mv, V_REST_MV + POISSON_WEIGHT_MV);
    sim.step();
    assert_eq!(sim.spike_counts(), [2, 0, 0]);
    // A target with zero requested input still has zero refractory time.
    let mut zero = Simulation::new_with_rates(&con, config(1), &[1], &[0.0], &[], &[]).unwrap();
    zero.set_initial_state(1, -40.0, 0.0).unwrap();
    zero.step();
    assert!(!zero.state(1).not_refractory);
    zero.step();
    assert!(zero.state(1).not_refractory);
}

#[test]
fn replacement_is_fractional_and_preserves_frozen_edges_and_delay() {
    let con = graph();
    let sets = Sets {
        alpn: vec![2],
        kc: vec![0],
        mbon: vec![1],
        dn: vec![],
        central: vec![],
    };
    let brain = P1Brain::new(&con, sets, Init::Counts, 1.0, None).unwrap();
    let weights = replacement_weights(&con, &brain, &[6.5]).unwrap();
    assert_eq!(weights, [6.5 * WEIGHT_MV, -20.0 * WEIGHT_MV]);
    let mut sim = Simulation::new_with_rates(&con, config(1), &[0], &[0.0], &[], &[]).unwrap();
    sim.set_edge_weights_mv(&weights).unwrap();
    sim.set_initial_state(0, -40.0, 0.0).unwrap();
    for _ in 0..DELAY_STEPS {
        sim.step();
        assert_eq!(sim.state(1).g_mv, 0.0);
        assert_eq!(sim.state(2).g_mv, 0.0);
    }
    sim.step();
    assert_eq!(sim.state(1).g_mv, weights[0]);
    assert_eq!(sim.state(2).g_mv, weights[1]);
    assert!(sim.set_edge_weights_mv(&weights).is_err());
    assert!(replacement_weights(&con, &brain, &[-1.0]).is_err());
    assert!(replacement_weights(&con, &brain, &[f32::NAN]).is_err());
    assert!(replacement_weights(&con, &brain, &[]).is_err());
}

#[test]
fn serial_and_parallel_overlay_paths_and_uniform_input_api_match() {
    let con = graph();
    let weights = [400.25, -12.75];
    let mut one = Simulation::new_with_rates(&con, config(1), &[0, 1], &[150.0, 900.0], &[], &[0, 1, 2]).unwrap();
    one.set_edge_weights_mv(&weights).unwrap();
    one.run().unwrap();
    let mut two = Simulation::new_with_rates(&con, config(2), &[0, 1], &[150.0, 900.0], &[], &[0, 1, 2]).unwrap();
    two.set_edge_weights_mv(&weights).unwrap();
    two.run().unwrap();
    assert_eq!(one.raster(), two.raster());
    for i in 0..3 {
        assert_eq!(one.state(i).v_mv.to_bits(), two.state(i).v_mv.to_bits());
        assert_eq!(one.state(i).g_mv.to_bits(), two.state(i).g_mv.to_bits());
    }
    let cfg = Config {
        rate_hz: 900.0,
        ..config(1)
    };
    let mut old = Simulation::new(&con, cfg.clone(), &[0, 1], &[], &[0, 1, 2]).unwrap();
    let mut new = Simulation::new_with_rates(&con, cfg, &[0, 1], &[900.0, 900.0], &[], &[0, 1, 2]).unwrap();
    old.run().unwrap();
    new.run().unwrap();
    assert_eq!(old.raster(), new.raster());
    assert_eq!(old.spike_counts(), new.spike_counts());
}

#[test]
fn invalid_inputs_and_overlays_are_rejected() {
    let con = graph();
    for rates in [&[][..], &[f32::NAN], &[-1.0], &[10001.0]] {
        assert!(Simulation::new_with_rates(&con, config(1), &[0], rates, &[], &[]).is_err());
    }
    assert!(Simulation::new_with_rates(&con, config(1), &[0, 0], &[1.0, 1.0], &[], &[]).is_err());
    assert!(Simulation::new_with_rates(&con, config(1), &[3], &[1.0], &[], &[]).is_err());
    let mut sim = Simulation::new(&con, config(1), &[], &[], &[]).unwrap();
    assert!(sim.set_edge_weights_mv(&[]).is_err());
    assert!(sim.set_edge_weights_mv(&[f64::NAN, 1.0]).is_err());
}

#[test]
fn calibration_uses_sample_sd_and_keeps_decoder_matrices() {
    let dec = FixedDecoder {
        mu: vec![100.0, 200.0],
        sd: vec![3.0, 4.0],
        d: vec![vec![1.0, 2.0, 3.0, 4.0]],
        n_classes: vec![2],
        m: 2,
    };
    let fresh = recalibrate(&dec, &[0.0, 5.0, 2.0, 5.0, 4.0, 5.0]).unwrap();
    assert_eq!(fresh.mu, [2.0, 5.0]);
    assert_eq!(fresh.sd, [2.0, 1.0]);
    assert_eq!(fresh.d, dec.d);
    assert_eq!(dec.mu, [100.0, 200.0]);
    assert!(recalibrate(&dec, &[1.0, 2.0]).is_err());
}

#[test]
fn correlation_reports_constants_as_null() {
    let result = correlations(
        &[1.0, 5.0, 2.0, 5.0, 3.0, 5.0],
        &[3.0, 0.0, 2.0, 1.0, 1.0, 2.0],
        &[10, 11],
    );
    assert_eq!(result["valid_mbons"], 1);
    assert_eq!(result["undefined_constant_mbons"], 1);
    assert_eq!(result["per_mbon"][0]["pearson"], -1.0);
    assert!(result["per_mbon"][1]["pearson"].is_null());
}
