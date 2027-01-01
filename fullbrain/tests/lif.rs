use fruitfly_fullbrain::connectome::{Connectome, Edge, IncomingEdge, Neuron};
use fruitfly_fullbrain::lif::*;

fn graph(n: usize, records: &[(usize, usize, u32, i32)]) -> Connectome {
    let neurons = (0..n)
        .map(|i| Neuron {
            root_id: i as u64,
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
        .collect();
    let mut records = records.to_vec();
    records.sort_unstable();
    let mut out_offsets = vec![0; n + 1];
    let mut in_offsets = vec![0; n + 1];
    let mut edges = Vec::new();
    for &(pre, post, syn_count, sign) in &records {
        out_offsets[pre + 1] += 1;
        in_offsets[post + 1] += 1;
        edges.push(Edge {
            post: post as u32,
            syn_count,
            sign,
        });
    }
    for i in 1..=n {
        out_offsets[i] += out_offsets[i - 1];
        in_offsets[i] += in_offsets[i - 1];
    }
    let mut incoming = vec![IncomingEdge { pre: 0, edge_index: 0 }; edges.len()];
    let mut cursor = in_offsets.clone();
    for (idx, &(pre, post, _, _)) in records.iter().enumerate() {
        incoming[cursor[post]] = IncomingEdge {
            pre: pre as u32,
            edge_index: idx as u32,
        };
        cursor[post] += 1;
    }
    Connectome {
        neurons,
        edges,
        out_offsets,
        in_offsets,
        incoming,
        manifest: serde_json::json!({}),
    }
}

fn config() -> Config {
    Config {
        rate_hz: 0.0,
        duration_ms: 100.0,
        threads: 1,
        ..Config::default()
    }
}

#[test]
fn resting_neuron_stays_exactly_at_rest() {
    let graph = graph(1, &[]);
    let mut sim = Simulation::new(&graph, config(), &[], &[], &[]).unwrap();
    sim.run().unwrap();
    assert_eq!(sim.state(0).v_mv, V_REST_MV);
    assert_eq!(sim.state(0).g_mv, 0.0);
    assert_eq!(sim.spike_counts(), [0]);
}

#[test]
fn poisson_driven_neuron_fires_and_trials_change_stream() {
    let graph = graph(1, &[]);
    let cfg = Config {
        rate_hz: 150.0,
        duration_ms: 1000.0,
        ..config()
    };
    let mut sim = Simulation::new(&graph, cfg.clone(), &[0], &[], &[0]).unwrap();
    sim.run().unwrap();
    assert!(sim.spike_counts()[0] > 80 && sim.spike_counts()[0] < 220);
    assert_eq!(sim.rates_hz()[0], sim.spike_counts()[0] as f64);
    let mut again = Simulation::new(&graph, cfg.clone(), &[0], &[], &[0]).unwrap();
    again.run().unwrap();
    assert_eq!(sim.raster(), again.raster());
    let mut other = Simulation::new(&graph, Config { trial: 1, ..cfg }, &[0], &[], &[0]).unwrap();
    other.run().unwrap();
    assert_ne!(sim.raster(), other.raster());
}

#[test]
fn chain_delay_and_analytic_psp_peak() {
    for synapses in [1, 10, 100] {
        let graph = graph(2, &[(0, 1, synapses, 1)]);
        let mut sim = Simulation::new(&graph, config(), &[], &[], &[0, 1]).unwrap();
        sim.set_initial_state(0, -40.0, 0.0).unwrap();
        let weight = synapses as f64 * WEIGHT_MV;
        let response = |t: f64| {
            weight * SYNAPSE_TAU_MS / (MEMBRANE_TAU_MS - SYNAPSE_TAU_MS)
                * ((-t / MEMBRANE_TAU_MS).exp() - (-t / SYNAPSE_TAU_MS).exp())
        };
        let mut observed_peak = 0.0f64;
        let mut analytic_sampled_peak = 0.0f64;
        for tick in 0..400 {
            sim.step();
            let state = sim.state(1);
            if tick < DELAY_STEPS {
                assert_eq!(state.g_mv, 0.0);
                assert_eq!(state.v_mv, V_REST_MV);
            } else {
                let elapsed = (tick - DELAY_STEPS) as f64 * DT_MS;
                assert!((state.g_mv - weight * (-elapsed / SYNAPSE_TAU_MS).exp()).abs() < 1e-11);
                let expected = response(elapsed);
                assert!((state.v_mv - V_REST_MV - expected).abs() < 1e-11);
                observed_peak = observed_peak.max(state.v_mv - V_REST_MV);
                analytic_sampled_peak = analytic_sampled_peak.max(expected);
            }
        }
        assert_eq!(sim.raster()[0].time_ms, 0.0);
        assert_eq!(sim.raster().len(), 1);
        assert!((observed_peak - analytic_sampled_peak).abs() < 1e-6);
        if synapses == 1 {
            let peak_t = (MEMBRANE_TAU_MS / SYNAPSE_TAU_MS).ln() / (1.0 / SYNAPSE_TAU_MS - 1.0 / MEMBRANE_TAU_MS);
            assert!((observed_peak - response(peak_t)).abs() < 1e-6);
        }
    }
}

#[test]
fn refractory_freezes_and_rejects_inputs_until_tick_22() {
    let graph = graph(2, &[(0, 1, 100, 1)]);
    let mut sim = Simulation::new(&graph, config(), &[], &[], &[0, 1]).unwrap();
    sim.set_initial_state(0, -40.0, 2.0).unwrap();
    sim.set_initial_state(1, -40.0, 3.0).unwrap();
    let input = [InputEvent {
        neuron: 1,
        v_mv: 1.0,
        g_mv: 2.0,
    }];
    for _tick in 0..REFRACTORY_STEPS {
        sim.step_with_events(&input).unwrap();
        assert_eq!(sim.state(1).v_mv, V_REST_MV);
        assert_eq!(sim.state(1).g_mv, 0.0);
        assert!(!sim.state(1).not_refractory);
    }
    sim.step_with_events(&input).unwrap();
    assert_eq!(sim.state(1).v_mv, V_REST_MV + 1.0);
    assert_eq!(sim.state(1).g_mv, 2.0);
    assert!(sim.state(1).not_refractory);
    assert_eq!(sim.spike_counts(), [1, 1]);
}

#[test]
fn poisson_input_is_after_threshold_and_spike_tick_input_is_discarded() {
    let graph = graph(1, &[]);
    let mut sim = Simulation::new(
        &graph,
        Config {
            rate_hz: 10000.0,
            duration_ms: 1.0,
            ..config()
        },
        &[0],
        &[],
        &[0],
    )
    .unwrap();
    sim.run().unwrap();
    assert_eq!(sim.raster().iter().map(|s| s.step).collect::<Vec<_>>(), [1, 3, 5, 7, 9]);
}

#[test]
fn silence_zeroes_outgoing_and_inhibition_has_negative_response() {
    let graph = graph(3, &[(0, 1, 10, 1), (0, 2, 10, -1)]);
    let mut sim = Simulation::new(&graph, config(), &[], &[], &[]).unwrap();
    sim.set_initial_state(0, -40.0, 0.0).unwrap();
    sim.run().unwrap();
    assert!(sim.state(1).v_mv > V_REST_MV);
    assert!(sim.state(2).v_mv < V_REST_MV);
    let mut silent = Simulation::new(&graph, config(), &[], &[0], &[]).unwrap();
    silent.set_initial_state(0, -40.0, 0.0).unwrap();
    silent.run().unwrap();
    assert_eq!(silent.spike_counts()[0], 1);
    assert_eq!(silent.state(1).v_mv, V_REST_MV);
    assert_eq!(silent.state(2).g_mv, 0.0);
}

#[test]
fn results_are_bitwise_identical_across_thread_counts() {
    // Multiple update chunks, concurrent sources, mixed signs, and convergence.
    let n = 9000;
    let records: Vec<_> = (0..128)
        .flat_map(|i| {
            [
                (i, 5000, 10 + i as u32, if i % 3 == 0 { -1 } else { 1 }),
                (i, 8500, 12, 1),
            ]
        })
        .collect();
    let graph = graph(n, &records);
    let stimulated: Vec<_> = (0..128).collect();
    let raster: Vec<_> = (0..n).collect();
    let cfg = Config {
        rate_hz: 150.0,
        duration_ms: 30.0,
        ..config()
    };
    let mut one = Simulation::new(&graph, cfg.clone(), &stimulated, &[], &raster).unwrap();
    one.run().unwrap();
    let expected: Vec<_> = (0..n)
        .map(|i| (one.state(i).v_mv.to_bits(), one.state(i).g_mv.to_bits()))
        .collect();
    let expected_raster = one.raster().to_vec();
    drop(one); // keep the aggregate worker count within the 12-thread limit
    for threads in [2, 12] {
        let mut other = Simulation::new(&graph, Config { threads, ..cfg.clone() }, &stimulated, &[], &raster).unwrap();
        other.run().unwrap();
        assert_eq!(expected_raster, other.raster());
        assert_eq!(
            expected,
            (0..n)
                .map(|i| (other.state(i).v_mv.to_bits(), other.state(i).g_mv.to_bits()))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn invalid_simulation_inputs_are_rejected() {
    let graph = graph(1, &[]);
    for cfg in [
        Config {
            rate_hz: 10001.0,
            ..config()
        },
        Config {
            duration_ms: 0.15,
            ..config()
        },
        Config {
            rate_hz: f64::NAN,
            ..config()
        },
        Config {
            duration_ms: 0.0,
            ..config()
        },
        Config {
            duration_ms: 1e-12,
            ..config()
        },
        Config {
            threads: 257,
            ..config()
        },
    ] {
        assert!(Simulation::new(&graph, cfg, &[], &[], &[]).is_err());
    }
    assert!(Simulation::new(&graph, config(), &[1], &[], &[]).is_err());
}
