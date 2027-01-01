use fruitfly_fullbrain::battery::{stimuli, variant_brain, Variant};
use fruitfly_fullbrain::battery_readout::{compact_zero_columns, gemm, permutation, train, Samples};
use fruitfly_fullbrain::connectome::Connectome;
use fruitfly_fullbrain::decoder_rng::Mt19937;
use fruitfly_fullbrain::rate::{P1Brain, Sets, TAU_S, W_SYN};
use fruitfly_fullbrain::readout::ReadoutCfg;
use fruitfly_fullbrain::tasks::OldMbSets;
use std::path::Path;

fn sets() -> Sets {
    Sets {
        alpn: vec![0],
        kc: vec![1, 2],
        mbon: vec![3],
        dn: vec![3],
        central: vec![1, 2],
    }
}
fn edges(brain: &P1Brain) -> Vec<(usize, usize, f32)> {
    let csr = brain.csr().0;
    (0..brain.n)
        .flat_map(|post| {
            (csr.offsets[post]..csr.offsets[post + 1]).map(move |k| (csr.cols[k] as usize, post, csr.vals[k]))
        })
        .collect()
}

#[test]
fn variants_on_tiny_fixture() {
    let con = Connectome::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")).unwrap();
    let (full, fi) = variant_brain(&con, sets(), Variant::Full, 1.0, 0).unwrap();
    assert_eq!(fi.edges, 5);
    assert_eq!(fi.coalesced_edges, 5);
    assert_eq!(fi.self_loops, 1);
    assert_eq!(fi.inh_syn_frac, (3.0f32 / 20.0) as f64);
    assert_eq!(full.n_plastic(), 0);
    let (mb, mi) = variant_brain(&con, sets(), Variant::MbOnly, 1.0, 0).unwrap();
    assert_eq!(mi.edges, 2);
    assert_eq!(
        edges(&mb).iter().map(|e| (e.0, e.1)).collect::<Vec<_>>(),
        [(0, 1), (2, 3)]
    );
    let (shuffle, si) = variant_brain(&con, sets(), Variant::ShuffleDeg, 1.0, 0).unwrap();
    // default_rng(0).permutation(5) = [2,4,3,0,1]; targets become [1,4,3,1,2].
    assert_eq!(
        edges(&shuffle).iter().map(|e| (e.0, e.1)).collect::<Vec<_>>(),
        [(0, 1), (2, 1), (4, 2), (2, 3), (1, 4)]
    );
    assert_eq!(si.edges, 5);
    assert_eq!(si.inh_syn_frac, fi.inh_syn_frac);
    let (signs, _) = variant_brain(&con, sets(), Variant::SignShuffle, 1.0, 0).unwrap();
    // With-out-edge neurons [0,1,2,4], permutation [2,0,1,3]. Pre=2 and pre=4 are inhibitory.
    assert!(edges(&signs).iter().all(|e| (e.2 < 0.0) == matches!(e.0, 2 | 4)));
}

#[test]
fn duplicates_are_summed_after_weight_conversion_and_loops_remain() {
    let weight = |count: f32| count * W_SYN * 1.3 * TAU_S;
    let b = P1Brain::from_frozen_edges(
        6,
        sets(),
        1.3,
        vec![
            (2, 3, weight(3.0)),
            (0, 0, weight(1.0)),
            (2, 3, weight(5.0)),
            (1, 3, -weight(7.0)),
        ],
    )
    .unwrap();
    assert_eq!(
        edges(&b),
        [
            (0, 0, weight(1.0)),
            (1, 3, -weight(7.0)),
            (2, 3, weight(3.0) + weight(5.0))
        ]
    );
    assert_eq!(b.n_plastic(), 0);
}

#[test]
fn stimulus_reference_bits() {
    let mb = OldMbSets {
        alpn: (0..16).collect(),
        kc: vec![],
        mbon: vec![],
        alpn_type: (0..16).collect(),
        alpn_order: (0..16).collect(),
    };
    let s = stimuli(&mb, 8, 4).unwrap();
    assert_eq!(s.patterns, [241, 160, 175, 229, 148, 198, 213, 57, 14, 76, 72, 223]);
    assert_eq!(s.rail_load, [1; 16]);
    let reference: Vec<f32> = include_bytes!("fixtures/battery_stimuli.f32")
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(s.drive, reference);
    assert_eq!(s.rates, reference.iter().map(|v| 150.0 * v).collect::<Vec<_>>());
    assert_eq!(s.labels.len(), 12 * 31);
}

#[test]
fn dense_gemm_all_transpose_combinations() {
    let (m, k, n) = (37, 19, 23);
    let av: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.1).sin()).collect();
    let bv: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.2).cos()).collect();
    let expected: Vec<f32> = (0..m)
        .flat_map(|i| {
            (0..n).map({
                let av = &av;
                let bv = &bv;
                move |j| (0..k).map(|s| av[i * k + s] * bv[s * n + j]).sum::<f32>()
            })
        })
        .collect();
    for at in [false, true] {
        for bt in [false, true] {
            let a: Vec<f32> = if at {
                (0..k)
                    .flat_map(|s| {
                        (0..m).map({
                            let av = &av;
                            move |i| av[i * k + s]
                        })
                    })
                    .collect()
            } else {
                av.clone()
            };
            let b: Vec<f32> = if bt {
                (0..n)
                    .flat_map(|j| {
                        (0..k).map({
                            let bv = &bv;
                            move |s| bv[s * n + j]
                        })
                    })
                    .collect()
            } else {
                bv.clone()
            };
            let got = gemm(m, k, n, &a, at, &b, bt);
            assert!(got.iter().zip(&expected).all(|(x, y)| (x - y).abs() < 3e-5));
        }
    }
}

#[test]
fn randperm_reference_and_continuing_generator() {
    let mut rng = Mt19937::new(0);
    assert_eq!(
        permutation(&mut rng, 20),
        [4, 5, 13, 19, 7, 14, 3, 6, 9, 17, 11, 2, 16, 18, 10, 12, 15, 8, 1, 0]
    );
    let mut rng = Mt19937::new(0);
    assert_eq!(
        &permutation(&mut rng, 25600)[..8],
        [16044, 18106, 6131, 22743, 18335, 13019, 16855, 3398]
    );
    assert_ne!(permutation(&mut rng, 20), permutation(&mut Mt19937::new(0), 20));
}

#[test]
fn masked_multihead_training_and_zero_compaction() {
    let n = 512;
    let f = 4;
    let h = 2;
    let mut x = vec![0.; n * f];
    let mut y = vec![0; n * h];
    for i in 0..n {
        x[i * f] = (i % 2) as f32;
        x[i * f + 1] = ((i / 2) % 3) as f32;
        y[i * h] = (i % 2) as i64;
        y[i * h + 1] = if i % 7 == 0 { -1 } else { ((i / 2) % 3) as i64 };
    }
    let (compact, d) = compact_zero_columns(&x, f);
    assert_eq!(d, 2);
    let rows: Vec<_> = (0..n).collect();
    let heads = [0, 1];
    let s = Samples {
        features: &compact,
        dim: d,
        reference_dim: f,
        labels: &y,
        heads: h,
        rows: &rows,
        selected_heads: &heads,
    };
    let r = train(
        &s,
        &s,
        &[2, 3],
        &ReadoutCfg {
            epochs: 40,
            bs: 128,
            lr: 0.03,
            ..Default::default()
        },
    );
    assert!(r.final_val[0] > 0.99 && r.final_val[1] > 0.99, "{:?}", r.final_val);
    let zero = vec![0.; n * f];
    let (compact, d) = compact_zero_columns(&zero, f);
    assert_eq!(d, 1);
    assert_eq!(compact.len(), n);
}

#[test]
fn multihead_final_epoch_reference() {
    let x: Vec<f32> = include_bytes!("fixtures/battery_readout_x.f32")
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let y: Vec<i64> = include_bytes!("fixtures/battery_readout_y.i64")
        .chunks_exact(8)
        .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let tr: Vec<_> = (0..75).collect();
    let va: Vec<_> = (75..100).collect();
    let base = Samples {
        features: &x,
        dim: 5,
        reference_dim: 5,
        labels: &y,
        heads: 2,
        rows: &[],
        selected_heads: &[],
    };
    let r = train(
        &base.select(&tr, &[0, 1]),
        &base.select(&va, &[0, 1]),
        &[3, 2],
        &ReadoutCfg {
            epochs: 10,
            bs: 16,
            seed: 0,
            ..Default::default()
        },
    );
    assert_eq!(r.best_val, [0.36000001430511475, 0.5]);
    assert_eq!(r.final_val, [0.3199999928474426, 0.5]);
    assert_eq!(r.final_train, [0.36000001430511475, 0.46666666865348816]);
}

#[test]
fn moment_reduction_matches_cuda_fixtures() {
    let x: Vec<f32> = include_bytes!("fixtures/battery_moments.f32")
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let cases: serde_json::Value = serde_json::from_str(include_str!("fixtures/battery_moments.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let n = case["rows"].as_u64().unwrap() as usize;
        let f = case["dim"].as_u64().unwrap() as usize;
        let rows: Vec<_> = (0..n).collect();
        let s = Samples {
            features: &x,
            dim: 4,
            reference_dim: f,
            labels: &[],
            heads: 0,
            rows: &rows,
            selected_heads: &[],
        };
        let (sum, squares) = fruitfly_fullbrain::battery_readout::moments(&s, &rows);
        for (name, actual) in [("sum_bits", sum), ("squares_bits", squares)] {
            let expected: Vec<u32> = case[name]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected,
                "rows={n},dim={f},field={name}"
            );
        }
    }
}
