use fruitfly_fullbrain::tasks::*;
use serde_json::Value;
use std::path::{Path, PathBuf};

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/tasks.json")).unwrap()
}

fn fixture_sets(f: &Value) -> OldMbSets {
    OldMbSets {
        alpn: serde_json::from_value(f["sets"]["ALPN"].clone()).unwrap(),
        kc: serde_json::from_value(f["sets"]["KC"].clone()).unwrap(),
        mbon: serde_json::from_value(f["sets"]["MBON"].clone()).unwrap(),
        alpn_type: serde_json::from_value(f["alpn_type"].clone()).unwrap(),
        alpn_order: serde_json::from_value(f["alpn_order"].clone()).unwrap(),
    }
}

fn hash_bytes(bytes: impl IntoIterator<Item = u8>) -> String {
    let mut hash = 14695981039346656037u64;
    for byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(1099511628211);
    }
    format!("{hash:016x}")
}

fn check_f32(a: &[f32], spec: &Value) {
    assert_eq!(
        a.len(),
        spec["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .product::<usize>()
    );
    for (index, value) in spec["sample_indices"]
        .as_array()
        .unwrap()
        .iter()
        .zip(spec["samples"].as_array().unwrap())
    {
        let i = index.as_u64().unwrap() as usize;
        assert_eq!(u64::from(a[i].to_bits()), value.as_u64().unwrap(), "sample {i}");
    }
    assert_eq!(
        hash_bytes(a.iter().flat_map(|v| v.to_le_bytes())),
        spec["fnv1a"].as_str().unwrap()
    );
}

fn check_i64(a: &[i64], spec: &Value) {
    assert_eq!(
        a.len(),
        spec["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .product::<usize>()
    );
    assert_eq!(
        hash_bytes(a.iter().flat_map(|v| v.to_le_bytes())),
        spec["fnv1a"].as_str().unwrap()
    );
}

#[test]
fn complete_symbolic_battery_and_holdout_masks() {
    let f = fixture();
    let expected = include_bytes!("fixtures/symbolic_labels.bin");
    assert_eq!(RT8.len(), 256);
    assert_eq!(expected.len(), 256 * SYMBOLIC_TASKS.len() * 8);
    let mut offset = 0;
    for p in 0..=255 {
        for task in SYMBOLIC_TASKS {
            let value = i64::from_le_bytes(expected[offset..offset + 8].try_into().unwrap());
            assert_eq!(label(task, p), value, "{task}, pattern {p}");
            offset += 8;
        }
    }
    for task in TASKS_P1 {
        let expected: Vec<bool> = serde_json::from_value(f["holdouts"][task].clone()).unwrap();
        assert_eq!(ho_mask(task).unwrap().as_slice(), expected);
    }
}

#[test]
fn symbolic_seed7_complete_arrays() {
    let f = fixture();
    let sets = fixture_sets(&f);
    let (rail, load) = rails(&sets.alpn_type, &sets.alpn_order).unwrap();
    assert_eq!(rail, serde_json::from_value::<Vec<usize>>(f["rail"].clone()).unwrap());
    assert_eq!(
        load.as_slice(),
        serde_json::from_value::<Vec<usize>>(f["load"].clone()).unwrap()
    );
    let d = symbolic_data(&sets, &SymbolicConfig::default()).unwrap();
    assert_eq!((d.n_samples(), d.n_in, d.n_heads), (7168, 685, 5));
    assert_eq!(d.n_classes, [2, 2, 8, 8, 2]);
    assert_eq!(d.split("train"), Some(0..4096));
    assert_eq!(d.split("val"), Some(4096..5120));
    assert_eq!(d.split("test"), Some(5120..7168));
    check_f32(&d.x, &f["symbolic"]["X"]);
    check_f32(&d.drive, &f["symbolic"]["drive"]);
    check_i64(&d.y, &f["symbolic"]["Y"]);
    check_i64(
        &d.p.iter().map(|&v| i64::from(v)).collect::<Vec<_>>(),
        &f["symbolic"]["P"],
    );
    assert_eq!(
        hash_bytes(d.ho.iter().copied().map(u8::from)),
        f["symbolic"]["HO"]["fnv1a"].as_str().unwrap()
    );
    let (training, evaluation) = holdout_labels(&d).unwrap();
    check_i64(&training, &f["symbolic"]["Y_train_holdout"]);
    check_i64(&evaluation, &f["symbolic"]["Y_eval_holdout"]);
}

#[test]
fn calculus_saved_dataset_complete_arrays() {
    let f = fixture();
    let c = build_dataset_default().unwrap();
    assert_eq!(c.metadata.len(), 6912);
    check_f32(&c.curves, &f["calculus"]["curves"]);
    check_i64(&c.targets, &f["calculus"]["targets"]);
    check_f32(&c.regression, &f["calculus"]["regression"]);
    for (name, start, end) in &c.splits {
        let range: Vec<usize> = serde_json::from_value(f["calculus"]["ranges"][name].clone()).unwrap();
        assert_eq!([*start, *end].as_slice(), range);
        assert_eq!(
            c.metadata[*start..*end].iter().filter(|m| m.jump).count(),
            (end - start) / 2
        );
    }
    let expected_y: Vec<_> = c
        .targets
        .chunks_exact(7)
        .flat_map(|row| row[..4].iter().copied())
        .collect();
    let d = calculus_from_dataset(&fixture_sets(&f), c).unwrap();
    assert_eq!(d.y, expected_y);
    assert_eq!(d.tasks, CALC_TASKS);
    assert_eq!(d.n_classes, [3, 3, 3, 3]);
    check_f32(&d.x, &f["calculus"]["X"]);
    assert!(d.x.chunks_exact(685).all(|row| row[660..].iter().all(|&v| v == 0.0)));
}

#[test]
fn analytic_derivatives_match_finite_differences() {
    let x = [-0.2, 0.0, 0.2];
    let eps = 1e-4;
    let xp = x.map(|v| v + eps);
    let xm = x.map(|v| v - eps);
    for kind in TRAIN_FAMILIES.into_iter().chain(OOD_FAMILIES).chain(COMPOSITIONS) {
        let a = base(kind, &x, 0.37, 0.71).unwrap();
        let p = base(kind, &xp, 0.37, 0.71).unwrap();
        let m = base(kind, &xm, 0.37, 0.71).unwrap();
        for j in 0..x.len() {
            let d = (p.value[j] - m.value[j]) / (2.0 * eps);
            let dd = (p.value[j] - 2.0 * a.value[j] + m.value[j]) / (eps * eps);
            assert!((d - a.derivative[j]).abs() < 1e-5, "{kind} derivative");
            assert!((dd - a.second_derivative[j]).abs() < 1e-4, "{kind} second derivative");
        }
    }
}

#[test]
fn old_mb_mapping_uses_tsv_row_order_and_legacy_suffixes() {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("ffb-w2-mapping-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let meta = dir.join("neurons.tsv");
    std::fs::write(&meta, "root_id\tidx\n700\t2\n800\t0\n900\t1\n").unwrap();
    std::fs::write(
        dir.join("neurons.csv"),
        "class,index,flywire_root_id,cell_type_id,cell_type\nalpn,0,900,7,PN\nmbon,0,700,8,MBON,a\nkc,0,800,9,KC\n",
    )
    .unwrap();
    std::fs::write(
        dir.join("alpn_type_order_seed11.csv"),
        "cell_type_id,cell_type\n7,PN,a\n",
    )
    .unwrap();
    let sets = old_mb_sets(&meta, &dir).unwrap();
    assert_eq!(sets.alpn, [2]);
    assert_eq!(sets.kc, [1]);
    assert_eq!(sets.mbon, [0]);
    assert_eq!(sets.alpn_type, [7]);
    assert_eq!(sets.alpn_order, [7]);
    std::fs::write(&meta, "root_id\n700\n800\n").unwrap();
    assert!(old_mb_sets(&meta, &dir).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn fullbrain_old_mb_mapping_if_available() {
    let Some(data) = std::env::var_os("FFB_DATA") else {
        eprintln!("FFB_DATA is unset; skipping full-brain neuron mapping");
        return;
    };
    let data = PathBuf::from(data);
    let meta = if data.is_file() { data } else { data.join("neurons.tsv") };
    let old = std::env::var_os("FFB_OLD_MB")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/flywire_mb_v783"));
    let actual = old_mb_sets(&meta, &old).unwrap();
    let expected = fixture_sets(&fixture());
    assert_eq!(actual.alpn, expected.alpn);
    assert_eq!(actual.kc, expected.kc);
    assert_eq!(actual.mbon, expected.mbon);
    assert_eq!(actual.alpn_type, expected.alpn_type);
    assert_eq!(actual.alpn_order, expected.alpn_order);
}
