use fruitfly_fullbrain::nprng::{seed_sequence, NpRng};
use serde_json::Value;

fn hash_words(words: &[u64]) -> String {
    let mut hash = 14695981039346656037u64;
    for byte in words.iter().flat_map(|v| v.to_le_bytes()) {
        hash = (hash ^ u64::from(byte)).wrapping_mul(1099511628211);
    }
    format!("{hash:016x}")
}

#[test]
fn numpy_reference_streams() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/nprng.json")).unwrap();
    for record in fixture["records"].as_array().unwrap() {
        let seed = record["seed"].as_u64().unwrap();
        let expected: Vec<u32> = serde_json::from_value(record["seed_sequence"].clone()).unwrap();
        assert_eq!(seed_sequence(seed, 16), expected, "seed {seed}");
        let mut rng = NpRng::new(seed);
        for op in record["ops"].as_array().unwrap() {
            let n = op["n"].as_u64().unwrap() as usize;
            let kind = op["kind"].as_str().unwrap();
            let actual: Vec<u64> = match kind {
                "raw" => (0..n).map(|_| rng.next_u64()).collect(),
                "u32" => (0..n).map(|_| u64::from(rng.next_u32())).collect(),
                "random" => (0..n).map(|_| rng.random().to_bits()).collect(),
                "standard_normal" => (0..n).map(|_| rng.standard_normal().to_bits()).collect(),
                "uniform" => (0..n)
                    .map(|_| {
                        rng.uniform(op["lo"].as_f64().unwrap(), op["hi"].as_f64().unwrap())
                            .to_bits()
                    })
                    .collect(),
                "normal" => (0..n)
                    .map(|_| {
                        rng.normal(op["loc"].as_f64().unwrap(), op["scale"].as_f64().unwrap())
                            .to_bits()
                    })
                    .collect(),
                "ints" => rng
                    .integers(op["lo"].as_i64().unwrap(), op["hi"].as_i64().unwrap(), n)
                    .into_iter()
                    .map(|v| v as u64)
                    .collect(),
                "choice" => (0..n).map(|_| rng.choice(&[-1i64, 1]) as u64).collect(),
                "permutation" => rng.permutation(n).into_iter().map(|v| v as u64).collect(),
                "perm_array" => rng.permutation_of(&(0..n).map(|v| (v % 2) as u64).collect::<Vec<_>>()),
                "sample" => rng
                    .choice_indices_with_shuffle(
                        op["population"].as_u64().unwrap() as usize,
                        op["k"].as_u64().unwrap() as usize,
                        op["shuffle"].as_bool().unwrap(),
                    )
                    .into_iter()
                    .map(|v| v as u64)
                    .collect(),
                _ => panic!("unknown fixture operation {kind}"),
            };
            let context = format!("seed={seed}, operation={kind}, n={n}, population={}", op["population"]);
            if let Some(expected_hash) = op["fnv1a"].as_str() {
                assert_eq!(hash_words(&actual), expected_hash, "{context}");
            } else {
                let expected: Vec<u64> = serde_json::from_value(op["bits"].clone()).unwrap();
                assert_eq!(actual, expected, "{context}");
            }
        }
    }
}
