#![cfg(feature = "convert")]

use fruitfly_fullbrain::convert::run_convert;
use parquet::basic::{BrotliLevel, Compression};
use parquet::data_type::Int64Type;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use parquet::schema::parser::parse_message_type;
use std::fs::{self, File};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let directory = std::env::temp_dir().join(format!(
            "ffb-convert-{}-{}",
            std::process::id(),
            NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&directory).unwrap();
        fs::create_dir(directory.join("shiu_model")).unwrap();
        fs::create_dir(directory.join("flywire_annotations")).unwrap();
        fs::write(
            directory.join("shiu_model/Completeness_783.csv"),
            ",Completed\n303,True\n101,True\n202,False\n404,True\n",
        )
        .unwrap();
        // Includes a duplicate, a quoted tab and quote, a literal NA, and a root
        // outside the completeness table. The root order deliberately differs.
        fs::write(
            directory.join("flywire_annotations/Supplemental_file1_neuron_annotations.tsv"),
            concat!(
                "root_id\tsuper_class\tcell_class\tcell_sub_class\tcell_type\tside\tflow\tnerve\ttop_nt\ttop_nt_conf\tpos_x\tpos_y\tpos_z\n",
                "101\tcentral\t\t\t\"T\"\"A\tB\"\tleft\tintrinsic\t\tacetylcholine\t0.5909854708121929\t5142\t2.5\t0\n",
                "303\toptic\tvisual\t\tT5c\tright\tintrinsic\t\tGABA\t0.5\t1.0\t-0.0\t3e0\n",
                "101\tdescending\tWRONG\t\tWRONG\t\t\t\t\t0.1\t9\t9\t9\n",
                "202\tNA\tNULL\tNone\t\t\t\t\t\tNaN\t\t\t\n",
                "202\tcentral\tWRONG\t\tWRONG\t\t\t\t\t0.7\t1\t2\t3\n",
                "999\tmotor\t\t\t\t\t\t\t\t1\t1\t2\t3\n",
            ),
        )
        .unwrap();
        Self(directory)
    }

    fn parquet(&self, rows: &[[i64; 6]], null_at: Option<(usize, usize)>) {
        let schema = parse_message_type(
            "message schema {
                OPTIONAL INT64 Presynaptic_ID;
                OPTIONAL INT64 Postsynaptic_ID;
                OPTIONAL INT64 Presynaptic_Index;
                OPTIONAL INT64 Postsynaptic_Index;
                OPTIONAL INT64 Connectivity;
                OPTIONAL INT64 Excitatory;
            }",
        )
        .unwrap();
        let properties = WriterProperties::builder()
            .set_compression(Compression::BROTLI(BrotliLevel::default()))
            .build();
        let mut writer = SerializedFileWriter::new(
            File::create(self.0.join("shiu_model/Connectivity_783.parquet")).unwrap(),
            Arc::new(schema),
            Arc::new(properties),
        )
        .unwrap();
        for (group_index, group_rows) in rows.chunks(2).enumerate() {
            let mut group = writer.next_row_group().unwrap();
            for column in 0..6 {
                let definitions: Vec<i16> = (0..group_rows.len())
                    .map(|row| i16::from(null_at != Some((2 * group_index + row, column))))
                    .collect();
                let values: Vec<i64> = group_rows
                    .iter()
                    .zip(&definitions)
                    .filter_map(|(row, &present)| (present == 1).then_some(row[column]))
                    .collect();
                let mut field = group.next_column().unwrap().unwrap();
                field
                    .typed::<Int64Type>()
                    .write_batch(&values, Some(&definitions), None)
                    .unwrap();
                field.close().unwrap();
            }
            group.close().unwrap();
        }
        writer.close().unwrap();
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const ROWS: [[i64; 6]; 5] = [
    [202, 303, 2, 0, 7, -1],
    [303, 202, 0, 2, 3, 1],
    [303, 101, 0, 1, 5, 1],
    [202, 303, 2, 0, 11, -1],
    [101, 404, 1, 3, 2, -1],
];

#[test]
fn stable_sort_signs_join_and_exact_bytes() {
    let fixture = Fixture::new();
    fixture.parquet(&ROWS, None);
    let out = fixture.0.join("out");
    let manifest = run_convert(&fixture.0, &out).unwrap();
    let expected_neurons = concat!(
        "idx\troot_id\tsuper_class\tcell_class\tcell_sub_class\tcell_type\tside\tflow\tnerve\ttop_nt\ttop_nt_conf\tpos_x\tpos_y\tpos_z\tin_shiu\n",
        "0\t303\toptic\tvisual\t\tT5c\tright\tintrinsic\t\tGABA\t0.5\t1.0\t-0.0\t3.0\t1\n",
        "1\t101\tcentral\t\t\t\"T\"\"A\tB\"\tleft\tintrinsic\t\tacetylcholine\t0.5909854708121929\t5142.0\t2.5\t0.0\t1\n",
        "2\t202\t\t\t\t\t\t\t\t\t\t\t\t\t1\n",
        "3\t404\t\t\t\t\t\t\t\t\t\t\t\t\t1\n",
    );
    assert_eq!(fs::read(out.join("neurons.tsv")).unwrap(), expected_neurons.as_bytes());
    let mut expected_edges = b"FFEDGE01".to_vec();
    expected_edges.extend(4_u64.to_le_bytes());
    expected_edges.extend(5_u64.to_le_bytes());
    for row in [
        [0_i32, 1, 5, 1],
        [0, 2, 3, 1],
        [1, 3, 2, -1],
        [2, 0, 7, -1],
        [2, 0, 11, -1],
    ] {
        for value in row {
            expected_edges.extend(value.to_le_bytes());
        }
    }
    assert_eq!(fs::read(out.join("edges.bin")).unwrap(), expected_edges);
    assert_eq!((manifest.n, manifest.e), (4, 5));
    assert_eq!(manifest.total_synapses, 28);
    assert_eq!(manifest.duplicate_pairs, 1);
    assert_eq!(manifest.inhibitory_presyn_neurons, 2);
    assert_eq!(manifest.inhibitory_synapse_fraction, 20.0 / 28.0);
    assert_eq!(manifest.neurons_with_annotation, 2);
    assert_eq!(
        manifest.super_class_counts,
        [("NA".into(), 2), ("optic".into(), 1), ("central".into(), 1)]
    );
    for (name, bytes) in [
        ("neurons.tsv", expected_neurons.as_bytes()),
        ("edges.bin", expected_edges.as_slice()),
    ] {
        assert_eq!(manifest.md5[name], format!("{:x}", md5::compute(bytes)));
    }
    let json: serde_json::Value = serde_json::from_slice(&fs::read(out.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(json["super_class_counts"]["NA"], 2);
    assert_eq!(json["N"], 4);
    assert!(json["md5"].get("edges.npz").is_none());
    assert!(!out.join("edges.npz").exists());
}

#[test]
fn rejects_inconsistent_signs_across_row_groups() {
    let fixture = Fixture::new();
    let mut rows = ROWS;
    rows[3][5] = 1;
    fixture.parquet(&rows, None);
    let out = fixture.0.join("out");
    let error = run_convert(&fixture.0, &out).unwrap_err();
    assert!(error.to_string().contains("sign not presynaptic-constant"));
    assert!(!out.exists());
}

#[test]
fn rejects_invalid_signs_indices_ids_counts_and_nulls() {
    let fixture = Fixture::new();
    for (column, value, expected) in [
        (5, 0, "edge sign must be -1 or 1"),
        (0, 999, "presynaptic index/ID mismatch"),
        (1, 999, "postsynaptic index/ID mismatch"),
        (2, 4, "presynaptic index/ID mismatch"),
        (3, 4, "postsynaptic index/ID mismatch"),
        (2, -1, "invalid presynaptic index"),
        (4, -1, "invalid synapse count"),
    ] {
        let mut rows = ROWS;
        rows[0][column] = value;
        fixture.parquet(&rows, None);
        let error = run_convert(&fixture.0, &fixture.0.join("out")).unwrap_err();
        assert!(error.to_string().contains(expected), "{error:#}");
    }
    fixture.parquet(&ROWS, Some((0, 4)));
    let error = run_convert(&fixture.0, &fixture.0.join("out")).unwrap_err();
    assert!(error.to_string().contains("null or missing values"));
}

#[test]
fn convert_subcommand() {
    let fixture = Fixture::new();
    fixture.parquet(&ROWS, None);
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_ffb"))
        .args(["--threads", "1", "convert", "--raw"])
        .arg(&fixture.0)
        .arg("--out")
        .arg(fixture.0.join("out"))
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let manifest: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(manifest["N"], 4);
    assert_eq!(manifest["E"], 5);
}
