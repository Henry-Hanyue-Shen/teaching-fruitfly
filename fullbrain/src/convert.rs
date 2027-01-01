//! Rebuild the indexed FlyWire v783 tables from the pinned public releases.

use anyhow::{bail, ensure, Context, Result};
use csv::{ReaderBuilder, StringRecord, Terminator, WriterBuilder};
use parquet::column::reader::ColumnReader;
use parquet::file::reader::{FileReader, RowGroupReader, SerializedFileReader};
use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

const ANNOTATION_COLUMNS: [&str; 12] = [
    "super_class",
    "cell_class",
    "cell_sub_class",
    "cell_type",
    "side",
    "flow",
    "nerve",
    "top_nt",
    "top_nt_conf",
    "pos_x",
    "pos_y",
    "pos_z",
];

/// Provenance and summary counts written to `manifest.json`.
#[derive(Debug, Serialize)]
pub struct Manifest {
    pub source: Sources,
    #[serde(rename = "N")]
    pub n: usize,
    #[serde(rename = "E")]
    pub e: usize,
    pub total_synapses: u64,
    pub duplicate_pairs: usize,
    pub inhibitory_presyn_neurons: usize,
    pub inhibitory_synapse_fraction: f64,
    pub neurons_with_annotation: usize,
    #[serde(serialize_with = "serialize_counts")]
    pub super_class_counts: Vec<(String, usize)>,
    pub md5: BTreeMap<String, String>,
    pub seconds: f64,
}

#[derive(Debug, Serialize)]
pub struct Sources {
    pub connectivity: &'static str,
    pub annotations: &'static str,
    pub index_order: &'static str,
}

fn serialize_counts<S: Serializer>(counts: &[(String, usize)], serializer: S) -> Result<S::Ok, S::Error> {
    let mut map = serializer.serialize_map(Some(counts.len()))?;
    for (name, count) in counts {
        map.serialize_entry(name, count)?;
    }
    map.end()
}

#[derive(Clone, Copy)]
struct Edge {
    pre: u32,
    post: u32,
    count: u32,
    sign: i32,
}

/// Convert the pinned Shiu and annotation inputs beneath `raw` into `out`.
///
/// The completeness row order defines indices. Duplicate pairs remain distinct
/// and keep their original order within the stable `(pre, post)` sort. All edge
/// signs must be ±1 and constant for each presynaptic neuron. No synapse-count
/// threshold or neurotransmitter remapping is applied.
pub fn run_convert(raw: &Path, out: &Path) -> Result<Manifest> {
    let start = Instant::now();
    let roots = read_roots(&raw.join("shiu_model/Completeness_783.csv"))?;
    let (mut edges, signs) = read_edges(&raw.join("shiu_model/Connectivity_783.parquet"), &roots)?;
    edges.sort_by_key(|edge| (edge.pre, edge.post));
    let duplicate_pairs = edges
        .windows(2)
        .filter(|pair| (pair[0].pre, pair[0].post) == (pair[1].pre, pair[1].post))
        .count();
    let annotations = read_annotations(&raw.join("flywire_annotations/Supplemental_file1_neuron_annotations.tsv"))?;

    fs::create_dir_all(out).with_context(|| format!("create {}", out.display()))?;
    let (neurons_with_annotation, super_class_counts) = write_neurons(&out.join("neurons.tsv"), &roots, &annotations)?;
    write_edges(&out.join("edges.bin"), roots.len(), &edges)?;
    let total_synapses: u64 = edges.iter().map(|edge| u64::from(edge.count)).sum();
    let inhibitory_synapses: u64 = edges
        .iter()
        .filter(|edge| edge.sign < 0)
        .map(|edge| u64::from(edge.count))
        .sum();
    let mut checksums = BTreeMap::new();
    for name in ["neurons.tsv", "edges.bin"] {
        checksums.insert(name.to_owned(), md5_file(&out.join(name))?);
    }
    let manifest = Manifest {
        source: Sources {
            connectivity: "philshiu/Drosophila_brain_model@91bdd1e7 Connectivity_783.parquet (FlyWire v783, MIT code / CC-BY data)",
            annotations: "flyconnectome/flywire_annotations@a83b2776 Supplemental_file1 (Schlegel et al. 2024)",
            index_order: "Completeness_783.csv rows",
        },
        n: roots.len(),
        e: edges.len(),
        total_synapses,
        duplicate_pairs,
        inhibitory_presyn_neurons: signs.iter().filter(|&&sign| sign < 0).count(),
        inhibitory_synapse_fraction: inhibitory_synapses as f64 / total_synapses as f64,
        neurons_with_annotation,
        super_class_counts,
        md5: checksums,
        seconds: (start.elapsed().as_secs_f64() * 10.0).round() / 10.0,
    };
    let mut writer = BufWriter::new(File::create(out.join("manifest.json"))?);
    let mut serializer =
        serde_json::Serializer::with_formatter(&mut writer, serde_json::ser::PrettyFormatter::with_indent(b" "));
    manifest.serialize(&mut serializer)?;
    writer.flush()?;
    Ok(manifest)
}

fn read_roots(path: &Path) -> Result<Vec<i64>> {
    let mut reader = ReaderBuilder::new()
        .from_path(path)
        .with_context(|| format!("read {}", path.display()))?;
    let mut roots = Vec::new();
    for record in reader.records() {
        let record = record?;
        let root = record.get(0).context("missing completeness root ID")?;
        roots.push(root.parse().context("invalid completeness root ID")?);
    }
    ensure!(roots.len() <= u32::MAX as usize, "too many neurons for u32 indices");
    Ok(roots)
}

fn column_index(headers: &StringRecord, name: &str) -> Result<usize> {
    headers
        .iter()
        .position(|header| header == name)
        .with_context(|| format!("missing column {name}"))
}

fn read_edges(path: &Path, roots: &[i64]) -> Result<(Vec<Edge>, Vec<i32>)> {
    let reader = SerializedFileReader::new(File::open(path).with_context(|| format!("open {}", path.display()))?)?;
    let schema = reader.metadata().file_metadata().schema_descr();
    let names = [
        "Presynaptic_Index",
        "Postsynaptic_Index",
        "Connectivity",
        "Excitatory",
        "Presynaptic_ID",
        "Postsynaptic_ID",
    ];
    let mut indices = Vec::with_capacity(names.len());
    for name in names {
        let index = schema
            .columns()
            .iter()
            .position(|column| column.name() == name)
            .with_context(|| format!("missing parquet column {name}"))?;
        ensure!(
            schema.column(index).max_rep_level() == 0,
            "nested parquet column {name} is unsupported"
        );
        indices.push(index);
    }
    let total_rows = usize::try_from(reader.metadata().file_metadata().num_rows())?;
    let mut edges = Vec::with_capacity(total_rows);
    let mut signs = vec![0; roots.len()];
    for group_index in 0..reader.num_row_groups() {
        let group = reader.get_row_group(group_index)?;
        let rows = usize::try_from(group.metadata().num_rows())?;
        let columns = indices
            .iter()
            .zip(names)
            .map(|(&index, name)| read_integer_column(group.as_ref(), index, rows, name))
            .collect::<Result<Vec<_>>>()?;
        for (row, &pre) in columns[0].iter().enumerate() {
            let pre = u32::try_from(pre).context("invalid presynaptic index")?;
            let post = u32::try_from(columns[1][row]).context("invalid postsynaptic index")?;
            let count = u32::try_from(columns[2][row]).context("invalid synapse count")?;
            let sign = i32::try_from(columns[3][row]).context("invalid excitatory sign")?;
            ensure!(sign == -1 || sign == 1, "edge sign must be -1 or 1");
            ensure!(
                roots.get(pre as usize) == Some(&columns[4][row]),
                "presynaptic index/ID mismatch at edge {}",
                edges.len()
            );
            ensure!(
                roots.get(post as usize) == Some(&columns[5][row]),
                "postsynaptic index/ID mismatch at edge {}",
                edges.len()
            );
            let previous_sign = &mut signs[pre as usize];
            ensure!(
                *previous_sign == 0 || *previous_sign == sign,
                "sign not presynaptic-constant at neuron {pre}"
            );
            *previous_sign = sign;
            edges.push(Edge { pre, post, count, sign });
        }
    }
    ensure!(edges.len() == total_rows, "parquet row count mismatch");
    Ok((edges, signs))
}

fn read_integer_column(group: &dyn RowGroupReader, index: usize, rows: usize, name: &str) -> Result<Vec<i64>> {
    let ColumnReader::Int64ColumnReader(mut reader) = group.get_column_reader(index)? else {
        bail!("parquet column {name} must be INT64");
    };
    let mut values = Vec::with_capacity(rows);
    let mut definitions = Vec::new();
    let (records, count, _) = reader.read_records(rows, Some(&mut definitions), None, &mut values)?;
    ensure!(
        records == rows && count == rows,
        "null or missing values in parquet column {name}"
    );
    Ok(values)
}

type Annotations = HashMap<i64, [String; 12]>;

fn read_annotations(path: &Path) -> Result<Annotations> {
    let mut reader = ReaderBuilder::new()
        .delimiter(b'\t')
        .from_path(path)
        .with_context(|| format!("read {}", path.display()))?;
    let headers = reader.headers()?;
    let root_column = column_index(headers, "root_id")?;
    let columns = ANNOTATION_COLUMNS
        .iter()
        .map(|name| column_index(headers, name))
        .collect::<Result<Vec<_>>>()?;
    let mut annotations = HashMap::new();
    for record in reader.records() {
        let record = record?;
        let root = record[root_column].parse().context("invalid annotation root ID")?;
        if let std::collections::hash_map::Entry::Vacant(entry) = annotations.entry(root) {
            let mut fields = std::array::from_fn(|_| String::new());
            for (i, &column) in columns.iter().enumerate() {
                let value = &record[column];
                if !is_missing(value) {
                    fields[i] = if i >= 8 {
                        format_float(value)
                            .with_context(|| format!("invalid {} for root {root}", ANNOTATION_COLUMNS[i]))?
                    } else {
                        value.to_owned()
                    };
                }
            }
            entry.insert(fields);
        }
    }
    Ok(annotations)
}

// Default NA spellings in the reference tabular reader; whitespace is significant.
fn is_missing(value: &str) -> bool {
    matches!(
        value,
        "" | "#N/A"
            | "#N/A N/A"
            | "#NA"
            | "-1.#IND"
            | "-1.#QNAN"
            | "-NaN"
            | "-nan"
            | "1.#IND"
            | "1.#QNAN"
            | "<NA>"
            | "N/A"
            | "NA"
            | "NULL"
            | "NaN"
            | "None"
            | "n/a"
            | "nan"
            | "null"
    )
}

fn format_float(value: &str) -> Result<String> {
    let value: f64 = value.trim().parse()?;
    if value.is_nan() {
        return Ok(String::new());
    }
    // Ryū selects the shortest round-trip decimal with ties rounded to even,
    // including 0.69797515869140625 -> 0.6979751586914062. Integer floats keep .0.
    let mut buffer = ryu::Buffer::new();
    let text = buffer.format(value);
    if let Some((mantissa, exponent)) = text.split_once('e') {
        let exponent: i32 = exponent.parse()?;
        Ok(format!("{mantissa}e{exponent:+03}"))
    } else if value != 0.0 && value.abs() < 1e-4 {
        // The reference uses scientific notation below 1e-4; Ryū switches below
        // 1e-5. Reuse Ryū's digits so decimal tie-breaking stays unchanged.
        let sign = if value.is_sign_negative() { "-" } else { "" };
        let decimals = text
            .trim_start_matches('-')
            .strip_prefix("0.")
            .context("expected fractional decimal")?;
        let zeroes = decimals.bytes().take_while(|&byte| byte == b'0').count();
        let digits = &decimals[zeroes..];
        let exponent = -(zeroes as i32) - 1;
        let mantissa = if digits.len() == 1 {
            digits.to_owned()
        } else {
            format!("{}.{}", &digits[..1], &digits[1..])
        };
        Ok(format!("{sign}{mantissa}e{exponent:+03}"))
    } else {
        Ok(text.to_owned())
    }
}

type AnnotationSummary = (usize, Vec<(String, usize)>);

fn write_neurons(path: &Path, roots: &[i64], annotations: &Annotations) -> Result<AnnotationSummary> {
    let mut writer = WriterBuilder::new()
        .delimiter(b'\t')
        .terminator(Terminator::Any(b'\n'))
        .from_path(path)?;
    writer.write_record(
        ["idx", "root_id"]
            .into_iter()
            .chain(ANNOTATION_COLUMNS)
            .chain(["in_shiu"]),
    )?;
    let empty: [String; 12] = std::array::from_fn(|_| String::new());
    let mut annotated = 0;
    let mut counts: Vec<(String, usize)> = Vec::new();
    for (index, root) in roots.iter().enumerate() {
        let fields = annotations.get(root).unwrap_or(&empty);
        let class = if fields[0].is_empty() {
            "NA"
        } else {
            annotated += 1;
            &fields[0]
        };
        if let Some((_, count)) = counts.iter_mut().find(|(name, _)| name == class) {
            *count += 1;
        } else {
            counts.push((class.to_owned(), 1));
        }
        writer.write_record(
            [index.to_string(), root.to_string()]
                .iter()
                .map(String::as_str)
                .chain(fields.iter().map(String::as_str))
                .chain(["1"]),
        )?;
    }
    writer.flush()?;
    counts.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    Ok((annotated, counts))
}

fn write_edges(path: &Path, neurons: usize, edges: &[Edge]) -> Result<()> {
    let mut writer = BufWriter::with_capacity(1 << 20, File::create(path)?);
    writer.write_all(b"FFEDGE01")?;
    writer.write_all(&(neurons as u64).to_le_bytes())?;
    writer.write_all(&(edges.len() as u64).to_le_bytes())?;
    for edge in edges {
        writer.write_all(&edge.pre.to_le_bytes())?;
        writer.write_all(&edge.post.to_le_bytes())?;
        writer.write_all(&edge.count.to_le_bytes())?;
        writer.write_all(&edge.sign.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

fn md5_file(path: &Path) -> Result<String> {
    let mut reader = BufReader::new(File::open(path)?);
    let mut digest = md5::Context::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.consume(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

#[cfg(test)]
mod tests {
    use super::format_float;

    #[test]
    fn decimal_ties_integer_suffixes_and_exponent_boundaries() {
        for (input, expected) in [
            ("0.69797515869140625", "0.6979751586914062"),
            ("0.5909854708121929", "0.5909854708121929"),
            ("5142", "5142.0"),
            ("-0", "-0.0"),
            ("0.0001", "0.0001"),
            ("0.00001", "1e-05"),
            ("-0.0000199", "-1.99e-05"),
            ("1e-6", "1e-06"),
            ("1e15", "1000000000000000.0"),
            ("1e16", "1e+16"),
        ] {
            assert_eq!(format_float(input).unwrap(), expected);
        }
    }
}
