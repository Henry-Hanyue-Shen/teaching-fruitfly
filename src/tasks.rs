//! Logical / symbolic task battery over 8 explicit binary variables `b0..b7` (b0 = LSB).
//!
//! Every task is a deterministic function of the 8-bit pattern, so it is fully specified by its
//! truth table. Names are snake_case; `legacy` is the name used by the Python reference and in the
//! original result files (both are accepted on the command line).

use anyhow::{bail, Result};
use serde::Serialize;

/// Declared random truth tables (torch.Generator seed 99, `torch.randint(0, 2, (n,))`), exported
/// from the Python reference so both implementations train on identical labels.
const RANDOM_TABLE_8: &str = "1110100010110111101101010000001111011010001011011111000110001110\
101111111010100101010111100010010100010111111001111011010011001111011011011111110000010001001000\
011101100101000100000111001011101000011000111110001001101111101100100010001001110110111110011001";

/// Which bit patterns a task is defined on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PatternSet {
    /// All 256 patterns.
    All,
    /// The 100 patterns whose two nibbles are both decimal digits (a = bits0-3, b = bits4-7 <= 9).
    Digits,
}

impl PatternSet {
    pub fn patterns(self) -> Vec<u8> {
        (0..=255u8)
            .filter(|&p| match self {
                PatternSet::All => true,
                PatternSet::Digits => (p & 0xf) <= 9 && (p >> 4) <= 9,
            })
            .collect()
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Task {
    pub name: &'static str,
    pub legacy: &'static str,
    pub family: &'static str,
    pub n_classes: usize,
    pub patterns: PatternSet,
    pub description: &'static str,
}

macro_rules! task {
    ($n:expr, $l:expr, $f:expr, $c:expr, $p:ident, $d:expr) => {
        Task {
            name: $n,
            legacy: $l,
            family: $f,
            n_classes: $c,
            patterns: PatternSet::$p,
            description: $d,
        }
    };
}

/// The full battery, in reporting order.
pub fn all_tasks() -> Vec<Task> {
    vec![
        task!("copy_b0", "copy_b0", "boolean", 2, All, "b0"),
        task!("and2", "and2", "boolean", 2, All, "b0 AND b1"),
        task!("or2", "or2", "boolean", 2, All, "b0 OR b1"),
        task!("xor2", "xor2", "boolean", 2, All, "b0 XOR b1"),
        task!("xnor2", "xnor2", "boolean", 2, All, "NOT (b0 XOR b1)"),
        task!("parity3", "parity3", "parity", 2, All, "parity of b0..b2"),
        task!("parity4", "parity4", "parity", 2, All, "parity of b0..b3"),
        task!("parity5", "parity5", "parity", 2, All, "parity of b0..b4"),
        task!("parity8", "parity8", "parity", 2, All, "parity of b0..b7"),
        task!("majority5", "maj5", "boolean", 2, All, "at least 3 of b0..b4"),
        task!(
            "formula",
            "formula",
            "composition",
            2,
            All,
            "(b0 AND b1) OR (b2 XOR b3)"
        ),
        task!(
            "mux2to1",
            "mux",
            "composition",
            2,
            All,
            "b0 ? b2 : b1 (2:1 multiplexer)"
        ),
        task!(
            "random_table4",
            "rand4",
            "lookup",
            2,
            All,
            "declared random 4-input truth table"
        ),
        task!(
            "random_table8",
            "rand8",
            "lookup",
            2,
            All,
            "declared random 8-input truth table"
        ),
        task!(
            "decode3",
            "decode3",
            "symbol",
            8,
            All,
            "binary b0..b2 -> one-of-8 symbol"
        ),
        task!("add2x2", "add2x2", "arithmetic", 7, All, "(b0+2b1) + (b2+2b3), 0..6"),
        task!(
            "add3x3_mod8",
            "add3x3mod8",
            "arithmetic",
            8,
            All,
            "(a + b) mod 8, a = b0..b2, b = b3..b5"
        ),
        task!("greater3", "cmp3", "relation", 2, All, "a > b, a = b0..b2, b = b3..b5"),
        task!("equal3", "eq3", "relation", 2, All, "a == b, a = b0..b2, b = b3..b5"),
        task!(
            "listops1",
            "listops1",
            "listops",
            8,
            All,
            "op(b0..b1) in {MAX,MIN,SUM mod 8,ABSDIFF} of a=b2..b4, b=b5..b7"
        ),
        task!("listops1_max", "listops1_op0", "listops", 8, All, "MAX(a, b) only"),
        task!("listops1_min", "listops1_op1", "listops", 8, All, "MIN(a, b) only"),
        task!(
            "listops1_sum_mod8",
            "listops1_op2",
            "listops",
            8,
            All,
            "(a + b) mod 8 only"
        ),
        task!("listops1_absdiff", "listops1_op3", "listops", 8, All, "|a - b| only"),
        task!(
            "digits_left",
            "d_left_digit",
            "digits",
            10,
            Digits,
            "identity of digit a (bits0-3)"
        ),
        task!(
            "digits_xor_parity",
            "d_xor_parity",
            "digits",
            2,
            Digits,
            "odd(a) XOR odd(b)"
        ),
        task!("digits_and_odd", "d_and_odd", "digits", 2, Digits, "odd(a) AND odd(b)"),
        task!("digits_greater", "d_greater", "digits", 2, Digits, "a > b"),
        task!("digits_same", "d_same", "digits", 2, Digits, "a == b"),
        task!(
            "digits_sum_mod10",
            "d_sum_mod10",
            "digits",
            10,
            Digits,
            "(a + b) mod 10"
        ),
        task!("digits_sum", "d_sum19", "digits", 19, Digits, "a + b (19 classes)"),
    ]
}

/// Look up a task by its name or legacy name.
pub fn find(name: &str) -> Result<Task> {
    match all_tasks().into_iter().find(|t| t.name == name || t.legacy == name) {
        Some(t) => Ok(t),
        None => bail!("unknown task '{name}' (see `fruitfly tasks`)"),
    }
}

/// Parse a comma-separated task list (names, legacy names, or a named group such as `core`).
pub fn parse_list(spec: &str) -> Result<Vec<Task>> {
    let mut out = Vec::new();
    for s in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match s {
            "all" => out.extend(all_tasks()),
            "core" => out.extend(all_tasks().into_iter().filter(|t| t.patterns == PatternSet::All)),
            "digits" => out.extend(all_tasks().into_iter().filter(|t| t.patterns == PatternSet::Digits)),
            "controls" => out.extend(CONTROL_SUBSET.iter().map(|n| find(n).unwrap())),
            _ => out.push(find(s)?),
        }
    }
    Ok(out)
}

/// The 11-task subset used for every control condition in the reference battery.
pub const CONTROL_SUBSET: [&str; 11] = [
    "copy_b0",
    "and2",
    "xor2",
    "parity3",
    "parity5",
    "parity8",
    "majority5",
    "random_table8",
    "add3x3_mod8",
    "equal3",
    "listops1",
];

#[inline]
fn bit(p: u8, j: u32) -> u32 {
    ((p >> j) & 1) as u32
}

#[inline]
fn field(p: u8, lo: u32, width: u32) -> u32 {
    ((p as u32) >> lo) & ((1 << width) - 1)
}

/// Class label of `pattern` for task `name` (canonical name).
pub fn label(name: &str, p: u8) -> usize {
    let (a3, b3) = (field(p, 0, 3), field(p, 3, 3));
    let (da, db) = (field(p, 0, 4), field(p, 4, 4));
    let listops = |op: u32| {
        let (x1, x2) = (field(p, 2, 3), field(p, 5, 3));
        match op {
            0 => x1.max(x2),
            1 => x1.min(x2),
            2 => (x1 + x2) % 8,
            _ => x1.abs_diff(x2),
        }
    };
    let v = match name {
        "copy_b0" => bit(p, 0),
        "and2" => bit(p, 0) & bit(p, 1),
        "or2" => bit(p, 0) | bit(p, 1),
        "xor2" => bit(p, 0) ^ bit(p, 1),
        "xnor2" => 1 - (bit(p, 0) ^ bit(p, 1)),
        "parity3" | "parity4" | "parity5" | "parity8" => {
            let k: u32 = name[6..].parse().unwrap();
            field(p, 0, k).count_ones() % 2
        }
        "majority5" => (field(p, 0, 5).count_ones() >= 3) as u32,
        "formula" => (bit(p, 0) & bit(p, 1)) | (bit(p, 2) ^ bit(p, 3)),
        "mux2to1" => {
            if bit(p, 0) == 1 {
                bit(p, 2)
            } else {
                bit(p, 1)
            }
        }
        "random_table4" => (RANDOM_TABLE_8.as_bytes()[field(p, 0, 4) as usize] - b'0') as u32,
        "random_table8" => (RANDOM_TABLE_8.as_bytes()[p as usize] - b'0') as u32,
        "decode3" => a3,
        "add2x2" => field(p, 0, 2) + field(p, 2, 2),
        "add3x3_mod8" => (a3 + b3) % 8,
        "greater3" => (a3 > b3) as u32,
        "equal3" => (a3 == b3) as u32,
        "listops1" => listops(field(p, 0, 2)),
        "listops1_max" => listops(0),
        "listops1_min" => listops(1),
        "listops1_sum_mod8" => listops(2),
        "listops1_absdiff" => listops(3),
        "digits_left" => da,
        "digits_xor_parity" => (da + db) % 2,
        "digits_and_odd" => (da % 2) & (db % 2),
        "digits_greater" => (da > db) as u32,
        "digits_same" => (da == db) as u32,
        "digits_sum_mod10" => (da + db) % 10,
        "digits_sum" => da + db,
        _ => panic!("unknown task {name}"),
    };
    v as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_are_in_range_and_tables_have_256_entries() {
        assert_eq!(RANDOM_TABLE_8.len(), 256);
        for t in all_tasks() {
            for p in t.patterns.patterns() {
                assert!(label(t.name, p) < t.n_classes, "{} {p}", t.name);
            }
        }
        assert_eq!(PatternSet::Digits.patterns().len(), 100);
    }

    #[test]
    fn known_identities() {
        for p in 0..=255u8 {
            assert_eq!(label("xor2", p) + label("xnor2", p), 1);
            assert_eq!(label("parity8", p), (p.count_ones() % 2) as usize);
            assert_eq!(label("or2", p), label("and2", p) | label("xor2", p));
            let op = (p & 3) as usize;
            let names = ["listops1_max", "listops1_min", "listops1_sum_mod8", "listops1_absdiff"];
            assert_eq!(label("listops1", p), label(names[op], p));
        }
        assert_eq!(label("add3x3_mod8", 0b101_111), (7 + 5) % 8);
        assert_eq!(label("digits_sum", 0x97), 16);
        assert_eq!(find("maj5").unwrap().name, "majority5");
    }
}
