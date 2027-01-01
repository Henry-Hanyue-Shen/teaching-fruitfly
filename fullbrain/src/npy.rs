//! Minimal `.npy` / `.npz` reader and writer (little-endian, C order; f32, f64, i64, i32, u32,
//! i8, bool). Used for checkpoints of learned weights and fixed decoders.

use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub enum Array {
    F32(Vec<f32>, Vec<usize>),
    F64(Vec<f64>, Vec<usize>),
    I64(Vec<i64>, Vec<usize>),
}

impl Array {
    pub fn shape(&self) -> &[usize] {
        match self {
            Array::F32(_, s) | Array::F64(_, s) | Array::I64(_, s) => s,
        }
    }
    pub fn to_f32(&self) -> Vec<f32> {
        match self {
            Array::F32(v, _) => v.clone(),
            Array::F64(v, _) => v.iter().map(|&x| x as f32).collect(),
            Array::I64(v, _) => v.iter().map(|&x| x as f32).collect(),
        }
    }
    pub fn to_i64(&self) -> Vec<i64> {
        match self {
            Array::F32(v, _) => v.iter().map(|&x| x as i64).collect(),
            Array::F64(v, _) => v.iter().map(|&x| x as i64).collect(),
            Array::I64(v, _) => v.clone(),
        }
    }
}

pub fn parse_npy(buf: &[u8]) -> Result<Array> {
    ensure!(buf.len() > 10 && &buf[..6] == b"\x93NUMPY", "not an npy file");
    let major = buf[6];
    let (hlen, off) = if major == 1 {
        (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize, 12)
    };
    let header = std::str::from_utf8(&buf[off..off + hlen])?;
    let data = &buf[off + hlen..];
    let descr = header
        .split("'descr':")
        .nth(1)
        .and_then(|s| s.split('\'').nth(1))
        .context("npy descr")?;
    ensure!(header.contains("'fortran_order': False"), "fortran order unsupported");
    let shape_s = header
        .split("'shape':")
        .nth(1)
        .and_then(|s| s.split('(').nth(1))
        .and_then(|s| s.split(')').next())
        .context("npy shape")?;
    let shape: Vec<usize> = shape_s
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse())
        .collect::<std::result::Result<_, _>>()?;
    let n: usize = shape.iter().product();
    macro_rules! read {
        ($t:ty, $w:expr) => {{
            ensure!(data.len() >= n * $w, "npy data truncated");
            data[..n * $w]
                .chunks_exact($w)
                .map(|c| <$t>::from_le_bytes(c.try_into().unwrap()))
                .collect::<Vec<$t>>()
        }};
    }
    Ok(match descr {
        "<f4" => Array::F32(read!(f32, 4), shape),
        "<f8" => Array::F64(read!(f64, 8), shape),
        "<i8" => Array::I64(read!(i64, 8), shape),
        "<i4" => Array::I64(read!(i32, 4).into_iter().map(|x| x as i64).collect(), shape),
        "<u4" => Array::I64(read!(u32, 4).into_iter().map(|x| x as i64).collect(), shape),
        "|i1" => Array::I64(data[..n].iter().map(|&x| x as i8 as i64).collect(), shape),
        "|b1" => Array::I64(data[..n].iter().map(|&x| x as i64).collect(), shape),
        d => bail!("unsupported npy dtype {d}"),
    })
}

pub fn read_npz(path: &Path) -> Result<BTreeMap<String, Array>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut z = zip::ZipArchive::new(f)?;
    let mut out = BTreeMap::new();
    for i in 0..z.len() {
        let mut e = z.by_index(i)?;
        let name = e.name().trim_end_matches(".npy").to_string();
        let mut buf = Vec::new();
        e.read_to_end(&mut buf)?;
        out.insert(name, parse_npy(&buf)?);
    }
    Ok(out)
}

fn npy_bytes(a: &Array) -> Vec<u8> {
    let (descr, shape, body): (&str, &[usize], Vec<u8>) = match a {
        Array::F32(v, s) => ("<f4", s, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Array::F64(v, s) => ("<f8", s, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Array::I64(v, s) => ("<i8", s, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
    };
    let shape_s = match shape.len() {
        1 => format!("({},)", shape[0]),
        _ => format!(
            "({})",
            shape.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
        ),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_s}, }}");
    let total = 10 + header.len() + 1;
    header.push_str(&" ".repeat((64 - total % 64) % 64));
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&body);
    out
}

/// Write a compressed `.npz` archive.
pub fn write_npz(path: &Path, arrays: &BTreeMap<String, Array>) -> Result<()> {
    let f = File::create(path)?;
    let mut z = zip::ZipWriter::new(f);
    let opt = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
    for (k, a) in arrays {
        z.start_file(format!("{k}.npy"), opt)?;
        z.write_all(&npy_bytes(a))?;
    }
    z.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let dir = std::env::temp_dir().join(format!("ffb_npz_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.npz");
        let mut m = BTreeMap::new();
        m.insert("a".into(), Array::F32(vec![1.0, 2.5, -3.0, 4.0], vec![2, 2]));
        m.insert("b".into(), Array::I64(vec![7, -1], vec![2]));
        write_npz(&p, &m).unwrap();
        let r = read_npz(&p).unwrap();
        assert_eq!(r["a"].to_f32(), vec![1.0, 2.5, -3.0, 4.0]);
        assert_eq!(r["a"].shape(), &[2, 2]);
        assert_eq!(r["b"].to_i64(), vec![7, -1]);
    }
}
