#![cfg(feature = "cuda")]

use anyhow::Result;
use fruitfly_fullbrain::{
    connectome::{Connectome, Edge},
    gpu::GpuBrain,
    rate::{Health, Init, P1Brain, RunCfg, RunOut, Sets},
    sets::load_sets,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::{path::Path, time::Instant};

fn error(a: &[f32], b: &[f32]) -> (f64, f64, f64, f64) {
    assert_eq!(a.len(), b.len());
    let (mut mx, mut abs, mut diff, mut aa, mut bb, mut ab) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
    for (&a, &b) in a.iter().zip(b) {
        assert!(a.is_finite() && b.is_finite());
        let (a, b) = (a as f64, b as f64);
        abs = abs.max((a - b).abs());
        mx = mx.max((a - b).abs() / a.abs().max(1e-6));
        diff += (a - b).powi(2);
        aa += a * a;
        bb += b * b;
        ab += a * b;
    }
    (
        mx,
        abs,
        (diff / aa.max(1e-30)).sqrt(),
        if aa == 0.0 && bb == 0.0 {
            1.0
        } else {
            ab / (aa * bb).sqrt()
        },
    )
}

fn compare_health(a: &Health, b: &Health) {
    println!("CPU health {a:?}\nGPU health {b:?}");
    assert_eq!(a.nan, b.nan);
    for (a, b) in [
        (a.frac_active, b.frac_active),
        (a.frac_sat, b.frac_sat),
        (a.active_kc, b.active_kc),
        (a.active_mbon, b.active_mbon),
    ] {
        assert!((a - b).abs() < 1e-5, "activity fraction: {a} vs {b}");
    }
    assert!((a.max_rate - b.max_rate).abs() < 1e-3);
    assert!((a.settle_delta - b.settle_delta).abs() < 1e-4);
}

fn compare_features(a: &RunOut, b: &RunOut) {
    assert_eq!(a.b, b.b);
    for (name, a, b) in [("KC", &a.kc, &b.kc), ("MBON", &a.mbon, &b.mbon)] {
        let (rel, abs, l2, _) = error(a, b);
        println!("{name}: max_relative={rel:.9e} max_absolute={abs:.9e} relative_l2={l2:.9e}");
        assert!(rel < 1e-4, "{name} maximum relative error {rel}");
    }
    assert_eq!(a.extra.len(), b.extra.len());
    for (i, (a, b)) in a.extra.iter().zip(&b.extra).enumerate() {
        let (rel, abs, l2, _) = error(a, b);
        println!("extra {i}: max_relative={rel:.9e} max_absolute={abs:.9e} relative_l2={l2:.9e}");
        assert!(abs < 1e-3 && l2 < 1e-4, "extra {i}: abs={abs} l2={l2}");
    }
    if let (Some(a), Some(b)) = (&a.stats, &b.stats) {
        compare_health(a, b);
    }
}

fn tiny() -> Result<P1Brain> {
    let mut con = Connectome::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny"))?;
    let edges = [
        (0, 1, 60, 1),
        (0, 4, 70, 1),
        (1, 2, 65, 1),
        (1, 3, 10, 1),
        (2, 1, 8, -1),
        (2, 3, 30, 1),
        (3, 2, 20, 1),
        (3, 5, 50, 1),
        (4, 1, 15, 1),
        (4, 2, 20, 1),
        (5, 3, 7, -1),
    ];
    con.out_offsets = vec![0; 7];
    con.edges = edges
        .iter()
        .map(|&(pre, post, syn_count, sign)| {
            con.out_offsets[pre + 1] += 1;
            Edge { post, syn_count, sign }
        })
        .collect();
    for i in 0..6 {
        con.out_offsets[i + 1] += con.out_offsets[i];
    }
    let sets = Sets {
        alpn: vec![0],
        kc: vec![1, 4],
        mbon: vec![2, 3],
        dn: vec![5],
        central: vec![1, 2, 3, 4],
    };
    P1Brain::new(&con, sets, Init::Counts, 1.0, None)
}

#[test]
#[ignore = "requires a visible CUDA device; run with --ignored"]
fn tiny_recurrence_and_validation() -> Result<()> {
    let mut cpu = tiny()?;
    // Test uploading already-modified magnitudes as well as set_plastic.
    let weights: Vec<_> = cpu
        .w0
        .iter()
        .enumerate()
        .map(|(i, &w)| w * (1.0 + 0.5 * (i as f32).sin()))
        .collect();
    cpu.set_plastic(&weights);
    let mut gpu = GpuBrain::new(&cpu, 0)?;
    for b in [1, 16, 33, 128, 512] {
        // Duplicate clamps, including a KC, exercise last-write-wins and the CPU's
        // frozen ALPN adjoint mask even when run uses a different input set.
        let inputs = [0, 1, 0];
        let x: Vec<_> = (0..b * inputs.len()).map(|i| 15.0 + (i * 7919 % 150) as f32).collect();
        let cfg = RunCfg { t: 11, dt: 0.004 };
        let extra = [&[5, 1, 5][..], &[][..]];
        let (a, at) = cpu.run(&inputs, &x, b, &cfg, &extra, true, true);
        let (o, ot) = gpu.run(&inputs, &x, b, &cfg, &extra, true, true)?;
        compare_features(&a, &o);
        let ot = ot.unwrap();
        assert_eq!(ot.memory_bytes(), 4 * cfg.t * b * (cpu.n + cpu.sets.kc.len()));
        let dl: Vec<_> = (0..b * 2).map(|i| ((i as f32 * 0.7).sin() + 0.2) * 1e-3).collect();
        for peak in [0.0, 5.0] {
            let a = cpu.backward(at.as_ref().unwrap(), &dl, peak);
            let o = gpu.backward(&ot, &dl, peak)?;
            let (_, _, l2, cosine) = error(&a, &o);
            println!("tiny b={b} peak={peak} gradient relative_l2={l2:.9e} cosine={cosine:.12}");
            assert!(l2 < 1e-3 && cosine > 0.9999);
            assert_eq!(o, gpu.backward(&ot, &dl, peak)?);
        }
        let (repeat, _) = gpu.run(&inputs, &x, b, &cfg, &extra, true, false)?;
        assert_eq!(o.kc, repeat.kc);
        assert_eq!(o.mbon, repeat.mbon);
        assert_eq!(serde_json::to_string(&o.stats)?, serde_json::to_string(&repeat.stats)?);
        assert!(gpu.backward(&ot, &[], 5.0).is_err());
        gpu.set_plastic(&weights)?;
        assert!(gpu.backward(&ot, &dl, 5.0).is_err());
    }
    assert!(gpu.run(&[6], &[0.0], 1, &RunCfg::default(), &[], false, false).is_err());
    assert!(gpu.run(&[], &[], 0, &RunCfg::default(), &[], false, false).is_err());
    assert!(gpu.run(&[], &[], 513, &RunCfg::default(), &[], false, false).is_err());
    assert!(gpu.set_plastic(&[]).is_err());
    for cfg in [RunCfg { t: 1, dt: 0.004 }, RunCfg { t: 3, dt: 0.0 }] {
        let (a, at) = cpu.run(&[], &[], 3, &cfg, &[], true, true);
        let (o, ot) = gpu.run(&[], &[], 3, &cfg, &[], true, true)?;
        compare_features(&a, &o);
        let dl = vec![1e-3; 3 * cpu.sets.mbon.len()];
        assert_eq!(
            cpu.backward(at.as_ref().unwrap(), &dl, 5.0),
            gpu.backward(ot.as_ref().unwrap(), &dl, 5.0)?
        );
    }
    let con = Connectome::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny"))?;
    let empty = P1Brain::new(
        &con,
        Sets {
            alpn: vec![0],
            kc: vec![],
            mbon: vec![],
            dn: vec![],
            central: vec![],
        },
        Init::Counts,
        1.0,
        None,
    )?;
    let empty_gpu = GpuBrain::new(&empty, 0)?;
    let cfg = RunCfg { t: 1, dt: 0.004 };
    let (out, tp) = empty_gpu.run(&[], &[], 1, &cfg, &[&[]], true, true)?;
    assert!(out.kc.is_empty() && out.mbon.is_empty() && out.extra[0].is_empty());
    assert!(out.stats.as_ref().unwrap().active_kc.is_nan());
    assert!(empty_gpu.backward(tp.as_ref().unwrap(), &[], 5.0)?.is_empty());
    let (_, other_tape) = gpu.run(&[], &[], 1, &cfg, &[], false, true)?;
    assert!(empty_gpu.backward(other_tape.as_ref().unwrap(), &[], 5.0).is_err());
    let (nan_out, _) = gpu.run(&[0], &[f32::NAN], 1, &cfg, &[], true, false)?;
    assert!(nan_out.stats.as_ref().unwrap().nan);
    Ok(())
}

#[test]
#[ignore = "requires FFB_DATA, FFB_MB and a visible CUDA device; run with --ignored"]
fn full_brain_accuracy() -> Result<()> {
    let data = std::env::var("FFB_DATA")?;
    let mb = std::env::var("FFB_MB")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/flywire_mb_v783"));
    let con = Connectome::load(Path::new(&data))?;
    let (sets, _) = load_sets(&con, &mb)?;
    let mut cpu = P1Brain::new(&con, sets.clone(), Init::Counts, 1.0, None)?;
    drop(con);
    let mut gpu = GpuBrain::new(&cpu, 0)?;
    let cfg = RunCfg::default();
    for b in [16, 128] {
        for random in [false, true] {
            for perturbed in [false, true] {
                println!("\nfull brain b={b} random={random} perturbed={perturbed}");
                let weights: Vec<_> = cpu
                    .w0
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| {
                        if perturbed {
                            w * (1.0 + 0.5 * (i as f32).sin())
                        } else {
                            w
                        }
                    })
                    .collect();
                cpu.set_plastic(&weights);
                gpu.set_plastic(&weights)?;
                let mut rng = ChaCha8Rng::seed_from_u64(11);
                let x: Vec<f32> = (0..b * sets.alpn.len())
                    .map(|i| {
                        if random {
                            rng.gen_range(15.0..150.0)
                        } else if (i * 7919) % 3 == 0 {
                            135.0
                        } else {
                            15.0
                        }
                    })
                    .collect();
                let extra = [&sets.dn[..], &sets.central[..]];
                let t0 = Instant::now();
                let (a, at) = cpu.run(&sets.alpn, &x, b, &cfg, &extra, true, true);
                println!("CPU forward {:.3}s", t0.elapsed().as_secs_f64());
                let t0 = Instant::now();
                let (o, ot) = gpu.run(&sets.alpn, &x, b, &cfg, &extra, true, true)?;
                println!(
                    "GPU forward {:.3}s tape_bytes={}",
                    t0.elapsed().as_secs_f64(),
                    ot.as_ref().unwrap().memory_bytes()
                );
                compare_features(&a, &o);
                let dl: Vec<_> = (0..b * sets.mbon.len()).map(|_| rng.gen_range(-1e-3..1e-3)).collect();
                let t0 = Instant::now();
                let ga = cpu.backward(at.as_ref().unwrap(), &dl, 5.0);
                println!("CPU backward {:.3}s", t0.elapsed().as_secs_f64());
                let t0 = Instant::now();
                let go = gpu.backward(ot.as_ref().unwrap(), &dl, 5.0)?;
                let (_, abs, l2, cosine) = error(&ga, &go);
                println!(
                    "GPU backward {:.3}s gradient max_abs={abs:.9e} relative_l2={l2:.9e} cosine={cosine:.12}",
                    t0.elapsed().as_secs_f64()
                );
                assert!(l2 < 1e-3 && cosine > 0.9999);
                let go2 = gpu.backward(ot.as_ref().unwrap(), &dl, 5.0)?;
                assert_eq!(go, go2, "adjoint is not bitwise reproducible");
                let (o2, _) = gpu.run(&sets.alpn, &x, b, &cfg, &[], true, false)?;
                assert_eq!(o.kc, o2.kc, "KC features are not bitwise reproducible");
                assert_eq!(o.mbon, o2.mbon, "MBON features are not bitwise reproducible");
                assert_eq!(serde_json::to_string(&o.stats)?, serde_json::to_string(&o2.stats)?);
            }
        }
    }
    Ok(())
}

#[test]
fn configured_full_brain_accuracy() -> Result<()> {
    if std::env::var_os("FFB_DATA").is_some() {
        full_brain_accuracy()?;
    }
    Ok(())
}
