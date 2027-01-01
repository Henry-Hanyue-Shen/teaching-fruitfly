#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    use fruitfly_fullbrain::{connectome::Connectome, gpu::GpuBrain, rate::*, sets::load_sets};
    use std::{path::PathBuf, time::Instant};
    let data = PathBuf::from(std::env::var("FFB_DATA")?);
    let mb = PathBuf::from(std::env::var("FFB_MB")?);
    let t0 = Instant::now();
    let con = Connectome::load(&data)?;
    let (sets, _) = load_sets(&con, &mb)?;
    let cpu = P1Brain::new(&con, sets.clone(), Init::Counts, 1.0, None)?;
    drop(con);
    let gpu = GpuBrain::new(&cpu, 0)?;
    println!(
        "load+compile {:.3}s N={} K={} M={} Ep={} resident_bytes={}",
        t0.elapsed().as_secs_f64(),
        cpu.n,
        sets.kc.len(),
        sets.mbon.len(),
        cpu.n_plastic(),
        gpu.memory_bytes()
    );
    let input = |b| {
        (0..b * sets.alpn.len())
            .map(|i| if (i * 7919) % 3 == 0 { 135.0 } else { 15.0 })
            .collect::<Vec<f32>>()
    };
    let cfg = RunCfg::default();
    let _ = gpu.run(
        &sets.alpn,
        &input(16),
        16,
        &RunCfg { t: 2, dt: cfg.dt },
        &[],
        false,
        false,
    )?;
    for b in [128, 256, 512] {
        let x = input(b);
        let start = Instant::now();
        let (out, _) = gpu.run(&sets.alpn, &x, b, &cfg, &[], true, false)?;
        println!(
            "forward b={b}: {:.6}s stats={:?}",
            start.elapsed().as_secs_f64(),
            out.stats
        );
    }
    let b = 128;
    let x = input(b);
    let start = Instant::now();
    let (_, tape) = gpu.run(&sets.alpn, &x, b, &cfg, &[], false, true)?;
    let forward = start.elapsed().as_secs_f64();
    let tape = tape.unwrap();
    let start = Instant::now();
    let grad = gpu.backward(&tape, &vec![1e-3; b * sets.mbon.len()], 5.0)?;
    let backward = start.elapsed().as_secs_f64();
    println!(
        "tape b=128 forward={forward:.6}s backward={backward:.6}s total={:.6}s tape_bytes={} grad_norm={:.9e}",
        forward + backward,
        tape.memory_bytes(),
        grad.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt()
    );
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("bench_gpu requires --features cuda");
}
