//! CPU rate-engine timing: one forward pass with tape and one adjoint on the full brain.
//! Usage: bench_rate <derived-data-dir> <mb-dir> [batch]
use fruitfly_fullbrain::exp::World;
use fruitfly_fullbrain::rate::{Init, RunCfg};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let data = std::env::args().nth(1).expect("derived data dir");
    let mb = std::env::args().nth(2).expect("mushroom-body dir");
    let b: usize = std::env::args().nth(3).unwrap_or("128".into()).parse()?;
    let t0 = Instant::now();
    let world = World::load(data.as_ref(), mb.as_ref())?;
    let brain = world.brain(Init::Counts, 0)?;
    println!(
        "load {:.1}s plastic={} frozen={}",
        t0.elapsed().as_secs_f32(),
        brain.n_plastic(),
        brain.e_frozen
    );
    let x: Vec<f32> = (0..b * 685)
        .map(|i| if (i * 7919) % 3 == 0 { 135.0 } else { 15.0 })
        .collect();
    let t1 = Instant::now();
    let (o, tape) = brain.run(&world.sets.alpn, &x, b, &RunCfg::default(), &[], true, true);
    println!("forward+tape b={b} {:.2}s {:?}", t1.elapsed().as_secs_f32(), o.stats);
    let t2 = Instant::now();
    let g = vec![1e-3f32; b * world.sets.mbon.len()];
    let gw = brain.backward(tape.as_ref().expect("tape"), &g, 5.0);
    let norm = gw.iter().map(|v| v * v).sum::<f32>().sqrt();
    println!("backward {:.2}s |dL/dw|={norm}", t2.elapsed().as_secs_f32());
    Ok(())
}
