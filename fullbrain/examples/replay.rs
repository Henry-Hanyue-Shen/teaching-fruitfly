//! Deterministic trace harness for the Brian2 parity cases (validation/brian_parity.json). Not a production CLI.
use anyhow::{Context, Result};
use fruitfly_fullbrain::connectome::Connectome;
use fruitfly_fullbrain::lif::{Config, InputEvent, Simulation};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Deserialize)]
struct Scenario {
    data: PathBuf,
    steps: usize,
    #[serde(default)]
    initial: Vec<(usize, f64, f64)>,
    #[serde(default)]
    events: BTreeMap<usize, Vec<InputEvent>>,
    #[serde(default)]
    stimulated: Vec<usize>,
    #[serde(default)]
    silenced: Vec<usize>,
    #[serde(default)]
    rate_hz: f64,
}

fn main() -> Result<()> {
    let path = std::env::args().nth(1).context("usage: replay SCENARIO.json")?;
    let scenario: Scenario = serde_json::from_reader(std::fs::File::open(path)?)?;
    let graph = Connectome::load(&scenario.data)?;
    let config = Config {
        rate_hz: scenario.rate_hz,
        duration_ms: scenario.steps as f64 * 0.1,
        threads: 1,
        ..Config::default()
    };
    let all: Vec<_> = (0..graph.neurons.len()).collect();
    let mut sim = Simulation::new(&graph, config, &scenario.stimulated, &scenario.silenced, &all)?;
    for &(idx, v, g) in &scenario.initial {
        sim.set_initial_state(idx, v, g)?;
    }
    let mut trace = Vec::new();
    for tick in 0..scenario.steps {
        sim.step_with_events(scenario.events.get(&tick).map(|v| v.as_slice()).unwrap_or(&[]))?;
        trace.push(all.iter().map(|&i| sim.state(i)).collect::<Vec<_>>());
    }
    serde_json::to_writer(
        std::io::stdout().lock(),
        &serde_json::json!({"trace":trace, "raster":sim.raster()}),
    )?;
    Ok(())
}
