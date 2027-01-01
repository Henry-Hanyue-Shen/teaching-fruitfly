//! Shiu LIF in mV/ms. Logical schedule: exact integration, threshold, delayed
//! synapses, Bernoulli PoissonInput, reset. See README for fused execution details.
use crate::connectome::Connectome;
use anyhow::{ensure, Result};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const DT_MS: f64 = 0.1;
pub const V_REST_MV: f64 = -52.0;
pub const V_THRESHOLD_MV: f64 = -45.0;
pub const MEMBRANE_TAU_MS: f64 = 20.0;
pub const SYNAPSE_TAU_MS: f64 = 5.0;
pub const WEIGHT_MV: f64 = 0.275;
pub const POISSON_WEIGHT_MV: f64 = 250.0 * WEIGHT_MV;
pub const DELAY_STEPS: usize = 18;
pub const REFRACTORY_STEPS: u64 = 22;
const CHUNK: usize = 4096;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub rate_hz: f64,
    pub duration_ms: f64,
    pub seed: u64,
    pub trial: u64,
    pub threads: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            rate_hz: 150.0,
            duration_ms: 1000.0,
            seed: 0,
            trial: 0,
            threads: 12,
        }
    }
}
impl Config {
    pub fn steps(&self) -> Result<u64> {
        ensure!(
            self.rate_hz.is_finite() && (0.0..=1000.0 / DT_MS).contains(&self.rate_hz),
            "rate must be finite and in [0, 10000] Hz for N=1 Brian PoissonInput"
        );
        ensure!(
            self.duration_ms.is_finite() && self.duration_ms > 0.0,
            "duration must be finite and positive"
        );
        let steps = self.duration_ms / DT_MS;
        ensure!(
            steps.round() >= 1.0 && (steps - steps.round()).abs() <= 1e-8 && steps < (u64::MAX / 2) as f64,
            "duration must be an integer number of 0.1 ms steps"
        );
        ensure!((1..=256).contains(&self.threads), "thread count must be in 1..=256");
        Ok(steps.round() as u64)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Spike {
    pub neuron: usize,
    pub step: u64,
    pub time_ms: f64,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct StateSnapshot {
    pub v_mv: f64,
    pub g_mv: f64,
    pub not_refractory: bool,
    pub spike_count: u64,
}

/// An explicitly supplied synapses-phase event, useful for deterministic replay.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct InputEvent {
    pub neuron: usize,
    pub v_mv: f64,
    pub g_mv: f64,
}

struct State {
    v: f64,
    g: f64,
    active_after: Option<u64>,
    not_refractory: bool,
    count: u64,
    rng: Option<Box<ChaCha8Rng>>,
    poisson_probability: f64,
}

impl State {
    fn advance(&mut self, tick: u64, av: f64, ag: f64, coupling: f64) -> bool {
        self.not_refractory = self.active_after.is_none_or(|t| tick >= t);
        if self.not_refractory {
            let old_g = self.g;
            self.v = V_REST_MV + (self.v - V_REST_MV) * av + old_g * coupling;
            self.g = old_g * ag;
        }
        let fired = self.not_refractory && self.v > V_THRESHOLD_MV;
        if fired {
            self.count += 1;
            self.active_after = Some(tick + if self.rng.is_some() { 0 } else { REFRACTORY_STEPS });
            self.not_refractory = false;
            // Reset is fused: subsequent writes on the spike tick are rejected.
            self.v = V_REST_MV;
            self.g = 0.0;
        }
        if let Some(rng) = &mut self.rng {
            // N=1 binomial input: consume one draw on every tick, including refractory ticks.
            let hit = rng.gen::<f64>() < self.poisson_probability;
            if hit && self.not_refractory {
                self.v += POISSON_WEIGHT_MV;
            }
        }
        fired
    }
}

#[derive(Clone, Copy)]
struct SynapticEvent {
    post: u32,
    weight: f64,
}

pub struct Simulation<'a> {
    core: Core<'a>,
    pool: Option<rayon::ThreadPool>,
    config: Config,
}

struct Core<'a> {
    connectome: &'a Connectome,
    states: Vec<State>,
    silenced: Vec<bool>,
    raster_selected: Vec<bool>,
    raster: Vec<Spike>,
    ring: Vec<Vec<u32>>,
    spikes_by_chunk: Vec<Vec<u32>>,
    events_by_chunk: Vec<Vec<SynapticEvent>>,
    step: u64,
    decay_v: f64,
    decay_g: f64,
    coupling: f64,
    edge_weights_mv: Option<&'a [f64]>,
    serial: bool,
}

impl<'a> Simulation<'a> {
    pub fn new(
        connectome: &'a Connectome,
        config: Config,
        stimulated: &[usize],
        silenced: &[usize],
        raster_selected: &[usize],
    ) -> Result<Self> {
        config.steps()?;
        let n = connectome.neurons.len();
        ensure!(n > 0, "cannot simulate an empty connectome");
        ensure!(
            stimulated.iter().chain(silenced).chain(raster_selected).all(|&i| i < n),
            "simulation neuron index out of range"
        );
        let mut states: Vec<_> = (0..n)
            .map(|_| State {
                v: V_REST_MV,
                g: 0.0,
                active_after: None,
                not_refractory: true,
                count: 0,
                rng: None,
                poisson_probability: config.rate_hz * DT_MS / 1000.0,
            })
            .collect();
        for &i in stimulated {
            // Domain-separated trial seeds; independent ChaCha stream per neuron.
            let mut rng = ChaCha8Rng::seed_from_u64(mix_seed(config.seed, config.trial));
            rng.set_stream(i as u64);
            states[i].rng = Some(Box::new(rng));
        }
        let mut silence_mask = vec![false; n];
        for &i in silenced {
            silence_mask[i] = true;
        }
        let mut raster_mask = vec![false; n];
        for &i in raster_selected {
            raster_mask[i] = true;
        }
        let decay_v = (-DT_MS / MEMBRANE_TAU_MS).exp();
        let decay_g = (-DT_MS / SYNAPSE_TAU_MS).exp();
        let chunks = n.div_ceil(CHUNK);
        // A serial sample executes on the caller's thread; no nested worker pool.
        let pool = if config.threads == 1 {
            None
        } else {
            Some(rayon::ThreadPoolBuilder::new().num_threads(config.threads).build()?)
        };
        Ok(Self {
            core: Core {
                connectome,
                states,
                silenced: silence_mask,
                raster_selected: raster_mask,
                raster: Vec::new(),
                ring: (0..=DELAY_STEPS).map(|_| Vec::new()).collect(),
                spikes_by_chunk: (0..chunks).map(|_| Vec::new()).collect(),
                events_by_chunk: (0..chunks).map(|_| Vec::new()).collect(),
                step: 0,
                decay_v,
                decay_g,
                coupling: SYNAPSE_TAU_MS / (MEMBRANE_TAU_MS - SYNAPSE_TAU_MS) * (decay_v - decay_g),
                edge_weights_mv: None,
                serial: config.threads == 1,
            },
            pool,
            config,
        })
    }

    /// Independent Bernoulli rates in Hz, one per input neuron. Input targets have
    /// zero refractory time even when their requested rate is zero.
    pub fn new_with_rates(
        connectome: &'a Connectome,
        config: Config,
        stimulated: &[usize],
        rates_hz: &[f32],
        silenced: &[usize],
        raster_selected: &[usize],
    ) -> Result<Self> {
        ensure!(stimulated.len() == rates_hz.len(), "input rate shape mismatch");
        ensure!(
            rates_hz.iter().all(|r| r.is_finite() && (0.0..=10000.0).contains(r)),
            "input rates must be finite and in [0, 10000] Hz"
        );
        let unique: std::collections::HashSet<_> = stimulated.iter().collect();
        ensure!(unique.len() == stimulated.len(), "duplicate input neuron");
        let mut sim = Self::new(connectome, config, stimulated, silenced, raster_selected)?;
        for (&i, &rate) in stimulated.iter().zip(rates_hz) {
            sim.core.states[i].poisson_probability = rate as f64 * DT_MS / 1000.0;
        }
        Ok(sim)
    }

    /// Borrow an immutable mV-per-spike overlay in `Connectome::edges` order.
    /// It can be shared across independent samples without copying the graph.
    pub fn set_edge_weights_mv(&mut self, weights: &'a [f64]) -> Result<()> {
        ensure!(self.core.step == 0, "weights must be installed before the first step");
        ensure!(
            weights.len() == self.core.connectome.edges.len() && weights.iter().all(|v| v.is_finite()),
            "invalid edge weight overlay"
        );
        self.core.edge_weights_mv = Some(weights);
        Ok(())
    }

    pub fn run(&mut self) -> Result<()> {
        let end = self.config.steps()?;
        let core = &mut self.core;
        let mut run = || {
            while core.step < end {
                core.step(&[]);
            }
        };
        if let Some(pool) = &self.pool {
            pool.install(run);
        } else {
            run();
        }
        Ok(())
    }

    pub fn step(&mut self) {
        if let Some(pool) = &self.pool {
            pool.install(|| self.core.step(&[]));
        } else {
            self.core.step(&[]);
        }
    }

    pub fn step_with_events(&mut self, events: &[InputEvent]) -> Result<()> {
        ensure!(
            events
                .iter()
                .all(|e| e.neuron < self.core.states.len() && e.v_mv.is_finite() && e.g_mv.is_finite()),
            "invalid replay event"
        );
        if let Some(pool) = &self.pool {
            pool.install(|| self.core.step(events));
        } else {
            self.core.step(events);
        }
        Ok(())
    }

    pub fn set_initial_state(&mut self, neuron: usize, v_mv: f64, g_mv: f64) -> Result<()> {
        ensure!(
            self.core.step == 0,
            "initial state can only be set before the first step"
        );
        ensure!(
            neuron < self.core.states.len() && v_mv.is_finite() && g_mv.is_finite(),
            "invalid initial state"
        );
        self.core.states[neuron].v = v_mv;
        self.core.states[neuron].g = g_mv;
        Ok(())
    }

    pub fn state(&self, neuron: usize) -> StateSnapshot {
        let s = &self.core.states[neuron];
        StateSnapshot {
            v_mv: s.v,
            g_mv: s.g,
            not_refractory: s.not_refractory,
            spike_count: s.count,
        }
    }

    pub fn spike_counts(&self) -> Vec<u64> {
        self.core.states.iter().map(|s| s.count).collect()
    }

    pub fn rates_hz(&self) -> Vec<f64> {
        let duration_s = self.core.step as f64 * DT_MS / 1000.0;
        self.core
            .states
            .iter()
            .map(|s| {
                if duration_s > 0.0 {
                    s.count as f64 / duration_s
                } else {
                    0.0
                }
            })
            .collect()
    }

    pub fn raster(&self) -> &[Spike] {
        &self.core.raster
    }
    pub fn completed_steps(&self) -> u64 {
        self.core.step
    }
}

impl Core<'_> {
    fn step(&mut self, explicit_inputs: &[InputEvent]) {
        let tick = self.step;
        let av = self.decay_v;
        let ag = self.decay_g;
        let coupling = self.coupling;
        let advance = |(chunk_idx, (states, spikes)): (usize, (&mut [State], &mut Vec<u32>))| {
            spikes.clear();
            for (local_idx, state) in states.iter_mut().enumerate() {
                if state.advance(tick, av, ag, coupling) {
                    spikes.push((chunk_idx * CHUNK + local_idx) as u32);
                }
            }
        };
        if self.serial {
            self.states
                .chunks_mut(CHUNK)
                .zip(self.spikes_by_chunk.iter_mut())
                .enumerate()
                .for_each(advance);
        } else {
            self.states
                .par_chunks_mut(CHUNK)
                .zip(self.spikes_by_chunk.par_iter_mut())
                .enumerate()
                .for_each(advance);
        }

        let future_slot = (tick as usize + DELAY_STEPS) % self.ring.len();
        for spikes in &self.spikes_by_chunk {
            self.ring[future_slot].extend_from_slice(spikes);
            for &idx in spikes {
                if self.raster_selected[idx as usize] {
                    self.raster.push(Spike {
                        neuron: idx as usize,
                        step: tick,
                        time_ms: tick as f64 * DT_MS,
                    });
                }
            }
        }
        let slot = tick as usize % self.ring.len();
        let due = &self.ring[slot];
        if !due.is_empty() {
            let graph = self.connectome;
            let silenced = &self.silenced;
            let weights = self.edge_weights_mv;
            if self.serial {
                // Same source/edge order as the parallel delivery, without event buffers.
                for &pre in due {
                    if silenced[pre as usize] {
                        continue;
                    }
                    for (offset, edge) in graph.outgoing(pre as usize).iter().enumerate() {
                        let state = &mut self.states[edge.post as usize];
                        if state.not_refractory {
                            state.g += weights.map_or_else(
                                || edge.sign as f64 * edge.syn_count as f64 * WEIGHT_MV,
                                |w| w[graph.out_offsets[pre as usize] + offset],
                            );
                        }
                    }
                }
            } else {
                // Indexed parallel collection preserves ascending presynaptic order.
                // No floating atomics or scheduler-dependent reductions.
                let batches: Vec<Vec<SynapticEvent>> = due
                    .par_chunks(64)
                    .map(|sources| {
                        let mut events = Vec::new();
                        for &pre in sources {
                            if silenced[pre as usize] {
                                continue;
                            }
                            for (offset, edge) in graph.outgoing(pre as usize).iter().enumerate() {
                                events.push(SynapticEvent {
                                    post: edge.post,
                                    weight: weights.map_or_else(
                                        || edge.sign as f64 * edge.syn_count as f64 * WEIGHT_MV,
                                        |w| w[graph.out_offsets[pre as usize] + offset],
                                    ),
                                });
                            }
                        }
                        events
                    })
                    .collect();
                for events in batches {
                    for event in events {
                        self.events_by_chunk[event.post as usize / CHUNK].push(event);
                    }
                }
                self.states
                    .par_chunks_mut(CHUNK)
                    .zip(self.events_by_chunk.par_iter_mut())
                    .for_each(|(states, events)| {
                        for event in events.iter() {
                            let state = &mut states[event.post as usize % CHUNK];
                            if state.not_refractory {
                                state.g += event.weight;
                            }
                        }
                        events.clear();
                    });
            }
        }
        self.ring[slot].clear();
        for input in explicit_inputs {
            let state = &mut self.states[input.neuron];
            if state.not_refractory {
                state.v += input.v_mv;
                state.g += input.g_mv;
            }
        }
        self.step += 1;
    }
}

fn mix_seed(seed: u64, trial: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9e3779b97f4a7c15u64.wrapping_mul(trial.wrapping_add(1)));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
