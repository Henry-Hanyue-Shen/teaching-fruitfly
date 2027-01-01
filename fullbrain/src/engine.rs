//! Backend selection: the CPU reference engine or (feature `cuda`) the GPU engine.

use crate::p1::{CpuEngine, Engine};
use crate::rate::{P1Brain, RunCfg, RunOut};
#[allow(unused_imports)]
use anyhow::{bail, Context, Result};

#[allow(clippy::large_enum_variant)]
pub enum AnyEngine {
    Cpu(CpuEngine),
    #[cfg(feature = "cuda")]
    Gpu(GpuEngine),
}

/// GPU engine: the CPU brain (topology, sets, plastic edge order) plus its device copy.
#[cfg(feature = "cuda")]
pub struct GpuEngine {
    pub brain: P1Brain,
    pub gpu: crate::gpu::GpuBrain,
    pub cfg: RunCfg,
}

#[cfg(feature = "cuda")]
impl GpuEngine {
    pub fn new(brain: P1Brain, device: usize) -> Result<Self> {
        let gpu = crate::gpu::GpuBrain::new(&brain, device)?;
        Ok(Self {
            brain,
            gpu,
            cfg: RunCfg::default(),
        })
    }
}

#[cfg(feature = "cuda")]
impl Engine for GpuEngine {
    type Tape = crate::gpu::GpuTape;
    fn brain(&self) -> &P1Brain {
        &self.brain
    }
    fn set_plastic(&mut self, w: &[f32]) -> Result<()> {
        self.gpu.set_plastic(w)
    }
    fn forward(&self, in_idx: &[usize], x: &[f32], b: usize, extra: &[&[usize]], stats: bool) -> Result<RunOut> {
        Ok(self.gpu.run(in_idx, x, b, &self.cfg, extra, stats, false)?.0)
    }
    fn forward_tape(&self, in_idx: &[usize], x: &[f32], b: usize) -> Result<(RunOut, Self::Tape)> {
        let (o, t) = self.gpu.run(in_idx, x, b, &self.cfg, &[], false, true)?;
        Ok((o, t.context("tape")?))
    }
    fn backward(&self, tape: &Self::Tape, g: &[f32], sur_peak: f32) -> Result<Vec<f32>> {
        self.gpu.backward(tape, g, sur_peak)
    }
    fn eval_batch(&self) -> usize {
        512
    }
}

pub enum AnyTape {
    Cpu(crate::rate::Tape),
    #[cfg(feature = "cuda")]
    Gpu(crate::gpu::GpuTape),
}

impl AnyEngine {
    pub fn new(brain: P1Brain, backend: &str, device: usize) -> Result<Self> {
        let _ = device;
        match backend {
            "cpu" => Ok(AnyEngine::Cpu(CpuEngine {
                brain,
                cfg: RunCfg::default(),
            })),
            #[cfg(feature = "cuda")]
            "cuda" => Ok(AnyEngine::Gpu(GpuEngine::new(brain, device)?)),
            b => bail!("backend {b} is not available in this build"),
        }
    }
}

impl Engine for AnyEngine {
    type Tape = AnyTape;
    fn brain(&self) -> &P1Brain {
        match self {
            AnyEngine::Cpu(e) => e.brain(),
            #[cfg(feature = "cuda")]
            AnyEngine::Gpu(e) => e.brain(),
        }
    }
    fn set_plastic(&mut self, w: &[f32]) -> Result<()> {
        match self {
            AnyEngine::Cpu(e) => e.set_plastic(w),
            #[cfg(feature = "cuda")]
            AnyEngine::Gpu(e) => e.set_plastic(w),
        }
    }
    fn forward(&self, in_idx: &[usize], x: &[f32], b: usize, extra: &[&[usize]], stats: bool) -> Result<RunOut> {
        match self {
            AnyEngine::Cpu(e) => e.forward(in_idx, x, b, extra, stats),
            #[cfg(feature = "cuda")]
            AnyEngine::Gpu(e) => e.forward(in_idx, x, b, extra, stats),
        }
    }
    fn forward_tape(&self, in_idx: &[usize], x: &[f32], b: usize) -> Result<(RunOut, AnyTape)> {
        match self {
            AnyEngine::Cpu(e) => e.forward_tape(in_idx, x, b).map(|(o, t)| (o, AnyTape::Cpu(t))),
            #[cfg(feature = "cuda")]
            AnyEngine::Gpu(e) => e.forward_tape(in_idx, x, b).map(|(o, t)| (o, AnyTape::Gpu(t))),
        }
    }
    fn backward(&self, tape: &AnyTape, g: &[f32], sur_peak: f32) -> Result<Vec<f32>> {
        match (self, tape) {
            (AnyEngine::Cpu(e), AnyTape::Cpu(t)) => e.backward(t, g, sur_peak),
            #[cfg(feature = "cuda")]
            (AnyEngine::Gpu(e), AnyTape::Gpu(t)) => e.backward(t, g, sur_peak),
            #[allow(unreachable_patterns)]
            _ => bail!("tape from a different backend"),
        }
    }
    fn eval_batch(&self) -> usize {
        match self {
            AnyEngine::Cpu(e) => e.eval_batch(),
            #[cfg(feature = "cuda")]
            AnyEngine::Gpu(e) => e.eval_batch(),
        }
    }
}
