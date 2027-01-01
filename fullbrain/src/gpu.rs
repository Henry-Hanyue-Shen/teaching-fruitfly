//! CUDA implementation of the full-brain rate model.
//!
//! Both CSR matrices, states, and the f32 adjoint tape stay on the device. NVRTC compiles
//! the kernels at construction; no CUDA toolkit or libraries are needed at build time.
//! Device ordinals are relative to `CUDA_VISIBLE_DEVICES`. Sparse sums retain CSR order,
//! floating-point contraction is disabled, and no reductions use atomics.
//! A device lookup table uses the host's `f32::ln` rounding for every finite logarithm
//! argument reachable by the rate curve. This avoids amplification of libm differences
//! near threshold. Its construction uses at most eight CPU workers.

use crate::rate::{Csr, Health, P1Brain, RunCfg, RunOut, TAU_M, U};
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use rayon::prelude::*;
use std::sync::Arc;

struct DeviceCsr {
    offsets: CudaSlice<u32>,
    cols: CudaSlice<u32>,
    vals: CudaSlice<f32>,
}

struct ActiveCsr {
    cols: CudaSlice<u32>,
    vals: CudaSlice<f32>,
    counts: CudaSlice<u32>,
}

impl ActiveCsr {
    fn new(stream: &Arc<CudaStream>, csr: &DeviceCsr, n: usize) -> Result<Self> {
        // SAFETY: compaction writes each row count and its occupied entries before use.
        Ok(unsafe {
            Self {
                cols: stream.alloc(csr.cols.len())?,
                vals: stream.alloc(csr.cols.len())?,
                counts: stream.alloc(n)?,
            }
        })
    }
}

impl DeviceCsr {
    fn new(stream: &Arc<CudaStream>, csr: &Csr, n: usize) -> Result<Self> {
        ensure!(csr.offsets.len() == n + 1, "invalid CSR row count");
        ensure!(csr.cols.len() == csr.vals.len(), "invalid CSR values");
        ensure!(
            csr.offsets[0] == 0 && csr.offsets[n] == csr.cols.len(),
            "invalid CSR offsets"
        );
        ensure!(csr.offsets.windows(2).all(|w| w[0] <= w[1]), "unsorted CSR offsets");
        ensure!(csr.cols.iter().all(|&c| (c as usize) < n), "invalid CSR column");
        Ok(Self {
            offsets: stream.clone_htod(&u32s(&csr.offsets)?)?,
            cols: stream.clone_htod(&csr.cols)?,
            vals: stream.clone_htod(&csr.vals)?,
        })
    }
}

fn u32s(indices: &[usize]) -> Result<Vec<u32>> {
    indices
        .iter()
        .map(|&i| u32::try_from(i).context("index exceeds u32"))
        .collect()
}

struct Kernels {
    compact: CudaFunction,
    init: CudaFunction,
    forward: CudaFunction,
    plastic: CudaFunction,
    gather: CudaFunction,
    health: CudaFunction,
    prepare: CudaFunction,
    gradient: CudaFunction,
    adjoint: CudaFunction,
    finish: CudaFunction,
}

/// Uploaded full-brain CSR graph and compiled CUDA kernels.
///
/// Each run owns its working buffers. All operations use one ordered stream. Changing
/// plastic weights invalidates previously recorded tapes; `backward` rejects them.
pub struct GpuBrain {
    stream: Arc<CudaStream>,
    kernels: Kernels,
    n: usize,
    kc: Vec<usize>,
    mbon: Vec<usize>,
    w: DeviceCsr,
    wt: DeviceCsr,
    slots: CudaSlice<u32>,
    slots_t: CudaSlice<u32>,
    kpos: CudaSlice<i32>,
    mpos: CudaSlice<i32>,
    input_mask: CudaSlice<u8>,
    ek: CudaSlice<u32>,
    post: CudaSlice<u32>,
    scale: f32,
    identity: Arc<()>,
    version: u64,
    logs: CudaSlice<f32>,
}

/// Opaque GPU-resident f32 forward tape. Dropping it releases the device buffers.
pub struct GpuTape {
    mu: CudaSlice<f32>,
    rk: CudaSlice<f32>,
    b: usize,
    t: usize,
    nacc: usize,
    a: f32,
    identity: Arc<()>,
    version: u64,
}

impl GpuTape {
    /// Device bytes retained by this tape (mu plus the presynaptic KC rates).
    pub fn memory_bytes(&self) -> usize {
        (self.mu.len() + self.rk.len()) * std::mem::size_of::<f32>()
    }
}

impl GpuBrain {
    /// Bytes in owned device buffers, excluding run scratch, tapes, and driver overhead.
    pub fn memory_bytes(&self) -> usize {
        4 * (self.w.offsets.len()
            + self.w.cols.len()
            + self.w.vals.len()
            + self.wt.offsets.len()
            + self.wt.cols.len()
            + self.wt.vals.len()
            + self.slots.len()
            + self.slots_t.len()
            + self.kpos.len()
            + self.mpos.len()
            + self.ek.len()
            + self.post.len()
            + self.logs.len())
            + self.input_mask.len()
    }

    fn compact(&self, csr: &DeviceCsr, active: &CudaSlice<u32>, work: &mut ActiveCsr) -> Result<()> {
        let n = self.n as u32;
        // SAFETY: each warp owns a row's original CSR storage and never adds entries.
        unsafe {
            self.stream
                .launch_builder(&self.kernels.compact)
                .arg(&csr.offsets)
                .arg(&csr.cols)
                .arg(&csr.vals)
                .arg(active)
                .arg(&mut work.cols)
                .arg(&mut work.vals)
                .arg(&mut work.counts)
                .arg(&n)
                .launch(LaunchConfig {
                    grid_dim: (n.div_ceil(4), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
    /// Upload the current CPU brain, including its currently installed plastic weights.
    /// `device` is the visible CUDA ordinal, after `CUDA_VISIBLE_DEVICES` filtering.
    pub fn new(cpu: &P1Brain, device: usize) -> Result<Self> {
        ensure!(cpu.n > 0 && cpu.n <= i32::MAX as usize, "invalid neuron count");
        let context = CudaContext::new(device).context("create CUDA context")?;
        let stream = context.new_stream()?;
        // For finite mu > THETA, m/(m-THETA) lies in [1, max_ratio]. Every f32
        // bit pattern in that interval is tabulated once, without interpolation.
        let m = crate::rate::THETA + 1e-4f32;
        let max_ratio = m / (m - crate::rate::THETA);
        let log_len = (max_ratio.to_bits() - 1.0f32.to_bits()) as usize + 1;
        let mut log_values = vec![0f32; log_len];
        rayon::ThreadPoolBuilder::new().num_threads(8).build()?.install(|| {
            log_values.par_iter_mut().enumerate().for_each(|(i, v)| {
                *v = f32::from_bits(1.0f32.to_bits() + i as u32).ln();
            });
        });
        let logs = stream.clone_htod(&log_values)?;
        drop(log_values);
        let ptx = compile_ptx_with_opts(
            KERNELS,
            CompileOptions {
                fmad: Some(false),
                ftz: Some(false),
                prec_div: Some(true),
                options: vec!["--std=c++14".into()],
                ..Default::default()
            },
        )
        .context("compile rate kernels with NVRTC")?;
        let module = context.load_module(ptx)?;
        let kernels = Kernels {
            compact: module.load_function("compact")?,
            init: module.load_function("init_state")?,
            forward: module.load_function("forward")?,
            plastic: module.load_function("set_plastic")?,
            gather: module.load_function("gather")?,
            health: module.load_function("health")?,
            prepare: module.load_function("prepare")?,
            gradient: module.load_function("gradient")?,
            adjoint: module.load_function("adjoint")?,
            finish: module.load_function("finish")?,
        };
        let (w, wt, sw, swt) = cpu.csr();
        let w = DeviceCsr::new(&stream, w, cpu.n)?;
        let wt = DeviceCsr::new(&stream, wt, cpu.n)?;
        ensure!(
            sw.len() == cpu.ek.len() && swt.len() == cpu.ek.len() && cpu.em.len() == cpu.ek.len(),
            "invalid plastic slots"
        );
        ensure!(
            sw.iter().all(|&s| s < w.vals.len()) && swt.iter().all(|&s| s < wt.vals.len()),
            "invalid plastic slot index"
        );
        let positions = |set: &[usize]| -> Result<Vec<i32>> {
            let mut pos = vec![-1; cpu.n];
            for (p, &i) in set.iter().enumerate() {
                ensure!(i < cpu.n && pos[i] == -1, "invalid or duplicate neuron in set");
                pos[i] = i32::try_from(p)?;
            }
            Ok(pos)
        };
        let kp = positions(&cpu.sets.kc)?;
        let mp = positions(&cpu.sets.mbon)?;
        ensure!(
            cpu.ek.iter().all(|&p| (p as usize) < cpu.sets.kc.len()),
            "invalid plastic KC index"
        );
        ensure!(
            cpu.em.iter().all(|&p| (p as usize) < cpu.sets.mbon.len()),
            "invalid plastic MBON index"
        );
        ensure!(cpu.input_mask().len() == cpu.n, "invalid input mask");
        let post: Vec<u32> = cpu.em.iter().map(|&p| cpu.sets.mbon[p as usize] as u32).collect();
        Ok(Self {
            slots: stream.clone_htod(&u32s(sw)?)?,
            slots_t: stream.clone_htod(&u32s(swt)?)?,
            kpos: stream.clone_htod(&kp)?,
            mpos: stream.clone_htod(&mp)?,
            input_mask: stream.clone_htod(&cpu.input_mask().iter().map(|&v| u8::from(v)).collect::<Vec<_>>())?,
            ek: stream.clone_htod(&cpu.ek)?,
            post: stream.clone_htod(&post)?,
            stream,
            kernels,
            n: cpu.n,
            kc: cpu.sets.kc.clone(),
            mbon: cpu.sets.mbon.clone(),
            w,
            wt,
            scale: U * cpu.gain,
            identity: Arc::new(()),
            version: 0,
            logs,
        })
    }

    /// Replace plastic magnitudes (synapse-count units) in both CSR orientations.
    pub fn set_plastic(&mut self, w: &[f32]) -> Result<()> {
        ensure!(w.len() == self.ek.len(), "plastic magnitude count mismatch");
        if w.is_empty() {
            return Ok(());
        }
        let values = self.stream.clone_htod(w)?;
        let ep = u32::try_from(w.len())?;
        // SAFETY: slots were checked at upload, and all buffers contain ep entries.
        unsafe {
            self.stream
                .launch_builder(&self.kernels.plastic)
                .arg(&values)
                .arg(&self.slots)
                .arg(&self.slots_t)
                .arg(&mut self.w.vals)
                .arg(&mut self.wt.vals)
                .arg(&ep)
                .arg(&self.scale)
                .launch(LaunchConfig::for_num_elems(ep))?;
        }
        self.version = self.version.wrapping_add(1);
        Ok(())
    }

    /// Same feature, clamp, extra-readout, and health semantics as `P1Brain::run`.
    /// The f32 tape consumes `4 * t * b * (N + K)` bytes on the GPU.
    /// Empty KC sets use an additional four-byte sentinel instead of a zero-byte buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        in_idx: &[usize],
        x: &[f32],
        b: usize,
        cfg: &RunCfg,
        extra: &[&[usize]],
        stats: bool,
        tape: bool,
    ) -> Result<(RunOut, Option<GpuTape>)> {
        ensure!(b > 0 && b <= 512, "batch width must be in 1..=512");
        ensure!(cfg.t > 0 && cfg.dt.is_finite(), "invalid integration configuration");
        ensure!(
            x.len() == b.checked_mul(in_idx.len()).context("input length overflow")?,
            "input length mismatch"
        );
        ensure!(in_idx.iter().all(|&i| i < self.n), "input neuron out of range");
        ensure!(
            extra.iter().all(|s| s.iter().all(|&i| i < self.n)),
            "readout neuron out of range"
        );
        let nb = self.n * b;
        let kb = self.kc.len() * b;
        let nb32 = u32::try_from(nb)?;
        let b32 = b as u32;
        let ni = u32::try_from(in_idx.len())?;
        ensure!(x.len() <= u32::MAX as usize, "input size exceeds u32 indexing");
        let a = cfg.dt / TAU_M;
        let nacc = cfg.t - cfg.t / 2;
        let inv = 1.0 / nacc as f32;
        let log_len = self.logs.len() as u32;
        let mut input_pos = vec![-1i32; self.n];
        // Repeated input indices follow the CPU's last-write-wins clamp semantics.
        for (p, &i) in in_idx.iter().enumerate() {
            input_pos[i] = i32::try_from(p)?;
        }
        let mut active = self
            .stream
            .clone_htod(&input_pos.iter().map(|&p| u32::from(p >= 0)).collect::<Vec<_>>())?;
        let mut work = ActiveCsr::new(&self.stream, &self.w, self.n)?;
        let input_pos = self.stream.clone_htod(&input_pos)?;
        let x = self.stream.clone_htod(x)?;
        let mut acc = self.stream.alloc_zeros::<f32>(nb)?;
        // SAFETY: init_state initializes all r entries; each forward writes all next entries.
        let mut r = unsafe { self.stream.alloc::<f32>(nb)? };
        let mut next = unsafe { self.stream.alloc::<f32>(nb)? };
        // SAFETY: every tape frame is written before backward can read it. Empty KC sets
        // never dereference rk. With tape disabled the kernels never dereference either.
        let mut mu = unsafe {
            self.stream.alloc::<f32>(if tape {
                nb.checked_mul(cfg.t).context("tape length overflow")?
            } else {
                1
            })?
        };
        let mut rk = unsafe {
            self.stream.alloc::<f32>(if tape {
                kb.checked_mul(cfg.t).context("tape length overflow")?.max(1)
            } else {
                1
            })?
        };
        // SAFETY: launch lengths and input positions were validated above.
        unsafe {
            self.stream
                .launch_builder(&self.kernels.init)
                .arg(&mut r)
                .arg(&input_pos)
                .arg(&x)
                .arg(&nb32)
                .arg(&b32)
                .arg(&ni)
                .launch(LaunchConfig::for_num_elems(nb32))?;
        }
        let launch = LaunchConfig {
            grid_dim: (self.n as u32, 1, 1),
            block_dim: (b32.div_ceil(32) * 32, 1, 1),
            shared_mem_bytes: 0,
        };
        for step in 0..cfg.t {
            self.compact(&self.w, &active, &mut work)?;
            let save = u32::from(tape);
            let accumulate = u32::from(step >= cfg.t / 2);
            let mut mf = mu.slice_mut(if tape { step * nb..(step + 1) * nb } else { 0..1 });
            let mut kf = rk.slice_mut(if tape && kb > 0 {
                step * kb..(step + 1) * kb
            } else {
                0..1
            });
            // SAFETY: one block owns each output row, inputs/outputs are disjoint, and
            // tape writes are guarded by save and valid kpos. CSR order is unchanged.
            unsafe {
                self.stream
                    .launch_builder(&self.kernels.forward)
                    .arg(&self.w.offsets)
                    .arg(&work.cols)
                    .arg(&work.vals)
                    .arg(&work.counts)
                    .arg(&r)
                    .arg(&mut next)
                    .arg(&mut acc)
                    .arg(&mut mf)
                    .arg(&mut kf)
                    .arg(&self.kpos)
                    .arg(&input_pos)
                    .arg(&x)
                    .arg(&b32)
                    .arg(&ni)
                    .arg(&a)
                    .arg(&save)
                    .arg(&accumulate)
                    .arg(&mut active)
                    .arg(&self.logs)
                    .arg(&log_len)
                    .launch(launch)?;
            }
            std::mem::swap(&mut r, &mut next);
        }
        let mut readouts = self.kc.clone();
        readouts.extend_from_slice(&self.mbon);
        for set in extra {
            readouts.extend_from_slice(set);
        }
        let width = readouts.len();
        let mut features = vec![];
        if width > 0 {
            let indices = self.stream.clone_htod(&u32s(&readouts)?)?;
            let len = u32::try_from(width.checked_mul(b).context("readout length overflow")?)?;
            let width32 = u32::try_from(width)?;
            let mut device_features = self.stream.alloc_zeros::<f32>(len as usize)?;
            // SAFETY: gather indices are valid and the output is width*b entries.
            unsafe {
                self.stream
                    .launch_builder(&self.kernels.gather)
                    .arg(&acc)
                    .arg(&indices)
                    .arg(&mut device_features)
                    .arg(&b32)
                    .arg(&width32)
                    .arg(&inv)
                    .launch(LaunchConfig::for_num_elems(len))?;
            }
            features = self.stream.clone_dtoh(&device_features)?;
        }
        let mut offset = 0;
        let mut take = |count: usize| {
            let mut out = Vec::with_capacity(b * count);
            for s in 0..b {
                out.extend_from_slice(&features[s * width + offset..s * width + offset + count]);
            }
            offset += count;
            out
        };
        let mut out = RunOut {
            b,
            kc: take(self.kc.len()),
            mbon: take(self.mbon.len()),
            extra: extra.iter().map(|s| take(s.len())).collect(),
            stats: None,
        };
        if stats {
            // Fixed blocks produce deterministic partials; only these small summaries
            // leave the GPU, never the full accumulated activity matrix.
            let blocks = nb32.div_ceil(256).min(1024);
            let mut partial = self.stream.alloc_zeros::<f64>(blocks as usize * 5)?;
            // SAFETY: each block owns five output values and strided loops check nb.
            unsafe {
                self.stream
                    .launch_builder(&self.kernels.health)
                    .arg(&acc)
                    .arg(&r)
                    .arg(&mut partial)
                    .arg(&nb32)
                    .arg(&inv)
                    .launch(LaunchConfig {
                        grid_dim: (blocks, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            let partial = self.stream.clone_dtoh(&partial)?;
            let mut values = [0f64, f32::MIN as f64, 0.0, 0.0, 0.0];
            for row in partial.chunks_exact(5) {
                values[0] += row[0];
                values[1] = values[1].max(row[1]);
                values[2] += row[2];
                values[3] += row[3];
                values[4] += row[4];
            }
            let frac = |v: &[f32]| v.iter().filter(|&&v| v > 0.5).count() as f64 / v.len() as f64;
            out.stats = Some(Health {
                frac_active: values[0] / nb as f64,
                max_rate: values[1],
                frac_sat: values[2] / nb as f64,
                settle_delta: values[3] / nb as f64,
                active_kc: frac(&out.kc),
                active_mbon: frac(&out.mbon),
                nan: values[4] > 0.0,
            });
        }
        // Synchronize also for empty readouts without stats, and surface launch errors.
        self.stream.synchronize()?;
        let tp = tape.then(|| GpuTape {
            mu,
            rk,
            b,
            t: cfg.t,
            nacc,
            a,
            identity: self.identity.clone(),
            version: self.version,
        });
        Ok((out, tp))
    }

    /// Discrete surrogate adjoint, returning count-unit gradients in plastic-edge order.
    pub fn backward(&self, tape: &GpuTape, dl_dmbon: &[f32], sur_peak: f32) -> Result<Vec<f32>> {
        ensure!(
            Arc::ptr_eq(&tape.identity, &self.identity),
            "tape belongs to another brain"
        );
        ensure!(
            tape.version == self.version,
            "plastic weights changed after this tape was recorded"
        );
        let b = tape.b;
        let m = self.mbon.len();
        ensure!(dl_dmbon.len() == b * m, "MBON gradient length mismatch");
        let nb = self.n * b;
        let kb = self.kc.len() * b;
        let nb32 = nb as u32;
        let b32 = b as u32;
        let m32 = m as u32;
        let ep = u32::try_from(self.ek.len())?;
        if ep == 0 {
            return Ok(Vec::new());
        }
        let inv = 1.0 / tape.nacc as f32;
        let log_len = self.logs.len() as u32;
        let dl = self.stream.clone_htod(dl_dmbon)?;
        let mut g = self.stream.alloc_zeros::<f32>(nb)?;
        let mut h = self.stream.alloc_zeros::<f32>(nb)?;
        let mut gp = self.stream.alloc_zeros::<f64>(ep as usize)?;
        let mut active = self.stream.alloc_zeros::<u32>(self.n)?;
        let mut work = ActiveCsr::new(&self.stream, &self.wt, self.n)?;
        for step in (0..tape.t).rev() {
            let mu = tape.mu.slice(step * nb..(step + 1) * nb);
            let add_c = u32::from(step >= tape.t / 2);
            // SAFETY: all elementwise arrays have nb entries and mpos is bounded by m.
            unsafe {
                self.stream
                    .launch_builder(&self.kernels.prepare)
                    .arg(&mut g)
                    .arg(&mut h)
                    .arg(&mu)
                    .arg(&dl)
                    .arg(&self.mpos)
                    .arg(&self.input_mask)
                    .arg(&nb32)
                    .arg(&b32)
                    .arg(&m32)
                    .arg(&inv)
                    .arg(&tape.a)
                    .arg(&sur_peak)
                    .arg(&add_c)
                    .arg(&mut active)
                    .arg(&self.logs)
                    .arg(&log_len)
                    .launch(LaunchConfig {
                        grid_dim: ((self.n as u32).div_ceil(4), 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            if ep > 0 {
                let rk = tape.rk.slice(step * kb..(step + 1) * kb);
                // SAFETY: each block owns one gp entry. All post/ek indices were checked.
                unsafe {
                    self.stream
                        .launch_builder(&self.kernels.gradient)
                        .arg(&h)
                        .arg(&rk)
                        .arg(&self.post)
                        .arg(&self.ek)
                        .arg(&mut gp)
                        .arg(&b32)
                        .arg(&ep)
                        .launch(LaunchConfig {
                            grid_dim: (ep.div_ceil(4), 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 4 * b32 * 4,
                        })?;
                }
            }
            self.compact(&self.wt, &active, &mut work)?;
            // SAFETY: each block writes one g row, reading only its own old g values.
            // W^T reads h, a distinct immutable buffer, so no cross-row data race exists.
            unsafe {
                self.stream
                    .launch_builder(&self.kernels.adjoint)
                    .arg(&self.wt.offsets)
                    .arg(&work.cols)
                    .arg(&work.vals)
                    .arg(&work.counts)
                    .arg(&h)
                    .arg(&mut g)
                    .arg(&b32)
                    .arg(&tape.a)
                    .launch(LaunchConfig {
                        grid_dim: (self.n as u32, 1, 1),
                        block_dim: (b32.div_ceil(32) * 32, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        let mut result = self.stream.alloc_zeros::<f32>(ep as usize)?;
        if ep > 0 {
            // SAFETY: each output corresponds to an existing gp entry.
            unsafe {
                self.stream
                    .launch_builder(&self.kernels.finish)
                    .arg(&gp)
                    .arg(&mut result)
                    .arg(&ep)
                    .arg(&self.scale)
                    .launch(LaunchConfig::for_num_elems(ep))?;
            }
        }
        let result = self.stream.clone_dtoh(&result)?;
        self.stream.synchronize()?;
        Ok(result)
    }
}

const KERNELS: &str = r#"
extern "C" __global__ void compact(const unsigned *offsets, const unsigned *cols,
    const float *vals, const unsigned *active, unsigned *cc, float *vv,
    unsigned *counts, unsigned n) {
    unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    unsigned lane = threadIdx.x % 32;
    if (i >= n) return;
    unsigned start = offsets[i], end = offsets[i + 1], count = 0;
    for (unsigned base = start; base < end; base += 32) {
        unsigned e = base + lane;
        unsigned c = 0;
        float v = 0.f;
        bool keep = false;
        if (e < end) { c = cols[e]; v = vals[e]; keep = active[c] || !isfinite(v); }
        unsigned mask = __ballot_sync(0xffffffff, keep);
        unsigned pos = __popc(mask & ((1u << lane) - 1u));
        if (keep) { cc[start + count + pos] = c; vv[start + count + pos] = v; }
        count += __popc(mask);
    }
    if (lane == 0) counts[i] = count;
}
__device__ float reference_log(float x, const float *logs, unsigned len) {
    unsigned idx = __float_as_uint(x) - 0x3f800000u;
    return idx < len ? logs[idx] : (float)log((double)x);
}
__device__ float fi(float mu, const float *logs, unsigned len) {
    if (!(mu > 7.0f)) return 0.0f;
    float m = fmaxf(mu, 7.0f + 1.e-4f);
    return 1.0f / (0.0022f + 0.020f * reference_log(m / (m - 7.0f), logs, len));
}
__device__ float fp(float mu, float peak, const float *logs, unsigned len) {
    if (mu > 7.0f) {
        float m = fmaxf(mu, 7.0f + 1.e-3f);
        float f = 1.0f / (0.0022f + 0.020f * reference_log(m / (m - 7.0f), logs, len));
        return fminf(f * f * 0.020f * 7.0f / (m * (m - 7.0f)), 50.0f);
    }
    float q = 1.0f + fmaxf(7.0f - mu, 0.0f);
    return peak / (q * q);
}
extern "C" __global__ void init_state(float *r, const int *inputs, const float *x,
    unsigned nb, unsigned b, unsigned ni) {
    unsigned z = blockIdx.x * blockDim.x + threadIdx.x;
    if (z < nb) {
        int p = inputs[z / b];
        r[z] = p >= 0 ? x[(z % b) * ni + p] : 0.0f;
    }
}
extern "C" __global__ void forward(const unsigned *offsets, const unsigned *cols,
    const float *vals, const unsigned *counts, const float *r, float *next, float *acc, float *mu, float *rk,
    const int *kpos, const int *inputs, const float *x,
    unsigned b, unsigned ni, float a, unsigned save, unsigned accumulate, unsigned *active,
    const float *logs, unsigned log_len) {
    __shared__ unsigned nonzero[16];
    unsigned i = blockIdx.x, s = threadIdx.x;
    float nr = 0.f;
    if (s < b) {
    unsigned z = i * b + s;
    float v = 0.0f;
    for (unsigned e = offsets[i]; e < offsets[i] + counts[i]; ++e)
        v += vals[e] * r[cols[e] * b + s];
    float old = r[z];
    if (save) {
        mu[z] = v;
        int kp = kpos[i];
        if (kp >= 0) rk[kp * b + s] = old;
    }
    nr = old + a * (fi(v, logs, log_len) - old);
    int p = inputs[i];
    if (p >= 0) nr = x[s * ni + p];
    next[z] = nr;
    if (accumulate) acc[z] += nr;
    }
    unsigned mask = __ballot_sync(0xffffffff, nr != 0.f);
    if (s % 32 == 0) nonzero[s / 32] = mask;
    __syncthreads();
    if (s == 0) {
        unsigned any = 0;
        for (unsigned w = 0; w < blockDim.x / 32; ++w) any |= nonzero[w];
        active[i] = any;
    }
}
extern "C" __global__ void set_plastic(const float *w, const unsigned *slot,
    const unsigned *slott, float *values, float *valuest, unsigned ep, float scale) {
    unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ep) { float v = w[e] * scale; values[slot[e]] = v; valuest[slott[e]] = v; }
}
extern "C" __global__ void gather(const float *acc, const unsigned *idx, float *out,
    unsigned b, unsigned width, float inv) {
    unsigned z = blockIdx.x * blockDim.x + threadIdx.x;
    if (z < b * width) out[z] = acc[idx[z % width] * b + z / width] * inv;
}
extern "C" __global__ void health(const float *acc, const float *r, double *out,
    unsigned nb, float inv) {
    __shared__ double sh[5][256];
    unsigned tid = threadIdx.x;
    double active = 0., mx = (double)(-3.402823466e38f), sat = 0., delta = 0., nan_count = 0.;
    for (unsigned z = blockIdx.x * blockDim.x + tid; z < nb; z += gridDim.x * blockDim.x) {
        float v = acc[z] * inv;
        active += v > 0.5f; mx = fmax(mx, (double)v); sat += v > 400.f;
        delta += (double)fabsf(r[z] - v); nan_count += isnan(v);
    }
    sh[0][tid] = active; sh[1][tid] = mx; sh[2][tid] = sat;
    sh[3][tid] = delta; sh[4][tid] = nan_count;
    __syncthreads();
    for (unsigned d = 128; d > 0; d /= 2) {
        if (tid < d) {
            sh[0][tid] += sh[0][tid + d]; sh[1][tid] = fmax(sh[1][tid], sh[1][tid + d]);
            sh[2][tid] += sh[2][tid + d]; sh[3][tid] += sh[3][tid + d];
            sh[4][tid] += sh[4][tid + d];
        }
        __syncthreads();
    }
    if (tid == 0) for (int k = 0; k < 5; ++k) out[blockIdx.x * 5 + k] = sh[k][0];
}
extern "C" __global__ void prepare(float *g, float *h, const float *mu,
    const float *dl, const int *mpos, const unsigned char *input_mask,
    unsigned nb, unsigned b, unsigned m, float inv, float a, float peak, unsigned add, unsigned *active,
    const float *logs, unsigned log_len) {
    unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    unsigned lane = threadIdx.x % 32;
    if (i >= nb / b) return;
    bool nz = false;
    for (unsigned s = lane; s < b; s += 32) {
    unsigned z = i * b + s;
    float v = g[z];
    int mp = mpos[i];
    if (add && mp >= 0) v += dl[(z % b) * m + mp] * inv;
    if (input_mask[i]) v = 0.0f;
    g[z] = v;
    h[z] = a * fp(mu[z], peak, logs, log_len) * v;
    nz |= h[z] != 0.f;
    }
    unsigned mask = __ballot_sync(0xffffffff, nz);
    if (lane == 0) active[i] = mask;
}
extern "C" __global__ void gradient(const float *h, const float *rk,
    const unsigned *post, const unsigned *ek, double *gp, unsigned b, unsigned ep) {
    extern __shared__ float products[];
    unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    unsigned e = blockIdx.x * 4 + warp;
    if (e >= ep) return;
    for (unsigned s = lane; s < b; s += 32)
        products[warp * b + s] = h[post[e] * b + s] * rk[ek[e] * b + s];
    __syncwarp();
    if (lane == 0) {
        float v = 0.0f;
        for (unsigned j = 0; j < b; ++j) v += products[warp * b + j];
        gp[e] += (double)v;
    }
}
extern "C" __global__ void adjoint(const unsigned *offsets, const unsigned *cols,
    const float *vals, const unsigned *counts, const float *h, float *g, unsigned b, float a) {
    unsigned i = blockIdx.x, s = threadIdx.x;
    if (s >= b) return;
    float v = 0.0f;
    unsigned end = offsets[i] + counts[i], e = offsets[i];
    for (; e + 7 < end; e += 8) {
        float terms[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) terms[j] = vals[e+j] * h[cols[e+j] * b + s];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v += terms[j];
    }
    for (; e < end; ++e) v += vals[e] * h[cols[e] * b + s];
    unsigned z = i * b + s;
    g[z] = (1.0f - a) * g[z] + v;
}
extern "C" __global__ void finish(const double *gp, float *out, unsigned ep, float scale) {
    unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < ep) out[e] = (float)gp[e] * scale;
}
"#;
