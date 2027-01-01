# Methods

## Connectome

FlyWire v783 as packaged for the Shiu et al. (2024) model: 138,639 neurons with at least one edge,
15,091,983 directed pairs and 54,492,922 synapses, with no synapse threshold. Neuron order follows
`Completeness_783.csv`; the sign of every edge is the presynaptic neuron's Shiu sign (GABA and
glutamate inhibitory, giving 41,333 inhibitory neurons and an inhibitory synapse fraction of
0.4037). Annotations (super class, cell type, side, …) come from the pinned
`flywire_annotations` table. `ffb convert` rebuilds `neurons.tsv` and `edges.bin` byte-identically
from the public files ([DATA.md](../DATA.md)).

Known omissions: no ventral nerve cord (descending neurons are terminal outputs), an incompletely
reconstructed lamina, no gap junctions, no neuromodulator dynamics, no glia. Predicted
transmitter signs disagree with annotation-derived signs on 186,137 pairs.

## Spiking model (`lif.rs`, `ffb sim`)

Shiu LIF: v0 = v_reset = −52 mV, v_th = −45 mV, τm = 20 ms, τsyn = 5 ms, t_ref = 2.2 ms, 1.8 ms
delay, w = 0.275 mV × signed synapse count, Poisson input of 250·w applied directly to v. Exact
exponential integration at dt = 0.1 ms; step ordering matches Brian2 (0 spike mismatches on the
parity fixtures, `validation/brian_parity.json`). Deterministic per seed and independent of the
thread count.

## Mean-field rate model (`rate.rs`, `gpu.rs`)

- Input: `μ_i = Σ_j W_ij r_j` with `W_ij = sign_j · count_ij · 0.275 mV · τsyn` (mV per Hz).
- Transfer: `r = f(μ)`, the deterministic steady-state LIF f–I curve: 0 for μ ≤ 7 mV, else
  `1 / (t_ref + τm ln(μ / (μ − 7)))`, at most 455 Hz.
- Update: leaky Euler `r ← r + (dt/τm)(f(μ) − r)`, dt = 4 ms, T = 100 steps (400 ms). Input
  neurons are clamped to the stimulus after every step. Features are the time mean of the second
  half (last 200 ms).
- Approximations: no reset of g and no synaptic blocking during refractoriness (rates are
  overestimated near saturation), no fluctuation-driven firing below threshold, delays ignored.

The CPU engine is the reference; the CUDA engine (NVRTC kernels, feature `cuda`) keeps the CSR
summation order and uses the host's `f32` logarithm through a lookup table, so its features and
gradients are bitwise equal to the CPU engine on the full brain (`tests/gpu.rs`).

## P1: plastic KC→MBON synapses inside the full brain

- **Plastic set.** All 62,261 KC→MBON edges of the full graph (KC and MBON = the 5,177 / 96 cells of
  the old mushroom-body model), all excitatory. Magnitudes `w_e = softplus(θ_e)` in synapse-count
  units, initialised at `θ = softplus⁻¹(count)`, so the initial brain equals the Shiu model and
  `w > 0` always (sign preserved). The other 15,029,722 edges, all topology and all signs are
  frozen.
- **Fixed decoder (never trained).** MBON z-score calibrated once on 1,024 training stimuli of the
  arm's initial brain (unbiased SD floored at 1 Hz), then a fixed Gaussian `96 → C` matrix per task
  head (`randn(C, 96) · 3/√96`, seed 4242). Any gain must come from KC→MBON weights acting through
  the full recurrent brain, including the MBON → rest → KC feedback.
- **BPTT.** Manual discrete adjoint through all 100 steps: clamped inputs, frozen Wᵀ, plastic
  edges in both directions, the averaging window. Exact f–I in the forward pass; in the backward
  pass only, the derivative is clipped at 50 Hz/mV and a fast-sigmoid surrogate
  `5 / (1 + (7 mV − μ)/1 mV)²` is used below threshold. The μ tape is f32. Adam (β 0.9/0.999,
  ε 1e-8) on θ, lr 0.7, cosine schedule, batch 128, 8 epochs of 4,096 stimuli (256 updates), plus
  an L2 term on log(w/w0) (1e-3/E, effectively inert).
- **Local rules.** After each full-brain forward pass of a mini-batch, every synapse gets
  `Δw = η · sched · mean_batch rule(pre, post, da, us, w, w0) − decay · (w − w0)`, projected to
  [0, 200]. `pre` = KC rate/100 Hz, `post` = MBON rate/100 Hz,
  `da = Σ_c (onehot − p)_c D[c, m] / sd_m` (error-coded DAN scalar of the MBON's compartment; this
  assumes weight transport of the fixed decoder), `us = D[y, m]` (valence only). Rules are
  expressions over these names only; a static audit (`rules.rs`) rejects anything else and any rule
  without a DAN term.
- **Arms.** Frozen floor; BPTT with counts, randomly permuted magnitudes (`randmag`) or MBON
  targets permuted within the KC→MBON block (`rewire`, duplicates merged: 56,407 edges, not degree
  preserving); hand-written `pre·da` (η 1000); HL-selected rule; CMA-ES-selected rule; frozen brain
  with **trained** linear readouts (KC, MBON, parameter-matched random / KC / active neurons, DN,
  no-brain input) as reservoir controls.

## Tasks

- **Symbolic** (main): the dual-rail ALPN interface of the mushroom-body study (8 bits → 16 rails of
  whole ALPN cell types, seed-11 assignment, 150 Hz × drive, drive 0.1/0.9 + N(0, 0.15)). Five heads
  trained jointly: xor2, parity4, add3x3_mod8, listops1, random_table8. 4,096 train, 1,024 val
  (selection only), 2,048 test (sealed, separate noise draw). With 256 patterns plus noise these
  splits measure noisy-pattern memorisation, not rule generalisation.
- **Calculus-I graph probes:** 33 samples of a function on [−1, 1] encoded as 18 Gaussian rails per
  sample plus signed value rails (685 ALPN, 200 Hz). Four heads: derivative sign at 0,
  monotonicity, number of extrema (0/1/2+), concavity sign. Splits: train 3,072, val 768, and test
  sets iid, held-out families (exp, logistic, softplus, |x|), held-out parameter range and held-out
  compositions (768 each). Half of the samples are jump probes with no label on these heads.
- Both generators use a bit-exact port of NumPy's PCG64 Generator (`nprng.rs`), so the Rust runs use
  the identical stimuli, labels and permutations as the reference runs.

## Heuristic Learning (HL) vs equal-budget search

Every evaluation is one full-brain learning run with the candidate rule (2,048 training stimuli × 2
epochs, batch 128, 32 updates), scored on validation only. The HL proposer is an external LLM
(`codex exec`, read-only sandbox, no tools needed) that sees the rule interface and the history of
(rule, η, decay, schedule, per-head validation accuracy, activity) and returns 4 proposals per round;
every proposal is audited before any brain evaluation. CMA-ES ((μ/μ_w, λ) with λ = 6, σ0 = 0.4,
box-clipped) and random search run over a parametric 8-term rule family plus log η and log decay.
The hand-written rule (η = 1000) is evaluation 0 of every arm. Budget: 10 brain evaluations per
arm. The selected rules are then frozen and re-run on 4,096 stimuli × 2 epochs (64 updates) and
tested on the sealed split, and applied unchanged to the calculus task.
