# Feasibility report: logical and symbolic task acquisition by a fixed FlyWire mushroom-body circuit

*Phase: logical/symbolic feasibility, completed 2026-12-30. Python reference implementation (`python/reference/`), GPU runs. Reproduction of the symbolic battery with the Rust crate: see [rust_port.md](rust_port.md).*

**Question (primary):** can the real, fixed FlyWire v783 ALPN→KC→MBON circuit, under a declared
interface and plasticity rule, **acquire logical/symbolic mappings beyond digit parity**, and which
constraints decide what is feasible? Success = acquisition from a declared initialization (learning
curve far above frozen/shuffled controls). It does **not** mean beating CNNs or any other model.
Comparisons with baselines are secondary and are not part of the claims here.

Code: `python/reference/`; curated results: `results/python_reference/` (the per-run CSVs are condensed from the original JSONL logs, which included full epoch and step traces). All numbers are **validation
only**. No official MNIST test images were loaded in this phase. Unless stated otherwise, every entry
is the mean ± SD over **3 seeds** (seed = minibatch order + input-noise draw + fixed-decoder draw).

---

## 0. Bottom line (feasibility first)

1. **Most logical functions of explicitly presented symbols are acquired.** With a new declared
   symbolic interface (8 binary variables carried by disjoint sets of real ALPN cell types), only
   the 62,261 KC→MBON synaptic weights change and the 96→C decoder is fixed and never trained. Under
   these conditions the circuit goes from chance to **100%** on AND, OR, XOR, XNOR, 3-bit parity,
   5-input majority, a 2:1 multiplexer, a composed formula `(b0∧b1)∨(b2⊕b3)`, a random 4-input
   truth table, binary→one-of-8 decoding, 2-bit+2-bit addition, 3-bit comparison and equality.
   It reaches **98.6%** on 3-bit+3-bit addition mod 8, and **90.4%** (30 epochs) / **96.0%**
   (200 epochs) on an adapted **ListOps-style depth-1 operator task** (operator token
   MAX/MIN/SUM-mod-8/ABSDIFF + two 3-bit operands → 8-way result). The same circuit also learns
   arithmetic on two clean symbolic digits: (a+b) mod 10 **98.7%**, a+b (19 classes) **97.6%**.
   Frozen and shuffled-label controls stay at chance.
2. **The feasibility boundary is parity order (depth), not the number of inputs.** At a fixed
   budget, 4-bit parity → 99.7%, 5-bit → 79.6% (30 epochs) and 99.7% (200 epochs), and
   **8-bit parity is not acquired** (58.5% at 30 epochs, 70.9% at 200 epochs; train accuracy is
   only about 75%, so this is underfitting/capacity, not overfitting). A random 8-input truth table
   (256 arbitrary entries) does reach 98.8% at 200 epochs.
3. **Which constraint is essential:** the **KC f–I nonlinearity** (the sparse-expansion
   threshold). If it is replaced by a linear KC response, 2-input XOR survives (the MBON
   threshold alone can do OR−AND), but 3-bit parity falls to 73.7%, 5-bit parity to chance,
   addition mod 8 to 59.8% and ListOps-depth-1 to 61.4%. **The specific real wiring is not
   essential.** Degree-preserving rewiring of ALPN→KC keeps all tasks feasible, and so does the KC→MBON
   control (see the erratum below: that control permuted weights within the real KC→MBON edge set; a true
   KC→MBON topology rewire was added and run in the Rust port).
   Random ALPN→KC wiring is in fact *better* on the arithmetic-like tables (ListOps 98.5% vs 90.4%).
   This is consistent with the previous round: the real MB is a competent substrate, not a uniquely
   suitable one.
4. **Implementing a truth table is not the same as acquiring a rule.** When 25% of input patterns
   are held out: AND, majority, XOR, 3-bit parity and equality generalize (97–100%). Arithmetic does
   not: addition mod 8 61.1%, ListOps 37.0%, clean-digit (a+b) mod 10 **15.4%** on unseen digit pairs.
   The circuit stores these as learned lookup tables, not as a transferable addition rule.
5. **With images, perception and composition must happen in the same single plastic layer, and the
   feed-forward circuit then supports only *separable* compositions.** On MNIST digit pairs (prior
   split-half interface):
   - AND/OR of the two parities (94.6%), "both digits <5" (94.0%) and a>b (89.5%) reach the
     interface ceiling set by how well each digit is read (≈90–94%).
   - XOR of parities (76.5%), same/different (83.4%) and sum mod 10 (37.7%, which reproduces the
     previous round's ≤37.25%) stay well below that ceiling.
6. **New feasibility result: a real feedback loop closes much of that gap.** A second pass through
   the **real MBON→KC feedback edges** (10,474 edges, signs fixed to the extracted synapse sign,
   magnitudes plastic) lifts:
   - image XOR-of-parities **76.2% → 90.0%** (ceiling ≈93.8%);
   - same/different **83.5% → 90.1%** (≈ ceiling);
   - sum mod 10 **37.9% → 55.3%** (still not solved).

   Controls: the loop present but frozen at its real weights gives 78.4%; shuffled labels give
   chance; a longer feed-forward schedule (200 epochs) reaches only 82.3% / 86.8% / 38.0%. A
   *rewired* loop gives the same 90.0%. So what matters is **having a plastic recurrent second
   pass**, not the specific real MBON→KC wiring.
7. **A local rule is enough wherever the backprop oracle succeeds.** The no-autograd three-factor
   rule (presynaptic KC rate × local f–I derivative × class error broadcast through the frozen
   readout, with per-synapse metaplastic normalization) matches or exceeds the AdamW oracle on every
   task tested. Examples: 5-bit parity 90.1% vs 79.6%, ListOps 92.1% vs 90.4%, image XOR 78.9% vs 76.5%.
   Caveat: it is still a *supervised* error signal, not an identified dopamine circuit.

The answer to the project question is therefore yes, with qualifications. Beyond parity, the fixed
biological circuit can acquire Boolean logic, composed formulas, multiplexing, comparison,
equality, small arithmetic tables and a fixed-length ListOps-style operator task, provided the
operands are presented explicitly. It cannot acquire high-order parity (≥8 bits) in this setup. It
does not *generalize* arithmetic rules. Composing two image-derived variables non-separably needs a
plastic recurrent pass, which the real MBON→KC loop can provide.

---

## 1. What is fixed vs trained (all experiments)

| component | status |
|---|---|
| ALPN→KC (685×5,177; 27,848 real FlyWire v783 synapse-count edges, gain 0.15) | **frozen** (rewired only in the declared control) |
| KC & MBON units | Shiu steady-state LIF f–I rate curve (θ=7 mV, τm=20 ms, refractory 2.2 ms), frozen; rate surrogate, not spiking |
| KC→MBON topology (62,261 real edges) | **fixed mask**; only the **numeric weights M** are trained; init = real counts × 0.001375; clamp M ≥ 0 |
| MBON standardization μ, s | frozen, from pre-training train-split rates |
| decoder R (96×C) | **fixed Gaussian, never trained**, a new seed per run seed; fixed temperature calibration at init (`R ← R/std(zR)`, previous-round external review item P3) |
| loop experiments only (§4) | real MBON→KC (10,474 edges) or MBON→MBON (1,343) edges; **sign fixed to the extracted synapse sign**, magnitudes plastic, ≥ 0 clamp; T=3 unrolled settling steps |
| optimizer | AdamW lr 1e-3, wd 1e-4, batch 512, cosine schedule; best and final epochs both reported (they differ by ≤0.3 pp almost everywhere) |

**Rebuilt input cache.** The 704 MB cache was not shipped, so it was rebuilt from raw MNIST with
the identical recipe (`python/reference/prep_mnist_cache.py`). The shipped primary `ckpt_gauss0_adam.pt` gives
**96.98%** validation on the rebuilt cache, against the reported 97.00%: a 1/6,000-sample difference
from fp16/kymatio-version numerics. The pipeline is therefore verified.

## 2. Interfaces (declared before training)

**S — symbolic glomerular dual-rail code (new).** The 182 real ALPN cell types (e.g. DA1_lPN) are
shuffled (seed 11) and assigned whole to 16 rails = 8 bits × {bit=1, bit=0}, about 43 ALPNs per rail.
The active rail is driven at 0.9 and the inactive one at 0.1, plus N(0, 0.15) noise per ALPN per
sample. Every pattern therefore has the same total drive, and KC activity is 24% active (the MNIST
interface gives 21%). There are 51,200 noisy train / 10,240 independent noisy validation samples
over all 256 patterns. Clean-digit tasks use the 100 patterns with both nibbles ≤9.
*Interface finding:* with a **single-rail** code (bit=0 → low drive everywhere), the all-zeros
pattern silences every KC. The bias-free circuit then emits a fixed default output, which caps
AND/OR/XOR at 254/256 = 99.22% (`results/python_reference/runs_symbolic.csv`, condition `single_rail`). Silence cannot be mapped to an arbitrary
answer, and this is why the dual-rail code was adopted. (This choice was made after one seed-0 smoke
test and is documented here.)

**P — MNIST image pairs (interface of the prior round).** The left image drives ALPN channels 0–342 and
the right image 343–684, through the fixed z3-scattering projection. Pair set U uses uniform
partners, bit-identical to the previous addition run. Pair set B has 50% same-class partners, for
same/different. 4,501 of 5,177 KCs receive input from both halves.

## 3. Results — symbolic interface S (30 epochs unless noted; `results/python_reference/summary_symbolic.csv`)

Pre-training (frozen) accuracy is at or below chance for every task (e.g. xor2 50.1%, add3x3mod8
12.1%, listops1 10.9%). Shuffled-label rows report the final epoch.

| task (C classes; majority %) | **plastic KC→MBON** | 200 ep | local rule | linear-KC ablation | KC→MBON rewired | ALPN→KC rewired | held-out 25% patterns | shuffled labels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| copy b0 (2; 50) | **100.00** | | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 49.4 |
| AND (2; 75) | **100.00** | | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 75.0 |
| XOR (2; 50) | **100.00** | | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 49.6 |
| majority-of-5 (2; 50) | **100.00** | | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 49.7 |
| equality of two 3-bit numbers (2; 87.5) | **100.00** | | 100.00 | 97.33 ± 0.65 | 100.00 | 100.00 | 97.02 ± 1.49 | 87.5 |
| parity-3 (2; 50) | **100.00** | | 100.00 | 73.71 ± 5.75 | 100.00 | 100.00 | 99.98 | 50.6 |
| 3-bit + 3-bit mod 8 (8; 12.5) | **98.57 ± 0.64** | | 98.92 ± 0.36 | 59.78 ± 0.22 | 98.73 ± 0.45 | 99.94 ± 0.04 | 61.09 ± 3.52 | 13.1 |
| **ListOps-style depth-1** (8; 14.8) | **90.37 ± 2.81** | 96.01 ± 1.33 | 92.12 ± 2.87 | 61.40 ± 0.83 | 90.12 ± 2.34 | 98.45 ± 0.31 | 37.01 ± 4.20 | 13.1 |
| random 8-input truth table (2; 54) | **89.83 ± 0.43** | 98.77 ± 0.24 | 91.56 ± 0.25 | 63.20 ± 1.23 | 89.89 ± 0.57 | 88.99 ± 0.59 | 52.0 (no rule, as expected) | 51.9 |
| parity-5 (2; 50) | **79.59 ± 3.38** | 99.68 ± 0.12 | 90.08 ± 0.94 | 50.49 | 77.38 ± 3.72 | 79.09 ± 3.84 | 47.87 ± 4.81 | 50.1 |
| parity-8 (2; 50) | **58.45 ± 2.10** | 70.96 ± 1.37 | 57.29 ± 1.51 | 52.19 | 53.99 ± 3.16 | 51.04 | 47.45 | 50.2 |

Further main-condition tasks (3 seeds, all from ≈chance): OR 100, XNOR 100, parity-4 99.71 ± 0.07,
formula `(b0∧b1)∨(b2⊕b3)` 100, 2:1 MUX 100, random 4-input table 100, binary→one-of-8 decode 100,
2-bit+2-bit sum (7 classes) 100, 3-bit a>b 99.99. ListOps single-operator subtasks: MAX 100.00,
MIN 100.00, SUM mod 8 97.84 ± 1.17, ABSDIFF 98.76 ± 0.25. The *mixed-operator* task (90.4%) is
harder than each operator alone, so operator-token binding costs accuracy at 30 epochs; most of the
gap closes with the 200-epoch schedule (96.0%).

**Clean symbolic digits (a, b ∈ 0..9; 100 patterns).**

| task | plastic | local rule | KC→MBON rewired | linear KC | held-out 25% digit pairs | frozen | shuffled |
|---|---:|---:|---:|---:|---:|---:|---:|
| left digit identity | 100 | 100 | 100 | 100 | 99.76 | 14.1 | 10.7 |
| XOR of parities | 100 | 100 | 100 | 100 | 94.67 ± 6.67 | 50.4 | 49.2 |
| a > b | 100 | 100 | 100 | 99.07 | 87.67 ± 1.24 | 43.3 | 52.6 |
| same/different (majority 90%) | 100 | 100 | 100 | 95.76 | **79.40 ± 4.83** (below majority) | 50.2 | 90.0 |
| (a+b) mod 10 | **98.71 ± 0.24** | 98.99 | 99.01 | 52.57 | **15.40 ± 3.96** | 9.4 | 8.9 |
| a+b (19 classes) | **97.63 ± 1.09** | 98.21 | 98.27 | 60.98 | **10.83 ± 0.58** | 6.1 | 9.5 |

**Learning curves** (`results/python_reference/figures/fig2_learning_curves.png`; step-level traces in `learning_curves_symbolic.csv`). Median
training samples needed to reach 90% validation:

| task | samples to 90% val |
|---|---:|
| AND/OR, copy | 2–4 k |
| XOR | 8–16 k |
| parity-3 | 33 k |
| equality | 16–33 k |
| addition mod 8 | 131–262 k |
| parity-4 | 131–262 k |
| clean-digit (a+b) mod 10 | 65–131 k |
| ListOps-style depth-1 | ≈0.5 M (1 of 3 seeds within 30 epochs) |
| parity-5 | not reached within 30 epochs (reached within 200) |
| parity-8 | never reached |

The ordering tracks interaction order: higher-order conjunctions need more samples.

**KC lesion (exploratory, 1 seed).** Keeping 1,000 of 5,177 KCs, with weights not rescaled: XOR 100,
parity-3 99.4, parity-5 84.7, addition mod 8 **69.4** (vs 98.6 with all KCs). The
arithmetic-like tables need the KC population. Keeping 50 KCs silences every MBON (no gradient), so
that run measures a lesion, not a smaller circuit; it was dropped from the main plan.

![symbolic battery](../results/python_reference/figures/fig1_symbolic_battery.png)
![learning curves](../results/python_reference/figures/fig2_learning_curves.png)

## 4. Results — MNIST image pairs (interface P; 60 epochs; `results/python_reference/summary_mnist_pairs*.csv`)

| task (majority %) | frozen | **plastic KC→MBON** | 200 ep | local rule | KC→MBON rewired | shuffled labels (final) | approx. ceiling from components | **+ plastic real MBON→KC loop** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| left digit (10) | 10.6 | 95.26 ± 0.72 | | 95.28 ± 0.77 | 95.59 ± 0.58 | | — | 96.72 (1 seed) |
| right digit (10) | 9.3 | 94.22 ± 0.77 | | | | | — | |
| left parity / right parity (50) | 48.5 / 50.9 | 96.97 / 96.64 | | | | | — | |
| AND of odd(a), odd(b) (75.4) | 49.7 | **94.59 ± 0.28** | | 94.68 ± 0.25 | 94.76 ± 0.14 | 74.9 | ≈93.7 | 95.65 (1 seed) |
| OR of odd(a), odd(b) (74.7) | 49.7 | **94.60 ± 0.26** | | | | | ≈93.7 | |
| both < 5 (74.4) | 49.5 | **93.95 ± 0.33** | | | | | ≈93.7 | |
| a > b (55.2) | 53.7 | **89.53 ± 0.33** | | 89.78 ± 0.46 | 89.56 ± 0.34 | 52.4 | ≈90.2 | |
| **XOR of parities** (50.1) | 51.1 | **76.48 ± 1.22** | 82.33 ± 1.35 | 78.85 ± 0.98 | 76.78 ± 1.06 | 49.1 | ≈93.8 | **90.04 ± 0.58** |
| **same/different** (54.8) | 48.4 | **83.44 ± 0.42** | 86.78 ± 0.58 | | 83.53 ± 0.38 | 53.1 | ≈90.2 | **90.10 ± 0.30** |
| **sum mod 10** (10.4) | 10.4 | **37.74 ± 2.43** | 38.02 ± 1.79 | 38.09 ± 2.29 | 39.39 ± 2.47 | 10.6 | ≈90.2 | **55.25 ± 1.95** |
| sum 0–18 (10.3) | 6.8 | 36.34 ± 1.70 | | | | | | |

"Ceiling" = the probability that both component readouts (parities or digit identities) are
correct, from the single-component rows. It is approximate: errors can cancel, which is why AND/OR
slightly exceed it.

**Loop controls (XOR of parities, 3 seeds unless noted):**

| condition | XOR of parities | sum mod 10 |
|---|---:|---:|
| same code path, no loop | 76.23 ± 1.21 | 37.91 ± 2.56 |
| real MBON→KC loop, **frozen** at real weights (only KC→MBON plastic) | 78.44 ± 0.58 | 42.28 (1 seed) |
| real MBON→KC loop, **plastic** (sign-fixed) | **90.04 ± 0.58** | **55.25 ± 1.95** |
| **rewired** MBON→KC loop (per-MBON target permutation, same signed weights), plastic | 90.02 ± 0.57 | 56.23 (1 seed) |
| plastic loop, shuffled labels | 50.3 (final, 1 seed) | |
| real MBON→MBON loop (1,343 edges, gain 0.3), plastic | 85.02 ± 2.65 | |

Attribution caveats for the loop:
- The MBON→KC variant adds 10,474 trainable magnitudes (+16.8%) and reuses the KC→MBON synapses
  in a second pass (T=3 settling steps), so it adds both depth and parameters.
- No parameter-matched non-recurrent control was run.
- The rewired loop performs identically, so the real feedback *wiring* is not what matters.
- The loop gain, T and the MBON→MBON gain of 0.3 were chosen a priori or from one 20-epoch smoke
  test, not tuned.
- Training is backprop-through-time (oracle). No local rule was tested for the loop.

![pairs](../results/python_reference/figures/fig3_mnist_pairs_loop.png)

## 5. What is feasible / not feasible (with this circuit, interface and rules)

| feasible (acquired from chance, controls at chance) | partial | not acquired |
|---|---|---|
| all tested 1–3-input Boolean functions, majority-5, MUX, composed formula, random 4-input table, decoder, comparison, equality, small adders and modular addition of explicit symbols, ListOps-style depth-1 (≥90% at 30 ep, 96% at 200 ep), 5-bit parity with longer training, random 8-input table with longer training; separable compositions of image-derived variables (AND/OR/greater) at the interface ceiling; image XOR and same/different *with* a plastic MBON→KC pass (≈ ceiling) | image XOR/same without a loop (76–87%); image sum mod 10 with a loop (55%) | 8-bit parity (≤71%); image sum mod 10 without a loop (≈38%, also flat at 200 ep); **rule generalization** of arithmetic to unseen operand combinations (15–61%); nested/variable-length ListOps, SCAN, gSCAN (see §6) |

## 6. Standard symbolic benchmarks: what was tested and what needs another interface

- **Tested (adapted, stated as such):** a ListOps-style *depth-1, fixed-length, 2-operand*
  operator task. The operators are MAX, MIN and SUM-mod-8 from ListOps, with ABSDIFF replacing
  MED, and the values are 0–7. This is **not** the ListOps benchmark; it is the largest piece of
  ListOps that fits one feed-forward pass over 8 binary input variables. Logical tasks were
  constructed directly (truth tables), not taken from a corpus.
- **Needs a different interface (not attempted, and the reasons are structural):** real
  ListOps (nested expressions, variable length up to ~2k tokens), SCAN/gSCAN (sequence→sequence),
  CLUTRR/bAbI/RuleTaker-style relational/text reasoning. These need (i) a token-sequence input
  that unfolds over time and (ii) a memory or recurrence that carries intermediate results. The
  feed-forward rate model presents one static 685-d drive. The §4 loop result suggests the real
  MB feedback edges can act as a plastic intermediate stage, which is the natural route (see §8).
- RAVEN/SVRT remain out of scope (they need new visual encoders; see the previous round's
  `benchmark_survey.md`).

## 7. Secondary context (not the success criterion)

The previous round's "no readout gain vs baselines" framing is not used here. For orientation only:
every symbolic task above is trivially solvable by a trained MLP. The point is that a *fixed
biological topology with a non-trainable decoder* can acquire them through synaptic plasticity
alone. The real wiring was again no better than degree-preserving random wiring, and for
ALPN→KC it was worse on the arithmetic tables. That is an attribution finding (the
expansion+threshold architecture, not the specific connectome, carries the feasibility). It is not
the headline.

## 8. Limitations

- Rate surrogate, not spiking. MB subnetwork only (685 ALPN + 5,177 KC + 96 MBON, +MBON→KC/MBON
  edges in §4). No DAN/APL dynamics.
- Supervised error signal (backprop oracle, or the local three-factor rule with readout-matched
  feedback). No reward-only learning was tested.
- The symbolic interface is engineered (an arbitrary but fixed assignment of real ALPN cell types
  to bit rails). It is not an odor code; results may depend on the assignment seed (only seed 11
  was used).
- Validation only. Best-epoch selection on validation is mildly optimistic, but final-epoch values
  are within 0.3 pp in nearly all rows. 3 seeds per configuration. Some loop/KC-lesion controls
  have 1 seed.
- The symbolic battery was run at 30 epochs. A first 60-epoch attempt was aborted because of GPU
  contention (partial rows kept in not used and not committed). The 200-epoch group is a
  pre-declared "extended effort" check for the hard tasks.
- §4 loop runs are exploratory (declared after a 20-epoch smoke test), with no parameter-matched
  control.

## 9. Recommended next experiments

1. **Loop attribution:** a parameter-matched non-recurrent control (+10k free magnitudes on
   existing KC→MBON edges or an equivalent extra layer); T=1 vs T=3; a *local* rule for the loop
   (e.g. an e-prop-style eligibility trace).
2. **A sequence interface for real ListOps/SCAN:** present tokens one at a time to the dual-rail
   ALPN code and carry state through the real MBON→KC loop. Start with depth-2 ListOps-lite
   (3 operands) and report infeasibility honestly if it appears.
3. **Reward-only plasticity** (scalar reward × eligibility, node perturbation) on the symbolic
   battery, to test whether a DAN-like signal suffices for XOR/parity-3/addition.
4. **Robustness:** 3+ assignment seeds for the ALPN-type→rail mapping; glomerulus-grouped rails
   vs random; noise σ sweep.
5. **Rule generalization:** curricula or structured interfaces (e.g. thermometer codes for numbers)
   to test whether *arithmetic rule* acquisition (not lookup) becomes feasible.

## 10. Reproduce

Python reference (GPU recommended; torch, plus kymatio 0.3.0 for the MNIST interface only):

```bash
python python/reference/prep_mnist_cache.py                 # MNIST interface only: rebuild + verify the ~700 MB cache
python/reference/run_job_queue.sh python/reference/jobs/symbolic_battery.jobs 0 4 sym   # symbolic battery (44 jobs)
python/reference/run_job_queue.sh python/reference/jobs/mnist_pairs_loop.jobs 1 3 loop  # loop probes (32 jobs)
python/reference/run_mnist_pairs_battery.sh                 # MNIST pair battery
```

The symbolic battery needs only the committed connectome export. The MNIST batteries need MNIST and
the prior-round split (see `data/README.md`). Compute for the original runs: 2× RTX A6000, about 35 min
wall-clock for all batteries, at most 4 CPU threads per job.

Rust port (CPU; symbolic battery only): `cargo run --release -- bench --suite core` and so on, see
[rust_port.md](rust_port.md).

## Erratum found while porting (2026-12-30)

The control labelled **"KC→MBON rewired"** in §3–§4 (`rewire_kc_mbon` in `python/reference/circuit_core.py`)
does `out[idx[perm], j] = W[idx, j]` over the existing targets `idx` of each KC. That **permutes synapse counts
among each KC's real MBON targets and leaves the topology unchanged**, so it is a *weight-shuffle* control,
not a topology rewire. The **"rewired MBON→KC loop"** of §4 uses the same function, so it permutes the signed
weights among each MBON's real KC targets with the edge set unchanged.

- The conclusion that *the specific real ALPN→KC wiring is not essential* stands: `rewire_pn_kc` genuinely
  redraws presynaptic partners.
- The Rust crate keeps the legacy control as `kc_mbon_shuffle_weights` and adds a true degree-preserving
  topology control, `kc_mbon_rewired`. Its measured results are in [rust_port.md](rust_port.md).
- The loop-wiring claim ("what matters is a plastic recurrent pass, not the real MBON→KC wiring") has
  **not** been tested with a true topology rewire. Read it as "not the specific weight assignment on the
  real edges".
