# fruitfly-fullbrain — the whole adult FlyWire brain in Rust

This crate takes the study from the 685 → 5,177 → 96 mushroom-body circuit in the repository root to
the **complete FlyWire v783 adult brain**: 138,639 neurons, 15,091,983 directed connections and
54,492,922 synapses, with nothing thresholded. It contains:

- the data pipeline (`ffb convert`, byte-identical to the published derived files) and structural
  analysis (`ffb stats`, `ffb reach`);
- the Shiu et al. (2024) spiking LIF model (`ffb sim`, Brian2-parity tested);
- a mean-field rate model of the whole brain on CPU and CUDA, with the 62,261 KC→MBON synapses
  made **plastic inside the full recurrent brain** (P1): BPTT through all 138,639 neurons and local
  three-factor rules (`ffb p1`);
- Heuristic Learning (an external LLM proposes local rules from validation results) against
  equal-budget CMA-ES over a rule family (`ffb search`);
- the symbolic battery, the Calculus-I graph-property probes, every control arm, evaluation of
  stored checkpoints (`ffb p1-eval`) and table generation (`ffb tables`);
- Lean 4 proofs of the simulator and learning-rule invariants ([lean/](lean/)).

Every number below was produced by this crate on an RTX A6000 (seed 0) unless marked "reference".
"Reference" means the earlier GPU implementation of the same study; its outputs are kept under
[results/reference/](results/reference/) for comparison.

## Results

### 1. The whole brain is loaded, verified and simulated

- `ffb convert` rebuilds the derived graph from the public Shiu/FlyWire files byte-for-byte (MD5
  match). `ffb stats`: 89 weak components (largest 138,113), 2,624 strong components (largest
  135,403), median in/out degree 69/79, inhibitory synapse fraction 0.4037. The 16,933 sensory and
  sensory-ascending neurons reach all 1,409 descending and motor neurons within 2 hops (820 in
  one hop, 589 in two).
- Spiking LIF, sugar GRNs → MN9 (Shiu et al. 2024 notebook set of 21 sugar GRNs at 200 Hz, 1 s,
  30 trials): **MN9 94.37 ± 3.44 Hz** and the contralateral MN9 61.80 ± 4.80 Hz (mean ± trial SD).
  The reference GPU LIF gave 94.23 ± 5.41 and 62.40 ± 4.88 Hz. The Brian2 parity fixtures give
  0 spike mismatches. One simulated second takes about 1 s on 12 threads.
  ([results/phase1/](results/phase1/))

### 1b. The frozen brain as a reservoir (Phase-1 symbolic battery, `ffb battery`)

The whole brain is frozen and only a linear readout is trained. The battery has 31 tasks on the
dual-rail ALPN interface, with 25,600 training and 10,240 validation samples, 2 readout seeds and
30 epochs (final-epoch validation %). Rust / reference:

| task | KC (5,177) | DN (1,299) | central (31,694) | random 5,177 central | mb_only KC | shuffle_deg central | sign_shuffle central | input only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| xor2 | 100.0 / 100.0 | 81.7 / 81.6 | 99.8 / 99.8 | 99.9 / 100.0 | 100.0 / 100.0 | 99.8 / 99.8 | 99.7 / 99.7 | 50.0 / 50.0 |
| parity4 | 84.7 / 84.7 | 68.2 / 68.2 | 98.2 / 98.1 | 85.3 / 85.2 | 92.7 / 92.7 | 97.0 / 97.0 | 92.9 / 92.8 | 50.8 / 50.8 |
| parity5 | 56.8 / 56.8 | 61.7 / 61.7 | 86.4 / 86.5 | 69.4 / 69.4 | 55.2 / 55.2 | 88.5 / 88.5 | 85.7 / 85.7 | 49.4 / 49.4 |
| parity8 | 49.9 / 49.9 | 53.6 / 53.6 | 66.5 / 66.5 | 57.2 / 57.2 | 50.0 / 50.0 | 73.1 / 73.1 | 59.4 / 60.2 | 49.9 / 49.9 |
| random_table8 | 81.7 / 81.7 | 70.3 / 70.3 | 93.3 / 93.2 | 81.4 / 81.2 | 83.4 / 83.4 | 94.2 / 94.2 | 83.1 / 83.1 | 56.5 / 56.5 |
| add3x3_mod8 | 99.0 / 99.0 | 67.2 / 67.2 | 99.6 / 99.7 | 96.4 / 96.4 | 99.8 / 99.8 | 99.3 / 99.3 | 96.8 / 97.0 | 13.3 / 13.3 |
| listops1 | 94.6 / 94.6 | 62.2 / 62.2 | 99.3 / 99.2 | 94.0 / 93.9 | 96.7 / 96.7 | 98.7 / 98.7 | 93.1 / 93.5 | 41.9 / 41.9 |
| digits_sum_mod10 | 99.1 / 99.1 | 63.9 / 63.9 | 99.7 / 99.7 | 98.2 / 98.3 | 99.9 / 99.9 | 99.6 / 99.6 | 94.1 / 95.0 | 11.1 / 11.1 |

- The wide central readout learns more than the trained mushroom body did (parity-5 86.4% vs
  77.7%; parity-8 66.5% vs 59.5%).
- **The gain is not due to the real wiring.** A degree-preserving shuffled connectome does as
  well or better (parity-5 88.5%, parity-8 73.1%). At matched width 5,177, a random central
  sample beats the real KCs (parity-5 69.4% vs 56.8%).
- The sign-shuffled control is in runaway activity (63% of neurons active vs 2.7%; inhibitory
  synapse fraction 0.30 vs 0.40), so it is not a matched-regime control.
- **Nothing generalises to held-out task-relevant input combinations.** With 25% of the relevant
  combinations never trained, xor2, parity-3, add-mod-8 and the digit sums score 0–9% for every
  readout and every variant: systematically wrong, not chance. The held-out split of the old
  mushroom-body study did not hold out task-relevant combinations, so its "Boolean generalisation"
  was an artifact.

Tables, held-out results and activity regimes: [results/battery/](results/battery/).

### 2. The Rust engine reproduces the reference exactly on identical inputs

The task generators use a bit-exact port of NumPy's PCG64 generator, so every stimulus, label,
permutation and parameter-matched neuron sample is identical to the reference runs. Evaluating all
12 reference checkpoints with their stored decoders gives the same accuracies. Over 68
(checkpoint, split) evaluations the largest per-head difference is 0.26 pp (two of 768 calculus
samples); every symbolic evaluation agrees exactly. The CPU and CUDA engines give bitwise-identical
features and gradients ([results/parity/](results/parity/)).

### 3. P1: KC→MBON plasticity inside the full brain (Rust reruns from scratch)

Symbolic battery, sealed test split, accuracy % (seed 0, final weights; reference = earlier GPU
implementation, same data and seeds):

| arm | trainable params | xor2 | parity4 | add3x3_mod8 | listops1 | random_table8 | **mean** | reference mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen brain, fixed decoder (floor) | 0 | 47.8 | 49.9 | 12.1 | 8.9 | 49.1 | **33.6** | 33.6 |
| P1 BPTT, counts init (256 updates) | 62,261 | 68.8 | 53.5 | 25.3 | 22.5 | 53.3 | **44.7** | 43.7 |
| P1 BPTT, randomised magnitudes | 62,261 | 69.3 | 57.9 | 23.7 | 21.6 | 55.1 | **45.5** | 46.5 |
| P1 BPTT, KC→MBON rewired | 56,407 | 66.0 | 55.0 | 24.5 | 22.5 | 56.7 | **44.9** | 45.5 |
| local rule, hand-written `pre·da`, η 1000 (64 updates) | 62,261 | 50.5 | 49.1 | 17.6 | 16.8 | 44.3 | **35.7** | 35.7 |
| local rule, HL-selected (reference search) | 62,261 | 87.3 | 49.9 | 17.5 | 25.3 | 59.1 | **47.8** | 48.4 |
| local rule, CMA-ES-selected (reference search) | 62,261 | 54.1 | 50.0 | 13.0 | 20.6 | 57.8 | **39.1** | 35.8 |
| local rule, HL-selected (Rust search) | 62,261 | 84.7 | 50.2 | 16.9 | 25.9 | 59.3 | **47.4** | — |
| local rule, CMA-ES-selected (Rust search) | 62,261 | 53.1 | 51.4 | 14.8 | 13.5 | 54.3 | **37.4** | — |
| frozen + trained linear readout: all 5,177 KC | 113,916 | | | | | | 86.5 | 86.5 |
| frozen + trained readout: 2,831 random KC (param-matched) | 62,304 | | | | | | 83.6 | 83.6 |
| frozen + trained readout: 2,831 random active neurons | 62,304 | | | | | | 91.5 | 91.4 |
| frozen + trained readout: 96 MBON | 2,134 | | | | | | 47.2 | 47.2 |
| frozen + trained readout: 1,299 DN | 28,600 | | | | | | 66.5 | 66.5 |
| no-brain trained readout of the input | 15,092 | | | | | | 42.1 | 42.1 |

Per-head tables for every split, health statistics and learning curves:
[results/phase2/TABLES.md](results/phase2/TABLES.md). Rust vs reference for every run:
[results/phase2/comparison_with_reference.md](results/phase2/comparison_with_reference.md).

- **P1 works inside the full brain, but weakly.** BPTT through all 138,639 neurons, with a fixed
  random decoder and no trained readout, raises the sealed-test mean from 33.6% to 44.7%. Training
  stays healthy: 0 sign violations, no NaN, 2.7% of neurons active before and after, and MBON
  activity 16–17%. This is far below a frozen brain with a *trained* linear readout of the same
  parameter count (83.6% random KC, 91.5% random active neurons). The information is in the KCs;
  the 96-MBON stage under a fixed decoder, with only about 15 active MBONs, is the bottleneck.
- **The FlyWire synapse counts give no advantage as initial magnitudes.** Randomly permuted
  magnitudes learn as well or better (45.5% vs 44.7%; reference 46.5% vs 43.7%). Permuting MBON
  targets within the KC→MBON block (56,407 edges after merging duplicates) gives 44.9% (reference
  45.5%). On this evidence the KC→MBON topology matters at most weakly, and the counts not at all,
  for these tasks.
- **Heuristic Learning vs equal-budget CMA-ES (10 full-brain evaluations each, validation only).**
  In the Rust rerun, with new proposals from a live LLM proposer, HL again beats CMA-ES:
  - best validation score 0.464 vs 0.394 (reference 0.467 vs 0.398);
  - sealed test of the selected rules 47.4% vs 37.4%.

  The HL winner is again a variant of the three-factor rule, `pre·da/(0.2+pre)` with η 3000,
  decay 0.01 and a cosine schedule (reference winner: `pre·da` with η 8000, decay 0.02, cosine).
  The proposer made 0 tool calls, so it never saw files or test scores. HL acted as a competent
  tuner of a known rule, not as a rule discoverer. Its prompt contained an η-scale hint that
  CMA-ES lacked, and the HL rules raise active MBONs from 16% to 39%, partly exploiting the
  decoder's SD floor.
- **Local rules are more sample-efficient than Adam-BPTT here.** The HL rule reaches 47–48% with
  64 updates; BPTT reaches 44.7% with 256.

### 4. Calculus-I graph-property probe through the plastic brain

Mean over the four heads (derivative sign, monotonicity, number of extrema, concavity), accuracy %.
The rules were selected on the symbolic task and are applied **unchanged**:

| arm | iid | held-out family | held-out parameter | held-out composition |
|---|---:|---:|---:|---:|
| frozen brain, fixed decoder (floor) | 35.9 | 23.5 | 28.0 | 34.0 |
| P1 BPTT (trained on calculus) | 46.7 | 41.6 | 36.2 | 36.1 |
| local rule, hand-written `pre·da` | 62.9 | 45.1 | 39.9 | 44.8 |
| local rule, HL-selected (reference search) | 67.0 | 53.4 | 41.2 | 49.9 |
| local rule, HL-selected (Rust search) | 69.7 | 56.2 | 43.4 | 49.3 |
| frozen + trained readout: all KC | 90.8 | 74.1 | 50.9 | 54.0 |
| frozen + trained readout: random active neurons | 92.8 | 75.4 | 61.7 | 56.1 |
| **no-brain trained readout of the input** | 86.7 | 70.3 | **66.6** | **65.4** |

The HL-selected rule transfers to a task it was not selected on better than the hand-written rule
and BPTT do. All arms still lose 15–25 pp out of distribution, and **no brain arm beats the no-brain
input readout on the held-out parameter or composition splits**. These are graph-property
classifiers of a static population code, not calculus: no derivative rules, limits or integrals are
learned. (Reference values: HL rule 67.8 / 52.4 / 42.8 / 51.2; input readout
86.7 / 70.4 / 66.6 / 65.4.)

### 4b. Calculus-I with a difference encoder: the brain learns and generalises, random wiring does at least as well

A later pre-registered study ([results/calculus_local_rule/](results/calculus_local_rule/)) trains the same
62,261 KC→MBON magnitudes with the local `pre*da` rule and a never-trained decoder, now with a hand-engineered
sensory encoder that supplies first and second spatial differences of the curve (`dcode`), 8 epochs and 2–5 seeds
per arm. It uses the Python/PyTorch study code on top of the reference GPU implementation, not this crate.
Sealed-test OOD mean (family, parameter, composition) over the four heads:

| arm | n | OOD % |
|---|---:|---:|
| full brain, `dcode` | 5 | 84.5 ± 3.5 |
| full brain, `dcode` + diverse training curriculum | 3 | 91.2 ± 1.3 |
| full brain, first differences only + curriculum | 4 | 89.1 ± 0.4 |
| wiring-free random expansion (NoBrain), `dcode` / + curriculum | 5 / 5 | 88.4 ± 0.6 / 94.1 ± 0.5 |
| MB-only circuit, `dcode` | 3 | 71.2 ± 2.6 |
| degree-preserving whole-brain shuffle, `dcode` | 3 | 75.8 ± 1.2 |

- **The full brain learns the heads and generalises OOD** with a local rule and a fixed decoder.
- **A pre-registered connectome contribution over NoBrain is not detected** in any condition (full − NoBrain −1.6 to
  −4.4 pp). NoBrain is an engineered computational control (random claws, global k-WTA, feed-forward), not a
  biologically realisable circuit.
- **The intact brain beats degraded versions of itself**: MB-only +13.3 pp and degree-preserving shuffle +8.7 pp
  (both also change inhibition and activity levels), and it beats linear NoBrain by +7.0 pp overall — although linear
  NoBrain is better on the concavity head.
- **The claim that the brain derives second-order information is not supported**: with first differences only, concavity fails OOD for every
  arm. The diverse curriculum restores part of it (61.6 → 74.7), but not significantly above a linear readout on the
  same input (68.7, p = .36).
- **Four times longer training does not detectably narrow the gap to NoBrain** (−2.8 pp with `dcode`, −3.5 pp with first
  differences only; [follow-up](results/calculus_local_rule/longer_training/)).
- The differencing itself stays in the encoder; the model's own olfactory and visual front ends cannot supply it.

### 5. Spiking validation: the rate-trained weights do not transfer

The BPTT checkpoint was loaded into the Rust Shiu LIF, with all 62,261 KC→MBON weights replaced and
Poisson ALPN input at the rate-model rates (512 sealed-test samples, 300 ms). Spiking MBON rates
are 121 Hz against 10 Hz in the rate model, and the ALPNs fire at 186 Hz instead of the requested
75 Hz. The trained-weight predictions collapse to a single class on **5/5 heads** under both the
fixed and a recalibrated z-score. The reference GPU LIF gave the same picture (121 Hz, 185 Hz, 5/5
constant). The rate → spiking reduction and the input interface must be matched before any
"spiking-validated" claim ([results/spiking/](results/spiking/)).

### 6. Reproducibility notes

- Forward passes, checkpoint evaluations and the low-gain rule (`pre·da`, η 1000: sealed test
  35.7 vs 35.7) reproduce, and BPTT reproduces to about 1 pp.
- Frozen trained-readout controls reproduce exactly for the KC, DN, input and parameter-matched KC
  readouts. The random-neuron readouts differ by up to 0.5 pp on the symbolic task and up to
  4.7 pp on the calculus OOD splits: standardising near-silent neurons is sensitive to float
  summation order.
- High-gain online rules (η 8000 or the 8-term CMA rule) amplify float-level differences. After
  two updates the Rust and reference weights agree to about 1e-5 (summed weights
  399,370.5 vs 399,373.8). After 64 updates per-head accuracies can differ by several pp. The
  reference implementation is itself not run-to-run reproducible here (non-deterministic GPU
  sparse reductions). Repeating it with the same seeds gives:
  - CMA rule: sealed-test mean 38.8% vs its original 35.8% (Rust 39.1%);
  - HL rule: 47.8% vs 48.4% (Rust 47.8%).

  So the Rust values lie within the reference's own spread. The Rust engine is bitwise
  deterministic.
- Single seed throughout; treat differences below about 2–3 pp as noise.

### 7. Lean

51 theorems, with no `sorry` and no custom axioms:
- LIF primitives: refractory spike-count bound, delay ring buffers, the closed-form (v, g) solution
  and a bounded leaky recurrence.
- P1: softplus sign preservation and exact initialisation, projected local updates staying in
  [0, w_max], Euler rate bounds, general finite-horizon scalar BPTT (adjoint = derivative) and
  fixed-decoder identities.

They cover the mathematical model, not floating point, the mean-field reduction or any learning
claim ([lean/](lean/)).

## Not rerun in Rust

These parts of the earlier study are reported only from the reference implementation and were not
rerun here:
- the MNIST reruns (the old wavelet-ALPN drives and the retinotopic photoreceptor interface; MNIST
  is not redistributed);
- the first-pass frozen calculus encoders and the no-brain "P1 analog" calculus controls;
- the BPTT resume run (+5 epochs; reference: validation plateaus at 46% while the training loss
  keeps falling).

Their reference values are collected in [docs/milestone_reference.md](docs/milestone_reference.md).

## Scope and limits

- **Model.** Mean-field rate model of a frozen, sign-fixed connectome; spiking only for the
  Phase-1 checks and the transfer test. No ventral nerve cord, no gap junctions, no
  neuromodulator dynamics, no glia; the lamina is incomplete.
- **Plasticity.** Only the 62,261 KC→MBON magnitudes change. The teaching signal `da` is
  error-coded (it uses the transposed fixed decoder, i.e. weight transport); a rule on the
  valence-only signal `us` did not learn in the reference search.
- **Statistics.** One seed and one fixed decoder per arm; differences of about 2–3 pp are within
  noise. The search budget is 10 brain evaluations per arm. HL's prompt contained an η-scale hint
  that CMA-ES did not get, and CMA-ES starts at η = 1000.
- **Decoder leverage.** The per-MBON z-score floors the SD of silent MBONs at 1 Hz, about 50× gain
  for them; the HL-selected rules raise active MBONs from 16% to about 37–40% and partly exploit
  this. BPTT does not.
- **Tasks.** The symbolic splits contain all 256 patterns (noisy-pattern memorisation, not
  generalisation). The calculus tasks are graph-property classifiers of a static population code —
  no derivative rules, limits or integrals are learned or claimed.
- **Biology.** Nothing here says whether flies learn these tasks or use these rules.

## Quickstart

```bash
cd fullbrain
cargo build --release --features cuda          # or without --features cuda for CPU only
RUST_TEST_THREADS=1 cargo test --release
sh scripts/fetch_data.sh --converter-only      # pinned public inputs, MD5-checked
./target/release/ffb convert --raw data/raw --out data/derived/v783
sh scripts/phase1.sh data/derived/v783         # structure, reachability, sugar → MN9 (≈35 s)
./target/release/ffb p1 --data data/derived/v783 --mb ../data/flywire_mb_v783 --backend cuda \
    --task symbolic --arm rule --epochs 2 --bs 128 --expr 'pre*da' --eta 8000 --decay 0.02 --sched cos
```

All experiment commands are in [docs/reproduce.md](docs/reproduce.md); the model and protocol in
[docs/methods.md](docs/methods.md); data sources, licences and checksums in [DATA.md](DATA.md).

## Layout

| path | content |
|---|---|
| `src/connectome.rs`, `convert.rs` | loader/validator of the derived graph; converter from the public Parquet/CSV/TSV files |
| `src/lif.rs` | Shiu LIF spiking simulator (deterministic, Brian2 parity) |
| `src/rate.rs`, `gpu.rs`, `engine.rs` | full-brain rate model, plastic KC→MBON slots and BPTT adjoint; CUDA engine (feature `cuda`) |
| `src/p1.rs`, `readout.rs` | fixed decoder, BPTT/Adam, local-rule training, evaluation, weight statistics; trained linear readouts |
| `src/rules.rs`, `hl.rs` | rule language + locality audit, parametric family, CMA-ES; HL proposer bridge and equal-budget searches |
| `src/tasks.rs`, `nprng.rs` | symbolic battery and calculus probes; NumPy-compatible PCG64 generator (bit-exact stimuli) |
| `src/exp.rs`, `tables.rs`, `npy.rs`, `sets.rs`, `decoder_rng.rs`, `battery.rs`, `spiking.rs` | experiment runner, tables, `.npz` checkpoints, neuron sets, decoder RNG; Phase-1 frozen battery (`ffb battery`); spiking transfer check (`ffb spike-validate`) |
| `tests/` | unit and integration tests, reference fixtures |
| `results/` | Phase-1 outputs, Phase-2 run JSON and tables, parity against the reference checkpoints, reference tables, the Calculus-I local-rule study (`calculus_local_rule/`) |
| `lean/` | Lean 4 proofs (`lif/`: 24 theorems on LIF primitives; `p1/`: 27 theorems on P1 and the local-rule/BPTT invariants) |
| `scripts/` | data fetch, Phase-1 script |
| `data/sets/` | root-id lists for the sugar → MN9 check |

## Data and attribution

FlyWire v783 connectome (CC BY 4.0): Dorkenwald et al., *Nature* 634, 124–138 (2024); Schlegel et
al., *Nature* 634, 139–152 (2024). LIF model, signed graph and index order: Shiu et al., *Nature*
634, 210–219 (2024) (code MIT). The pinned `flywire_annotations` repository has no licence file;
see [DATA.md](DATA.md). `nprng.rs` adapts NumPy's PCG64/ziggurat algorithms and tables
([NUMPY_LICENSES.md](NUMPY_LICENSES.md)); the battery readout reproduces an ATen reduction order
([ATEN_LICENSE_NOTICE.md](ATEN_LICENSE_NOTICE.md)). A code licence for this repository has not
been chosen yet.
