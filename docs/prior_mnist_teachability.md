# Prior rounds: MNIST encoding and teachability (summary)

This file summarizes the rounds that came before the current logical/symbolic phase:
(1) an MNIST encoding round, and (2) two "teachability" rounds. The question in every round is
**feasibility**: can the real, fixed FlyWire v783 *Drosophila* mushroom-body (MB) circuit
(ALPN→KC→MBON topology, Shiu et al. 2024 steady-state LIF f–I rate units) be made to carry or
acquire a task? Accuracy relative to CNNs or other baselines is reported only as a
diagnostic. It is never the headline.

Conventions used below:
- **val** = the fixed 6,000-image validation split (600/class, seed 0), drawn from the 60k
  MNIST training set (the remaining 54,000 are train). Val numbers are best-epoch values, and
  hyperparameters were selected on the same split, so they run mildly optimistic.
- **test** = the official 10,000-image MNIST test set. It was used **once per round, for one
  pre-specified primary model only**.
- All circuit numbers use the deterministic steady-state f–I rate surrogate
  (`f = 0` if `g ≤ 7 mV`, else `1000/(2.2 + 20·ln(g/(g−7)))` Hz). They do not come from a
  spiking simulation.

---

## 1. Round 0: MNIST encoding (frozen circuit, trained external readout)

**Question.** Can deterministic feature encodings drive the real ALPN→KC wiring to reach
frontier-level MNIST accuracy?

| component | status |
|---|---|
| Encoder: centre-of-mass centring → wavelet scattering J=2,L=8 (3,969-d) ⊕ J=3,L=8 (1,953-d) = 5,922-d, train-only z-score | fixed, deterministic |
| Interface: K=12 fixed Gaussian projections (d×685/√d) → train z-score → sigmoid → 685 ALPN drive in [0,1] | fixed |
| FlyWire v783 ALPN→KC (5,177 KC × 685 ALPN; 27,848 edges; 329,394 synapses; gain 0.15) | fixed (only 319/685 ALPN columns have outgoing KC synapses) |
| Shiu f–I rate curve | fixed |
| Linear softmax readout on concatenated 12×5,177 KC rates (621,250 params) | **trained** |

**Headline numbers**

| model | val | official test (single pre-registered pass) |
|---|---:|---:|
| Fly circuit, K=12 zcat multiproj, linear readout | **99.20 ± 0.11** (mean ± sample SD, 5 readout seeds; range 99.08–99.33) | **98.96%** (9,896/10,000; Wilson 95% CI 98.74–99.14) |
| Direct scattering z3 linear (no circuit, 19.5k params) | 99.38 | 99.25% (9,925/10,000; CI 99.06–99.40) |
| Direct scattering zcat linear (no circuit) | 99.25 | 99.23% (9,923/10,000) |
| Direct z3 → MLP-512 readout | 99.48 | not run |
| Small CNN / + affine augmentation | 99.35 / 99.58 | not run |

- The 99.33% figure that circulated is the **maximum** of the five seeds. Report 99.20 ± 0.11.
- The test pass came in 0.24 pp below the val estimate and did not reach 99%. The direct
  baselines matched their val numbers.
- The test run used a pre-registered 60k retrain: 27 epochs, cosine schedule, AdamW lr 2e-3,
  wd 0.03, batch 1024, seed 0, standardization recomputed on 60k.

**Controls (val).** Real wiring ≈ rewired or shuffled wiring:
- K=12 multiproj: real 99.22 / column-rewired 99.27 / random-placement 99.12.
- Gabor K=1: real 98.63 / rewired 98.67 / random-placement 98.68.
- An independent auditor run at K=4 gave real 99.02 vs degree-preserving rewire 99.00.
  Train-label shuffle gave 14.15%.
- The KC expansion adds about 1.3 pp over PN-direct readout at K=1 (97.30 → 98.63). Any matched
  sparse rewire gives the same gain, so the effect is generic expansion, not wiring specificity.

**Trained-synapse variants (topology fixed, val).**
- KC→MBON weights + 96→10 readout: 98.43%.
- PN→KC weights: 98.83%.
- Both layers: 98.67%.
- Per-KC bias only: 98.63%.

None of these beat the frozen circuit with a linear readout.

**Verdict.** The encoder and the trained readout do the work. A frozen connectome adds no
measurable accuracy over direct features or rewired wiring.

**Sibling routes from the same portfolio:**
- **Whole-brain LIF route.** The full 138,639-neuron FlyWire v783 Shiu-style LIF (static
  weights) was driven via R1-6 photoreceptors and read out from downstream spike counts with a
  kernel readout. It is feasible and fast, but its best full-split val (97.383%) is below a
  matched raw-pixel kernel readout (97.883%). Directly driven cells account for ≥92.4% of
  spikes. Val-only; no test score is claimed.
- **FlyVision-motif route.** This is an independent reimplementation of a published
  visual-connectome-motif network (80,608 params). The original code and weights are not
  public. Seed-0 ensemble + TTA reached 99.617% val and 99.600% test. A matched-capacity
  conventional CNN ties it (no-aug 99.261 ± 0.019 vs aug 99.556 ± 0.039, 3 seeds), so there is
  no motif advantage.

## 2. Teachability round 1 (only KC→MBON numeric weights plastic, fixed decoder)

**Question.** If the decoder cannot learn, can the circuit itself acquire a task by changing
only the numeric values of existing synapses?

| component | status |
|---|---|
| Interface: z3 scattering (1,953-d) → one fixed Gaussian projection (seed 3000) → 685 ALPN → train z-score → sigmoid | frozen |
| ALPN→KC (27,848 edges), Shiu f–I rate, gain 0.15 | frozen |
| KC→MBON topology (96×5,177; 62,261 real nonnegative edges) | **mask frozen**; no edges added or removed |
| KC→MBON numeric weights `M` (init = real counts × 0.001375; clamp ≥ 0) | **the only trainable tensor** |
| MBON standardization μ, s (pre-training rates, 54k train only) | frozen |
| Decoder `R` 96→10: partition (`i mod 10`), gauss0 (N(0,1)/√96, seed 20261230), gauss1 (seed 20261231); no bias | **fixed, never trained** |

**Digit identity (AdamW oracle, 30 epochs, lr 1e-3, wd 1e-4, val).**

| fixed decoder | pre | best val |
|---|---:|---:|
| partition | 13.60% | 91.77% |
| gauss0 (primary) | 8.57% | **97.00%** |
| gauss1 | 10.02% | 97.17% |

- **Official test (single pass, gauss0 primary): 97.12%** (9,712/10,000). An auditor
  independently re-derived it from raw pixels: val 5,820/6,000, test 9,712/10,000.

**Controls.**
- Frozen weights: unchanged (13.60 / 8.57 / 10.02).
- Shuffled train labels: best 17.97 / 14.82 / 13.82%.
- **Degree-preserving KC→MBON rewire, trained the same way: 93.13 / 97.23 / 97.43%.** The
  real wiring is not required for learnability.
- Lesion of the gauss0 checkpoint: reverting the top 5% most-changed edges gives 97.00 →
  40.95%; top 10% gives 10.00%. Shuffling learned values among real edges gives 9.17%.
- An external trainable linear probe on the *frozen initial* MBON rates already reads 72.27%.
  Learning therefore re-routes existing information to an arbitrary fixed readout. It does not
  create the information from nothing.

**Local learning rule (no autograd).** The rule is error-gated and three-factor: supervised
class error through `Rᵀ` × presynaptic KC rate × local f–I derivative.
- Plain SGD, 120 epochs: 95.73% (gauss0) and 96.28% (gauss1).
- With local momentum + per-edge RMS ("metaplastic" Adam surrogate), 120 epochs: 97.30%.
- An independent random feedback matrix instead of `Rᵀ` **fails** (15.60%).
- For this single plastic layer the rule equals the gradient. It is still a supervised error,
  not a reward or dopamine signal.

**Symbolic and continual follow-ups (val).**
- **Parity (odd/even of digit), fixed 96→2 decoder.**
  - From scratch: 51.65 → 98.45%. Shuffled parity labels: 55.32%.
  - From digit-trained weights: 98.47%.
  - A derived (untrained) parity readout from the digit decoder gives 90.72% zero-shot.
    Fine-tuning brings it to 97.62%, but digit retention drops to 40.88%.
  - Adding a dual-task digit rehearsal term (λ=1) keeps digits at 96.60% with parity at
    96.95%.
- **Sequential 0–4 → 5–9.** Phase A reaches 99.27% on 0–4. After phase B: 98.20% on 5–9 and
  0.0% on 0–4. Forgetting is catastrophic.
- **Two-digit addition mod 10.** A new fixed split-half pair interface was used: ALPN 0–342
  take the left digit and 343–684 the right. Accuracy goes from 10.15% to **best 37.25%**
  (livepartition, 120 epochs). Frozen: 10.15%. Shuffled: 11.13%. Above chance but **not
  solved**.
- **Number-line representational similarity analysis (RSA).** Correlation with |a−b|:
  Pearson r=0.113, permutation p≈0.25. Not significant. The learned code is categorical, not
  ordinal.

**Optimization suggestions from an external LLM consult (exploratory, val-selected, not
tested).**
- Init logit-scale calibration `R ← R/std(zR)`: gauss0 97.22%, gauss1 97.55%.
- Partition over live MBONs only: 96.17%, or 96.95% with calibration (vs 91.77%).
- Label smoothing: 97.38%.
- gauss0+gauss1 logit ensemble: 97.48%.
- KC-rate dropout: 96.88% (no gain).

## 3. Teachability round 2 (robustness, larger plastic subgraph, EWC; val only, no test)

**Multi-seed robustness.** Only the minibatch-order seed varied. Init, decoder, split and
hyperparameters were fixed.

| rule / decoder | n | mean ± sample SD |
|---|---:|---:|
| AdamW, gauss0 | 4 | 96.996 ± 0.034 |
| AdamW, gauss1 | 4 | 97.108 ± 0.074 |
| AdamW, partition | 4 | 91.683 ± 0.238 |
| local metaplastic Adam, gauss0 (120 ep) | 4 | 97.271 ± 0.028 |
| local plain SGD, gauss0 (120 ep) | 3 | 95.800 ± 0.101 |

The auditor checked the arithmetic and raw rows for seeds 1–3 but did not retrain them,
because the compute host was unreachable. Seed 0 was independently reproduced in the round-1
audit.

**Extended MB circuit (exploratory).**
- Circuit: 5,962 cells (ALPN + KC + MBON + 2 APL + 2 DPM), one unrolled recurrent pass, and
  376,440 trainable real edges (6.04× base). ALPN→KC stays frozen.
- Results:
  - Training only KC→MBON in the extended circuit: 96.97%.
  - All-plastic, rec_init=3.0, km_init=0.02: **98.667 ± 0.101** (3 seeds).
  - Shuffled labels: 15.03%.
- Audit caveats:
  - The gain is extra capacity. There is no parameter-matched control and no
    recurrence/MBIN ablation, and the gains were chosen after a val probe.
  - The four real-sign matrices are **sign-initialized, not sign-constrained**. Sign flips:
    MBIN→KC 0/9,251, MBIN→MBON 1/193, ALPN→MBIN 56/280, ALPN→MBON 98/303.

**Full-FlyWire gradient feasibility (measured, not trained).**
- Graph size: 138,639 neurons, 15,091,983 directed edges, 39.97% negative.
- The f32 weights take about 60.4 MB, and one rate-model forward+backward pass costs about
  90.55 MFLOP/sample.
- The blockers are model definition (cell-type dynamics and signs, stability) and spiking BPTT
  cost, not parameter memory.

**Retention without rehearsal (digit → parity, single seed).**
- With a diagonal-Fisher EWC penalty at λ=0.1: parity 95.95%, digit retention 93.98%.
- With no penalty: parity 97.62%, digit retention 40.88%.
- A uniform L2 anchor at λ=0.1 gives parity 95.02%, digits 87.37%. EWC beats it at every
  common λ.

## 4. Honest negatives carried forward

1. A static connectome adds no accuracy over direct features, rewired wiring or matched CNNs
   (all routes).
2. Real KC→MBON wiring is a competent substrate for teaching but not a privileged one: the
   rewire matches or exceeds it.
3. Naive sequential training forgets catastrophically. Retention needs rehearsal or EWC.
4. Mod-10 addition through the split-half pair interface stalled at ≤37.25%. Parity success
   did not extend to compositional arithmetic.
5. Random (non-readout-aligned) feedback fails for the local rule.
6. Remaining limits: rate surrogate, MB subnetwork only, engineered encoder, supervised error,
   arbitrary fixed decoder.

## 5. What carried into the current phase

- **Plasticity contract.** ALPN→KC is frozen. The KC→MBON mask is fixed and only its numeric
  weights train (init = counts × 0.001375, clamp ≥ 0). μ/s are frozen from pre-training
  train-split rates. Both best and final epochs are reported.
- **Fixed Gaussian decoder with calibration.** `R` is N(0,1)/√96 and never trained. The
  init-time temperature calibration `R ← R/std(zR)` from the round-1 consult is now applied
  by default.
- **MNIST pair interface.** The round-1 split-half layout (left image → ALPN 0–342, right →
  343–684) is reused. Its uniform-partner pair set is bit-identical to the round-1 addition
  run.
- **Cache recipe.** The z3 → projection (seed 3000) → ALPN → KC-rate cache is rebuilt from raw
  MNIST with the identical recipe. The shipped gauss0 checkpoint scores 96.98% val on the
  rebuilt cache, vs 97.00% reported (a 1-sample difference).
- **Dual-rail symbolic interface (new in the current phase, not a prior-round artifact).**
  It was introduced because single-image MNIST interfaces cannot express general symbolic
  inputs. Under a single-rail code the all-zeros pattern silences every KC, which caps
  AND/OR/XOR at 254/256.
- **Controls kept as standard.** Frozen weights, label shuffle, degree-preserving rewire, and
  a single test pass only for pre-specified primaries.

## 6. Legacy script map (original file names)

| script(s) | produced |
|---|---|
| `extract_mb.py` | MB connectivity matrices (`mb_graph.npz`) from the FlyWire v783 graph file |
| `prep_data.py`, `make_split.py` | MNIST arrays; fixed 54k/6k split (seed 0) |
| `flylib.py` | encoders, Shiu f–I rate model, MB matrices, linear readouts |
| `exp1.py`, `exp2.py`, `exp3_tta.py`, `diag_features.py` | Gabor/HOG/DoG screening, TTA, feature ceilings |
| `exp_scatter*.py`, `exp_combine.py`, `exp_multiproj*.py`, `exp_mlp_readout.py` | scattering features, K-multiproj sweep, MLP readout, seed variance |
| `train_fly.py`, `train_fly2.py` | KC→MBON / PN→KC / per-KC-bias trained-synapse variants |
| `baselines.py` | pixel-linear, MLP, small-CNN (± aug) baselines |
| `controls.py` | rewire / random-placement / PN-direct / Gaussian-dense controls |
| `final_eval.py` | pre-registered 60k retrain + single official test (98.96%) |
| `prep_inputs.py` | cached z3 → ALPN → KC rate tensor for teachability |
| `teach.py`, `run_controls.sh` | round-1 digit teachability, controls, local rules, consult-suggested tests |
| `analyze.py`, `ensemble_eval.py`, `rsa_numberline.py`, `probe_seq.py` | lesions, external probe, ensemble, RSA, sequential probes |
| `teach_parity.py`, `run_parity.sh`, `run_ewc.sh` | parity, rehearsal, EWC/L2 retention |
| `prep_pairs.py`, `teach_addition.py`, `run_addition*.sh` | split-half pair interface, mod-10 addition |
| `test_eval_once.py` | single teachability test pass (97.12%) |
| `run_seeds_round2.sh`, `summarize_seeds.py` | round-2 minibatch-seed robustness |
| `teach_extended.py`, `probe_ext.py`, `run_extended.sh`, `run_ext_seeds.sh` | extended 5,962-cell circuit |
| `assess_fullbrain.py` | full-FlyWire size/FLOP feasibility counts |

All prior-round compute ran on a single NVIDIA GB10 GPU on the compute host, inside a
PyTorch container.
