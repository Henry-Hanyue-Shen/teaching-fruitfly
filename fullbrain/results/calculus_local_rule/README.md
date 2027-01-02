# Calculus-I through the plastic full brain: local rule, fixed decoder, wiring controls

A pre-registered study (2027-01-01) of whether the whole FlyWire v783 brain, with only its 62,261 KC→MBON
magnitudes plastic under a local rule and a decoder that is never trained, learns four Calculus-I graph-property
heads and generalises them out of distribution (OOD), and whether the real wiring contributes compared with
wiring-free and degraded controls.

- **Circuit.** FlyWire v783 full brain (138,639 neurons, 15,091,983 edges) in the mean-field rate model. Topology and
  transmitter signs fixed: the topology hash `1e7dbe02…` (pre, post, sign of every simulated edge) is identical before
  and after every run. Only the 62,261 KC→MBON magnitudes change.
- **Rule.** Local three-factor `pre*da` (pooled presynaptic KC rate × MBON teaching signal), cosine schedule, batch 128,
  η 32k for brain-based arms. The teaching signal is error-coded through the transposed fixed decoder (as in
  [../../README.md](../../README.md) §3).
- **Decoder.** Fixed global-z Gaussian readout of the 96 MBONs, calibrated once at initialisation, never trained.
- **Compute.** PyTorch implementation of the rate model on an RTX A6000; see [Code](#code-and-reproduction).

Everything below is a computational result about this model. Nothing here says whether flies learn these tasks.

## Bottom line

1. **The full brain learns the Calc-I heads with the local rule and a fixed decoder, and generalises OOD.** OOD mean
   (family, parameter, composition) over the four heads:
   - **84.5 ± 3.5** with the `dcode` encoder (5 seeds);
   - **91.2 ± 1.3** with `dcode` plus a diverse training curriculum (3 seeds);
   - **89.1 ± 0.4** with first differences only (`d1code`) plus the curriculum (4 seeds).
2. **The connectome does not beat a wiring-free random expansion** trained with the same rule, decoder and budget.
   The pre-registered H1 decision is **"connectome contribution not detected"** in every condition tested:

   | condition | full brain − NoBrain, OOD (pp) | p |
   |---|---:|---:|
   | dcode | −3.9 | .064 |
   | dcode, concavity head | −9.7 | .007 |
   | NoBrain at the brain's 4.3% initial KC sparsity | −1.6 | .41 |
   | balanced sensory ports | −3.4 | .27 |
   | d1code | −1.9 | .06 |
   | dcode + curriculum | −2.8 | .06 |
   | d1code + curriculum | −4.4 | 2e-6 |

   NoBrain is an engineered computational control (random 7-claw ALPN→KC expansion, global k-WTA sparsity, random
   KC→MBON positions, feed-forward). It is a performance reference, not a biologically realisable alternative circuit.
3. **The connectome is not irrelevant.** The full brain beats two degraded versions of itself and the linear
   control:

   | full brain vs | OOD Δ (pp) | p |
   |---|---:|---:|
   | MB-only circuit (ALPN/KC/MBON blocks only) | +13.3 | .001 |
   | degree-preserving whole-brain shuffle | +8.7 | .003 |
   | NoBrain without the KC nonlinearity (linear) | +7.0 | .008 |

   The MB-only circuit also loses APL and the other non-MB inhibition (KCs 33% active vs 4–14%), and the shuffle
   creates duplicate edges and self-loops; neither arm was η-tuned separately, so these gaps show that intact
   whole-brain regulation matters, not that fine-grained fly circuitry computes the task. Linear NoBrain is not a brain
   variant: the full brain's advantage over it comes from the extrema head (+44.7 pp), and linear NoBrain is *better*
   on concavity (89.4 vs 76.7, p = .002) and derivative sign (93.9 vs 89.4, p = .006).

   Permuting the specific ALPN→KC partners, or which ALPNs carry which input channel, makes no significant difference
   (85.4 and 84.9; 3 seeds each).
4. **Moving computation into the brain: partial.**
   - With first differences only (no d2 input), every arm fails concavity on held-out families (brain 25%, NoBrain
     20%, below chance).
   - The diverse curriculum (`dlo`) makes second-order generalisation appear in the brain: concavity OOD 61.6 → 74.7
     (p = .006), held-out-family concavity 25.1 → 58.1. Same-family extra labels (`moreid`) do nothing, so diversity, not
     label count, is the lever.
   - But the brain is **not significantly better than a linear readout on the same input and curriculum** (concavity
     74.7 vs 68.7, p = .36), and NoBrain is higher still (84.2). The pre-registered claim "the brain derives
     second-order information" is **not supported**.
   - The first differencing itself stays in the hand-engineered encoder: the model's own olfactory and visual front
     ends do not supply it ([analyses/front_end.md](analyses/front_end.md)).
5. **Mechanism (selection splits only).** The full brain's bottleneck is uneven KC-compartment excitation plus
   MBON-side constraints: α′β′ KCs are ~0.1% active; 25–29 MBONs stay flat, 20 of them α′β′-dominated; flat MBONs get
   weak plastic drive against −54 to −75 mV of net frozen (non-KC) input; learned weight changes align with the fixed
   decoder at r ≈ .36, against .76 for NoBrain. Under-use of the d2 channels and a collapse of KC dimensionality are
   ruled out. A local MBON homeostasis rule (81.8 ± 4.7) and rebalanced sensory ports (81.9 ± 3.9) do not fix it.

## Protocol

Pre-registered in [PREREG.md](PREREG.md), with each block written before its new runs. Two exceptions are on
record there: `A_full` s0–2 and `A_mb` s0 were reused from an earlier sprint, and extra seeds for five thin arms were
added after the first seeds' results were known (on n alone). `A_full` s3–4 were launched minutes before the first block
was written and finished after it.

- **Task.** Four heads on curves sampled at 33 points in [−1, 1]: derivative sign at 0, monotonicity, number of
  extrema (0/1/2+), concavity at 0. Dataset reused read-only from the Phase-2 calculus probe
  ([../../README.md](../../README.md) §4): train 3,072, val 768, sealed tests iid / family (held-out exp, logistic,
  softplus, abs) / parameter (held-out amplitude, shift, frequency ranges) / composition (held-out compositions),
  768 each, half of them jump-intervention curves that are unlabelled for these heads.
- **Selection.** Only val and a separate OOD-validation split (`valood`: quartic, Gaussian bump, tanh of a cubic,
  sin + linear drift, disjoint from train and from every sealed split). Sealed tests are evaluated only by the
  pre-registered `--final` runs. OOD = mean(family, parameter, composition).
- **Input encoders** (all labelled as hand-engineered front ends):
  - `dcode`: first and second spatial differences, ON/OFF half-wave, log contrast; 126 channels on 630 ALPNs;
  - `d1code`: first differences only, 64 channels on 640 ALPNs;
  - `*P`: channel→ALPN assignment permuted; `*B`: each channel drives a load-balanced set of ≥1 left + ≥1 right
    KC-connected excitatory ALPNs ([analyses/connectome_coverage.md](analyses/connectome_coverage.md)).
- **Presentation.** 100 steps of 4 ms per stimulus, MBON/KC rates pooled over the last 50 steps.
- **Training.** 8 epochs at η 32k for the brain. An η/epoch check (8k–128k, and 16 epochs; selection splits) found
  nothing better by > 1 pp, so the contingent arm was not run. NoBrain η chosen on a grid with selection splits only.
- **Curricula** (`code/diet.py`, same number of curves and steps). `dlo` replaces the 1,536 unlabelled jump curves
  with labelled random smooth curves (random Fourier sums within the training frequency range, cubic polynomials,
  monotone integrals) and never uses the held-out families. `moreid` adds 1,536 curves from the same training
  families (label-count control).
- **Statistics.** Mean ± sample SD over seeds; Welch tests with seeds as units, unpaired, unadjusted.

## Results (sealed tests; % mean of the 4 heads)

| arm | what | n | valood | family | param | comp | **OOD** | concav. OOD |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A_full | full brain, dcode | 5 | 86.2 | 83.8±10.2 | 91.5 | 78.2 | **84.5±3.5** | 76.7±4.5 |
| A_nobrain | random 7-claw expansion (14% KC), same rule/decoder | 5 | 87.2 | 88.4 | 94.7 | 82.2 | **88.4±0.6** | 86.3±1.3 |
| A_nb043 | NoBrain at 4.3% KC (brain's init sparsity) | 5 | 85.4 | 86.4 | 92.2 | 79.6 | **86.1±2.0** | 85.4±1.0 |
| A_nblin | NoBrain, no KC nonlinearity | 3 | 84.2 | 69.4 | 84.3 | 78.8 | **77.5±1.1** | 89.4±2.3 |
| A_mb | MB-only circuit | 3 | 81.8 | 64.3 | 79.2 | 70.2 | **71.2±2.6** | 74.5±1.9 |
| A_pnkc | full, ALPN→KC partners permuted | 3 | 85.6 | 85.9 | 91.5 | 78.8 | **85.4±1.3** | 82.5±2.5 |
| A_shufdeg | degree-preserving whole-brain shuffle | 3 | 80.5 | 76.0 | 82.5 | 69.0 | **75.8±1.2** | 73.8±8.6 |
| A_dcodeP | channel→ALPN assignment permuted | 3 | 85.2 | 87.5 | 89.5 | 77.8 | **84.9±1.1** | 81.6±2.7 |
| A_fullB | full, balanced 1L+1R ports (H5) | 3 | 84.5 | 80.8 | 88.7 | 76.2 | **81.9±3.9** | 75.4±1.6 |
| A_nobrainB | NoBrain, same ports | 5 | 86.7 | 83.2 | 92.9 | 79.5 | **85.2±1.0** | 88.0±1.7 |
| A_fullH | full + local MBON homeostasis (H7, η_h 1) | 3 | 85.3 | 79.7 | 90.2 | 75.6 | **81.8±4.7** | 75.7±5.7 |
| **A_full_dlo** | **full, dcode + diverse curriculum (H6)** | 3 | 89.4 | 93.3 | 96.1 | 84.4 | **91.2±1.3** | **85.8±1.4** |
| A_nobrain_dlo | NoBrain, same | 5 | 92.5 | 94.1 | 98.9 | 89.1 | **94.1±0.5** | 88.7±0.4 |
| B_full | full, d1code (no d2) | 3 | 86.1 | 80.8 | 89.9 | 80.7 | **83.8±0.6** | 61.6±3.4 |
| B_nobrain | NoBrain, d1code | 5 | 88.0 | 79.6 | 93.1 | 84.5 | **85.7±1.7** | 62.7±4.5 |
| B_mb | MB-only, d1code | 2 | 80.8 | 76.2 | 77.1 | 71.9 | **75.1±1.5** | 48.6±1.8 |
| B_nblin | linear NoBrain, d1code | 3 | 78.7 | 62.5 | 80.0 | 71.2 | **71.2±3.9** | 62.7±3.0 |
| B_fullB | full, d1codeB ports | 3 | 84.9 | 78.1 | 89.6 | 79.2 | **82.3±0.2** | 54.5±1.3 |
| B_nobrainB | NoBrain, d1codeB | 5 | 87.0 | 77.9 | 90.7 | 82.2 | **83.6±1.3** | 58.7±1.9 |
| **B_full_dlo** | **full, d1code + curriculum (H6)** | 4 | 89.6 | 89.2 | 93.4 | 84.8 | **89.1±0.4** | **74.7±2.8** |
| B_full_moreid | full, d1code + 1,536 same-family labels | 2 | 85.6 | 78.1 | 90.5 | 80.8 | **83.1±1.0** | 57.0±2.2 |
| B_nobrain_dlo | NoBrain, d1code + curriculum | 5 | 92.9 | 92.8 | 98.4 | 89.4 | **93.5±0.3** | 84.2±0.7 |
| B_nobrain_moreid | NoBrain + same-family labels | 5 | 87.7 | 78.1 | 93.2 | 84.4 | **85.2±0.9** | 60.2±2.1 |
| B_nblin_dlo | linear NoBrain, d1code + curriculum | 3 | 79.0 | 71.0 | 80.0 | 70.6 | **73.9±7.6** | 68.7±8.7 |
| B_fullB_dlo | full, d1codeB + curriculum | 3 | 88.8 | 85.4 | 92.9 | 84.4 | **87.6±0.6** | 68.9±2.8 |

Per-head and per-split tables with SDs and seeds, selection-only arms, every Welch comparison with 95% CIs, the
retrospective per-family breakdown and the SHA256 of every input: [TABLES.md](TABLES.md) (machine-readable:
[SUMMARY.json](SUMMARY.json)). Cells are rounded from the two-decimal values there.

Key Welch tests (OOD, pp, left − right):

| comparison | difference (pp) | p |
|---|---:|---:|
| A_full − A_nobrain | −3.9 | .064 |
| A_full − A_nobrain, concavity | −9.7 | .007 |
| A_full − A_nb043 | −1.6 | .41 |
| A_full − A_mb | +13.3 | .001 |
| A_full − A_shufdeg | +8.7 | .003 |
| A_full − A_nblin | +7.0 | .008 |
| A_full − A_pnkc | −0.9 | .63 |
| A_full − A_dcodeP | −0.4 | .82 |
| A_fullB − A_full | −2.6 | .40 |
| A_fullH − A_full | −2.7 | .45 |
| A_full_dlo − A_full | +6.7 | .010 |
| A_full_dlo − A_nobrain_dlo | −2.8 | .058 |
| B_full − B_nobrain | −1.9 | .062 |
| B_full_dlo − B_full | +5.3 | 5e-4 |
| B_full_dlo − B_full, concavity | +13.1 | .006 |
| B_full_dlo − B_full_moreid, concavity | +17.7 | .005 |
| B_full_dlo − B_nobrain_dlo | −4.4 | 2e-6 |
| B_full_dlo − B_nblin_dlo, concavity | +6.0 | .36 |
| B_nobrain_dlo − B_nobrain_moreid | +8.3 | 7e-6 |
| B_fullB_dlo − B_full_dlo | −1.5 | .03 |
| B_fullB_dlo − B_nblin_dlo, concavity | +0.2 | .97 |

## Pre-registered decisions

| hypothesis | verdict |
|---|---|
| **H1** connectome > NoBrain on dcode | **Not detected**: full < NoBrain. It is > mb_only, shufdeg and nblin, and ≈ pnkc and dcodeP. |
| **H2** brain derives 2nd order from d1 | **Not supported**: concavity falls for all arms (full 61.6 vs NoBrain 62.7). |
| **H3** stability | Full-brain held-out-family accuracy is seed-unstable (SD 10.2); NoBrain is stable (1.9). The curriculum stabilises the brain (B_full_dlo OOD SD 0.4). |
| **H4** working memory | Noiseless probes decode even from ~0 Hz residuals (mb_only still gives 68–84% at 0.001 Hz), so probe accuracy exaggerates memory. The robust finding: the **full brain sustains ~10 Hz MBON activity for ≥ 400 ms after stimulus offset, while mb_only falls to 0** within 200 ms — non-MB recurrence. The untrained brain already does this (10.0 Hz at 400 ms), so the trace is structural, not learned; no shuffle control was probed. In the trained brain (A_full_s3) at 400 ms, MBON probes give 68/77/77/74% vs mb_only 38/57/60/42%. KCs are silent in both ([memory/](memory/)). |
| **H5** port mismatch explains the gap | **No**: A_fullB −2.6 (n.s.), B_fullB −1.5 (p = .03). |
| **H6** curriculum | **Yes for the brain** (+5.3 to +6.7 OOD; +13 concavity), by diversity rather than label count. NoBrain gains about as much with dcode (+5.7) and more with d1code (+7.8; concavity +21.5 against +13.1). The difference in gains was not tested. Caveat registered in advance: `dlo` moves train closer to valood (nearest-neighbour distance .065 → .033), so part of the gain is coverage. |
| **H7** local MBON homeostasis | **No gain** (81.8 ± 4.7 vs 84.5). |
| Brain-derived concavity vs linear on the curriculum | **Not supported** (+6.0, p = .36). The balanced-port variant B_fullB_dlo (selected from a single-seed screen) regresses as predicted: 87.6 ± 0.6 OOD, concavity equal to the linear control (+0.2, p = .97). |

**Later follow-up (H8, pre-registered separately): four times longer curriculum training.** The gap to NoBrain is **not shown
to narrow**: −2.8 pp at 32 epochs with `dcode` (p = .001) and −3.5 pp with `d1code` (p = .003). On concavity from first
differences the 32-epoch brain is above the linear control (79.1 vs 69.2, p = .014, a narrow pass), but NoBrain is higher
still (85.9), so this is not an advantage of the wiring. Details: [longer_training/](longer_training/).

## Mechanism and supporting analyses

All on train/val/valood only; no sealed split was used.

- **Connectome coverage** ([analyses/connectome_coverage.md](analyses/connectome_coverage.md)). 53% of ALPNs make no
  KC synapses, and ALPN→KC wiring is 98% ipsilateral. KC→MBON fan-in is skewed 50×, and 33% of MBON input is frozen
  non-KC input. The structural projection rank is 8 vs 93 for NoBrain. This analysis produced the balanced-port map
  used in H5.
- **Function** ([analyses/mechanism.md](analyses/mechanism.md); it reproduced every recorded val/valood accuracy with
  0.000 pp discrepancy). KC response dimensionality is only slightly lower than NoBrain's (PR 7.3 vs 8.1). The full
  brain has more concavity-selective KCs (904 vs 378), but they reach fewer MBONs: 59/96 MBONs have access to ≥ 5
  such KCs of each sign, vs 96/96 in NoBrain. Flat MBONs sit at net −48 to −60 mV: frozen inhibition outweighs their
  weak plastic drive. Weight drift is 10× NoBrain's but aligns worse with the fixed decoder. Ablating the d2 channels
  costs concavity equally in brain and NoBrain (3.1 vs 3.7 pp).
- **Concavity from first differences** ([analyses/d1_search.md](analyses/d1_search.md)). Most nonzero cases require
  comparing the magnitudes of two same-sign first differences: 249 of 648 differ by < 1.25×, a gap of < 3 Hz in the
  log code. The brain gets 76% of those right, NoBrain 89%. Temporal ON/OFF presentation programs failed in screens
  (concavity 61–64). A linear model on the same d1 input reaches 80–84 valood concavity, which is why the linear
  control decides the H2/H6 derivation claim.
- **Sensory front ends** ([analyses/front_end.md](analyses/front_end.md)). The antennal lobe ignites all-or-none under
  ORN drive, and visual input never reaches the KCs in this rate model. The differencing must stay hand-engineered.
- **Learning traces** ([learning_trace/](learning_trace/), a later descriptive follow-up). Recorded epoch by epoch, the
  curriculum-trained brain (3 seeds) learns later than NoBrain (5 seeds) and has more example-level forgetting on every
  head. Step size differs between the two, so this is not attributed to the wiring.
- **Code audit** ([analyses/audit.md](analyses/audit.md)). Independent review of the controls before the finals. Its
  findings are the limits listed below; it also flagged that the runner
  scored (and logged) the sealed splits before training (M2). That was fixed at 04:25, after 18 finals had run: A_full
  s3–4, A_mb s1–2, A_nobrain s0–4, A_pnkc s0, A_shufdeg s0, B_full s0–1 and
  B_nobrain s0–4. The four reused finals came from the same older runner. The audit found no path from
  those scores into training or selection.

## Limits

- NoBrain is an engineered rank-sparse expansion, not a wiring-only ablation, and it is not activity-matched at
  initialisation. A_nb043 partly addresses this; a degree-matched random graph is still missing.
- `pnkc_shuf` keeps edge signs while changing the source neuron. The shuffles create duplicate edges (merged, synapse
  totals preserved).
- Seeds are few (2–5). Many tests; p-values are unadjusted.
- The `dlo` curriculum changes the train/valood overlap.
- The rate model has no noise, adaptation or graded transmission.
- The encoder does the first (and, in `dcode`, the second) spatial differencing.
- The MB-only and shuffle arms use the brain's η (32k) without separate tuning; MB-only also lacks APL inhibition.
- These are graph-property classifiers of a sampled curve. No derivative rules, limits or integrals are learned or
  claimed.
- A teaching signal routed through the transposed fixed decoder is a modelling choice, not a measured fly signal.

## Next steps (ranked)

1. **Curriculum × brain.** Done for one setting: 32 epochs do not detectably narrow the gap
   ([longer_training/](longer_training/)). Still open: a retuned or warmed-up learning rate for the brain, whose weights
   move far in the first epoch ([learning_trace/](learning_trace/)).
2. **Revive the silent α′β′/MBON compartments with a local rule.** MBON-bias homeostasis was not enough; try KC-side
   intrinsic gain or dopamine-gated plasticity, selected on the val splits.
3. **A wiring-only NoBrain** (same claw and degree distributions, random partners) to separate "structure" from
   "engineered k-WTA".
4. **Add noise, adaptation and graded synapses**, then retest in-brain front-end differencing and the H4 memory trace
   under noise.

## Files

| path | content |
|---|---|
| [PREREG.md](PREREG.md) | the pre-registration, block by block, with registration times |
| [TABLES.md](TABLES.md), [SUMMARY.json](SUMMARY.json) | all per-arm, per-head and per-split tables, Welch tests, family breakdown, input SHA256s (`code/collect.py`) |
| `runs/` | one JSON per run (154): arguments, topology hash before/after, initial and final evaluation per split and head, training history, weight statistics. 92 are pre-registered finals (`args.final = true`); the rest are selection-only (η grids `sel_*`, health checks `chk_*`, d1 screens `w56b_*`). `F1_dcode_s0–2` and `F2_mbonly_dcode_s0` are the reused finals counted as A_full s0–2 and A_mb s0 |
| `ckpt/` | learned KC→MBON weights `w`, initial weights `w0`, plastic edge indices `ek`/`em`, MBON bias and the fixed decoder of every final run (`.npz`, 92 files) |
| `memory/` | H4 delay-period probes (full and mb_only at initialisation; trained A_full_s3) |
| `analyses/` | connectome coverage, mechanism, d1-only search, front-end feasibility and code audit reports, with their compact data |
| `longer_training/` | the 32-epoch follow-up: pre-registration, results, run files and analysis |
| `learning_trace/` | per-epoch traces of the curriculum arms: summary, per-epoch table, observer code and schema |
| `code/` | the study code and the command of every run ([COMMANDS.md](code/COMMANDS.md)) |

## Code and reproduction

`code/` holds the Python/PyTorch study code: `run_t.py` (runner), `tcore.py` / `tcore2.py` (full-brain engine
extensions, wiring controls and NoBrain), `enc.py` (dataset splits and encoders; `bal126.json` is the balanced
port map), `diet.py` (curricula), `valood.py` (OOD-validation split), `memprobe.py` (H4), `collect.py` (aggregation
and statistics; `test_collect.py`, 15 tests). [code/COMMANDS.md](code/COMMANDS.md) lists the exact command of
every run, reconstructed from the arguments stored in its JSON.

The code runs on top of the earlier Python/GPU reference implementation of the full-brain rate model (`p1core`,
`fb_core`, `rules`, `data_encoders`), which is not part of this repository (see
[../reference/](../reference/)), and its paths point to the original study workspace. It documents the protocol
exactly but is not runnable from this repository alone; the Rust crate does not implement these arms. To regenerate
the tables from the committed runs and checkpoints, point `collect.py --workspace` at a directory holding `out/`
(= `runs/`) and `ckpt/`, and `--dataset` at the calculus dataset.
