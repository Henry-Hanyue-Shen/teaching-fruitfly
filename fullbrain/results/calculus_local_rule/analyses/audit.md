# C1 independent audit

Scope: read-only review of `code/tcore2.py`, `code/run_t.py`, `code/enc.py`, their dependencies, and the diff against the extra sprint. No brain/model was executed. CPU checks reconstruct edge permutations only. Paths below are relative to `/tmp/hshen14_fly_calculus_10h_20270101` unless explicit. Structural counts are seed 0; source SHA256 values are in `structural_checks.json`. Audit recommendations use source, structure, train calibration and validation evidence, not sealed outcomes.

## High — H1: PN→KC shuffle disconnects transmitter signs from their source neuron

**Location:** `code/tcore2.py:45-47`, `code/tcore2.py:60-63`.

`pre[pk]` is permuted, but `sgn[pk]` is left at the old edge position. Real ALPN→KC edges include both signs; the original graph has zero neurons with inconsistent outgoing signs. With the implemented seed-0 permutation, **538 edges acquire a sign opposite to their new presynaptic neuron's sign**. Entry-wise preservation of `sgn` is not preservation of transmitter-derived neuron signs. This changes physiology as well as partners and invalidates an unqualified sign-preserving PN→KC control.

**Concrete fix:** permute presynaptic endpoints independently within each source-sign stratum, leaving each edge's count/sign attached to its target slot; assert `sgn == source_sign[pre]` afterwards. If preserving distinct partner degrees is required too, use sign-constrained edge swaps with duplicate rejection (H3). Label the existing arm as the original, sign-inconsistent shuffle; a corrected arm must have a new identity and protocol. Do not silently replace its reported results.

## High — H2: NoBrain does not implement its claimed initial activity/rate calibration

**Location:** `code/tcore2.py:11-17`, `code/tcore2.py:72-74`, `code/tcore2.py:94-119`, `code/tcore2.py:127-128`; `code/run_t.py:62-64`, `code/run_t.py:86-90`.

The header claims two scalar gains match full-brain initial KC rates and MBON activity under the same program. In fact, `gk` stays exactly 1; no target full-brain KC rate is read; the active-KC fraction is hard-coded to .14 for every encoder; `mbon_active` is .62; and only `gm` is calculated. The actual first 512 curves are train-only, but the hard-coded targets are not measured there. The .14/.62 numbers match **trained** extra-sprint seed-0 validation activity (.140403/.618526), not that run's initial validation activity (.042552/.164716). No sealed-data calibration is established by this observation.

Already-recorded initial validation activity (rates > .5 Hz):

| Program / arm | KC active % | MBON active % | Evidence |
|---|---:|---:|---|
| dcode / full seed 0 | 4.255 | 16.472 | extra `out/F1_dcode_s0.json:init_eval.val.health` |
| dcode / NoBrain seed 0 | 13.979 | 72.836 | `out/A_nobrain_s0.json:init_eval.val.health` |
| d1code / full seed 1 | 6.107 | 17.041 | `out/B_full_s1.json:init_eval.val.health` |
| d1code / NoBrain seed 0 | 13.965 | 71.925 | `out/B_nobrain_s0.json:init_eval.val.health` |

Furthermore, `gm = THETA * 1.05 / quantile(drive, .38)` deliberately overshoots the .62 target: actual train-calibration MBON fractions are .726624 for A seed 0 and .721537 for B seed 0. Recorded active-KC means are 36.56/37.67 Hz; no matched full-brain active-KC-rate measurement is stored. Similar global decoder SDs (dcode seed 0: full 10.9195, NoBrain 10.7193) do not equalize sparsity, signal diversity, firing distributions or update magnitudes.

**Concrete fix:** describe the current model as an engineered rank-sparse feed-forward control, rather than an activity-matched full-brain analog. For a separately preregistered matched control, explicitly measure initial full-brain activity and active-KC rates on a specified training calibration subset for each encoder; solve and verify both gains/threshold targets; save targets, achieved rates, indices and gains. Remove the unexplained 1.05 factor, or document and validate a deliberate margin. Keep the current finals and their caveat.

## High — H3: degree preservation is true for edge entries, false for the simulated distinct-neighbor graph

**Location:** `code/tcore2.py:6-10`, `code/tcore2.py:40-47`, `code/tcore2.py:62-63`.

Endpoint permutation allows repeated `(pre,post)` pairs; sparse COO `coalesce()` merges duplicate frozen edges. The original graph has 15,091,983 unique pairs and no self-loops. Seed-0 checks:

| Variant | Duplicate entries across all pairs | Neurons with changed distinct out-degree / in-degree | New self-loop entries | Count-weighted degree changes |
|---|---:|---:|---:|---|
| shuffle_deg | 57,170 | 19,777 / 20,763 | 324 | incoming strength changes at 134,822 neurons; outgoing preserved |
| pnkc_shuf | 487 | 132 / 459 | 0 | outgoing strength changes at 314 neurons; incoming preserved |

Both preserve entry-count in/out degrees exactly. Both preserve the original 62,261 plastic tuples `(pre,post,count,sign)` exactly. `shuffle_deg` also creates **448 frozen KC→MBON entries**, including **57 at already-plastic pairs**: this is not an altered plastic block, but is an additional fixed parallel pathway. The all-pair duplicate count includes those 57 overlaps; `structural_checks.json` separately gives frozen-only duplicates actually merged by COO.

**Concrete fix:** either accurately label these controls as multigraph endpoint shuffles with altered distinct-neighbor degree and strengths, or use directed endpoint swaps that reject duplicates/self-loops and prevent new frozen KC→MBON pairs if that block must remain the sole such pathway. State explicitly whether “degree” means partner count, edge-slot count or synapse-count strength; preserving strengths requires further constraints. Validate the final coalesced representation, not just the pre-coalesced edge list.

## Medium — M1: NoBrain has consequential hand-engineered advantages/differences beyond absent connectome wiring

**Location:** `code/tcore2.py:79-91`, `code/tcore2.py:106-109`, `code/tcore2.py:124-136`; `code/tcore.py:50-72`; `code/run_t.py:137-144`.

NoBrain selects exactly seven distinct ALPN inputs per KC (real mean: 27,848 / 5,177 = 5.379), uses only positive sampled count weights even though real PN→KC signs are mixed, and subtracts a per-example quantile so approximately the top 14% of KCs fire regardless of absolute drive. The `+THETA` term can act as a depolarizing offset if the chosen quantile is below THETA; this is not solely subtractive inhibition. Its 62,261 plastic endpoints are uniformly sampled without replacement, whereas brain endpoints are fixed biological degrees. NoBrain independently solves each gaze at feed-forward steady state and ignores S/R and recurrent carry-over. These are legitimate engineered control choices, but they change conditioning, active feature coverage and input transformations. Their net performance effect cannot be inferred from architecture alone.

**Concrete fix:** retain and label the engineered control, list its exact differences, and avoid attributing a gap specifically to wiring. A more tightly matched auxiliary control should preserve claw/degree/count/sign distributions and use train-calibrated activity targets. For temporal comparisons, supply equivalent dynamics or explicitly restrict the steady-state baseline to static G=1 inputs.

Eta 4,000 versus 32,000 is **not by itself an error**: the same `pre*da` expression does not imply equal effective updates because `pre = KC/100` and `da` contains decoder `1/sd`. The 12 existing selection-only JSONs confirm eta 4,000 maximizes seed-0 mean(val,valood) within the preregistered six-point grid for both encoders. It is the low grid boundary, and A's 4k-vs-8k selection margin is only 0.0163 pp. Report this selection uncertainty; any future symmetric grid expansion must be decided from train/val/valood, not this report's sealed tables.

## Medium — M2: sealed evaluation is exposed before training; no automated test-to-training path found

**Location:** `code/run_t.py:206-214`, `code/run_t.py:150`, `code/enc.py:25-39`.

With `--final`, `init_eval` evaluates and logs all sealed splits **before** training. Training itself indexes only the train range; periodic evaluation uses SELECT = val/valood, returns the last epoch, and never chooses weights using sealed scores. Decoder calibration is rows 0:1024, within the present train range 0:3072; NoBrain auto-calibrates from its first 512 of those rows. `diet.apply` changes training rows only. Encoders transform each curve independently without label access or dataset-wide fitting. Thus no direct sealed-data learning/selection leak was found in this runner, but early exposure creates an avoidable human selection opportunity.

**Concrete fix:** use SELECT for initial/baseline evaluations and permit EVAL only after the final checkpoint is fixed (unless a separately preregistered frozen final is requested). Derive calibration indices from `D['split']['train']` and assert containment, rather than assuming train starts at zero. If NoBrain is reused outside this runner, remove silent first-call calibration and require an explicit train-only calibration call. The trained-readout path returns `final_val`, not its helper's computed `best_val`; no best-test-epoch selection is used here (`run_t.py:171-173`, external `pyexp/fb_core.py:161-173`).

## Medium — M3: the d1-only ablation also doubles replicas and remaps retained features

**Location:** `code/enc.py:44-55`, `code/enc.py:59-69`, `code/enc.py:136-145`.

`dcode` sends d1 ON/OFF through 64×5 = 320 ALPN slots and d2 through the next 310. `d1code` replicates d1 ten times and fills 640 slots. It therefore removes d2 **and** doubles/reassigns d1 inputs to specific ALPNs. For a fixed biological graph, this is not a pure second-order-information deletion. D1 is itself hand-computed finite differencing, not a brain-discovered operation; dcode computes both orders externally.

**Concrete fix:** add a separately named layout-preserving ablation that computes `diff_code` and zeros slots 320:630, preserving all d1 amplitudes and channel identities. Keep the existing reallocation experiment as a distinct intervention. Update `enc.py:8-9`, whose old “values-only unless onoff” summary is stale.

## Medium — M4: topology assertions and checkpoint provenance are incomplete

**Location:** `code/tcore2.py:96-99`, `code/run_t.py:51`, `code/run_t.py:219-229`; `code/tcore.py:25-36`.

NoBrain's `topology_hash()` returns the constructor-cached `self.topo` rather than hashing current `Wpk/ek/em`, so its before/after equality cannot detect a later topology mutation. It also hashes sampled input weights but does not state that this is different from TBrain's actual topology/sign hash. No mutation was observed in the training code; this is a verification gap. JSON is written before the checkpoint, so interruption or name reuse can leave complete-looking JSON with missing/stale predictions. Checkpoints omit explicit row IDs, task order, dataset/source hashes, and NoBrain's Wpk/gains (seed-based reconstruction depends on exact code/data).

**Concrete fix:** hash current structural arrays on each check; separately hash frozen magnitudes if claiming their immutability. Save model-specific calibration/wiring and dataset/task/split row identity. Write checkpoint and JSON through temporary files, with a checkpoint hash/completion marker in the finalized JSON. In a collector, validate row shape, per-head masks, and reproduction of recorded final accuracy; never invent missing predictions. This collector implements those reporting checks and exposes missing coverage.

## Low — L1: shuffle health threshold is almost vacuous; batch aggregation hides worst cases

**Location:** `PREREG.md` H1 health gate; `code/tcore.py:79`, `code/run_t.py:95-99`; external `phase2_p1_hl/code/p1core.py:25-28`, `pyexp/fb_core.py:22`.

The rate nonlinearity is bounded above by 1/T_REF = 454.545 Hz for finite positive drive; current encoders clamp inputs at ≤200 Hz. Thus “max rate <500” does not rule out a dead or saturated shuffled circuit. The runner averages per-batch maxima and NaN flags rather than taking max/any. Existing `chk_shufdeg_frozen` validation is finite with ~2.0% active KCs, but the gate alone cannot certify comparable feature capacity.

**Concrete fix:** aggregate maxima with max and nonfinite flags with any; add preregistered train/validation criteria for active/variable KCs and MBONs and decoder scale. Report health quantitatively even when a control passes.

## Low — L2: unrecognized initialization options silently change meaning in new controls

**Location:** `code/tcore2.py:27-29`, `code/tcore2.py:52-58`, `code/run_t.py:47-50`, `code/run_t.py:187`.

`full`/`mb_only` implement P1Brain initialization modes, but shuffles assign counts regardless of `init`, and NoBrain ignores `--init` entirely. Current audited runs use `counts`, so this did not affect them.

**Concrete fix:** reject `init != 'counts'` for these variants or explicitly implement/document each supported mode; record the effective initialization.

## Prediction saving and unchanged behavior that passed review

- `run_t.py:105-112` traverses each split in row order, puts predictions into global head column `h`, and uses the same logits/argmax as the accuracy routine. Final evaluation overwrites initialization/periodic predictions before saving (`:214`, `:228-229`). Readout evaluation does not overwrite `self.preds`.
- Saved arrays contain all rows, including unlabeled ones. Family/composition reporting must mask each head separately. In the actual family split, derivative/concavity each have 354 labels, monotonicity/extrema each have 384; “354 labelled family examples for every head” is incorrect.
- The standard full/mb_only constructor calls the same P1Brain initialization as the extra sprint. `tcore.py` is byte-identical. Existing `diff_code` is unchanged; the saved diffs contain new d1/permuted encoders, new variant/diet dispatch, prediction saving and paths, not changes to the original difference formula or local rule.
- Gaussian decoder matrices are fixed by the same seed/head procedure (`tcore.py:88-107`); their normalization is arm-specific but train-only. Seed-0 full and NoBrain saved matrices are compared directly in `validation_evidence.json`.
- Structural evidence is reproducible with `CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 workers/codex/audit_structures.py`; validation-only evidence with the same prefix plus `python3 workers/codex/audit_validation.py`.

The final-run aggregation and any requested retrospective family report are in `TABLES.md`, separately from this selection-independent audit. Missing historical predictions are reported as missing; no model was run to fill them.
