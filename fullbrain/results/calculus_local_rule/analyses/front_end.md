# W56: can the fly's own sensory circuitry supply the difference code?

2027-01-01, 03:48 to 04:37 EST, GPU 1, one job at a time. Connectome unchanged (hash `1e7dbe02...`).
Only train, val and valood were used. No sealed split was scored and `--final` was never passed.

## Answer: NO, not in a form that reaches the mushroom body in this model
- **Olfactory (ORN clamp, ALPNs dynamic): no.** The antennal lobe behaves as an all-or-none switch. Any effective ORN drive
  ignites ~80% of ALPNs and KCs into a self-sustained state that persists after the input is removed. The curve rides on top as
  a ~1 Hz modulation. ALPN and KC responses stay value-like, not difference-like.
- **Visual (photoreceptor clamp): partial differencing, but it never arrives.** Responsive medulla cells do show centre-surround
  opponency. However, 0 to 1 KCs and 0 MBONs vary with the stimulus.
- **Trained probes:** the best KC OOD-val from either front end is 60.6 (noiseless), against 66.3 for the existing value code and
  83.9 for `dcode`. With 1 Hz noise the best is 66.7, level with the value code (66.0) and far below `dcode` (85.7).
- **Step 3 (plastic run) was not done.** Its condition, "only if step 2 is promising", was not met. So this report has no
  plastic-learning result for these front ends. The go/no-go was my judgement; I set no numeric threshold beforehand.

## What was done
No new brain class was needed: `P1Brain.run(w, in_idx, X)` clamps only `in_idx`, so passing ORNs or photoreceptors leaves the
ALPNs dynamic. Settings are T=100 steps of 4 ms with the rate averaged over the last 50, as for `dcode`.

Hand-engineered parts (all in `fe.py`):
- `orn_val`: 33 samples -> 33 glomeruli, rate = rmax*(y+1)/2. The glomeruli are those with the strongest ORN->ALPN->KC path by
  synapse count. Their order is alphabetical (arbitrary); `_1` and `_2` are random orders.
- `orn_pop`: as above, but ORNs within a glomerulus are tuned to different values.
- `pnval_val`: matched control, the same values clamped on the PNs of the same glomeruli (antennal lobe bypassed).
- `vis_lum` (stripe luminance = value), `vis_fill` (lit below the graph), `vis_line` (bright line), same image to both eyes.
  Retinotopy is a PCA plane of Mi1 positions; R1-6 inherit positions through L1-3 -> Mi1/Tm1/Tm2. 8,856 of 10,582 mapped.
- Rescue variants that bypass more of the eye: `lam_*` clamps L2+L3, `med_*` clamps Mi1+Tm1+Tm2.

Probes are ridge, trained on 1,536 labelled train curves, lambda by 5-fold CV inside train, scored on val (384) and valood (768).
"Noisy" adds independent 1 Hz Gaussian noise to every rate, because noiseless rates let a probe read arbitrarily small signals.

## 1. Feasibility at init (256 val curves)
"Varying" = across-curve sd > 0.5 Hz. There are 5,177 KCs and 96 MBONs.

| clamp | KC active | KCs varying | their mean sd (Hz) | MBONs varying |
|---|---:|---:|---:|---:|
| ALPN static, 200 Hz | 2.1% | 1401 | 5.1 | 33 |
| ALPN dcode, 200 Hz | 4.1% | 1459 | 9.9 | 25 |
| PN value control, 200 Hz | 2.7% | 461 | 6.3 | 20 |
| ORN value, 0.25 and 0.5 Hz | 0% | 0 | - | 0 |
| ORN value, 10 Hz | 79% | 107 | 0.7 | 0 |
| ORN value, 50 Hz | 80% | 2105 | 0.9 | 11 |
| ORN value, 200 Hz | 81% | 3628 | 1.2 | 32 |
| photoreceptors, 3 images, up to 400 Hz | 0% | 0-1 | - | 0 |
| L2+L3, 3 images, 200 Hz | 0% | 0-2 | - | 0 |
| Mi1+Tm1+Tm2, 3 images, 200 Hz | 6-71% | 4033-4087 | 15-30 | 80-81 |

- **ORN rates of 1-3 Hz** sit at the ignition threshold. Large KC variance there has participation ratio 1.0, i.e. one
  dimension, consistent with when or whether each curve ignites. It is not a curve code.
- **Ignition is self-sustained.** After 400 ms of ORN input and 800 ms of silence, mean KC rate stays at 120.4 Hz whether the
  drive was 2, 10 or 200 Hz, and across-curve sd falls below 0.01 Hz. With the ALPN clamp, activity returns to 0.
- **The medulla clamp at 200 Hz** reaches KCs only by triggering similar widespread activity (participation ratio 1.0, unsettled).
- **Visual anatomy is thin:** 427 KCs get any visual-projection input, 230 get >= 26 synapses (about what one 200 Hz input needs
  to cross the 7 mV threshold). Most KCs with >= 10 such synapses are KCg-d.

## 2. Information test
mean4 = mean accuracy of the 4 heads (%). sign = sign of d1 at x=0. rho = Spearman for |d1| at x=0. R2 = regression of the curve's
d1 and d2 at all positions. The last four columns are valood.

| features | val mean4 | valood mean4 | valood mean4, noisy | sign | rho | R2 d1 | R2 d2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw 33 values, no brain | 70.0 | 48.2 | 57.3 | 77.7 | -0.02 | 1.00 | 1.00 |
| random ReLU expansion, no brain (dense, 3 seeds) | 86.2 | 55.9 | 61.3 | - | - | 0.87 | 0.84 |
| ALPN static -> KC | 90.1 | 66.3 | 66.0 | 76.6 | 0.78 | 0.66 | 0.46 |
| **ALPN dcode -> KC** | **99.0** | **83.9** | **85.7** | **93.4** | **0.86** | 0.86 | 0.83 |
| ALPN d1code -> KC | 96.6 | 83.1 | 84.5 | 95.9 | 0.96 | 0.88 | 0.78 |
| PN value control -> KC | 88.7 | 57.7 | 65.3 | 77.1 | 0.81 | 0.88 | 0.71 |
| ORN value 200 -> ALPN | 84.3 | 62.2 | 65.5 | 81.3 | 0.65 | 0.98 | 0.96 |
| ORN value 200 -> KC | 90.2 | 58.9 | 65.2 | 73.6 | 0.65 | 0.99 | 0.97 |
| same, random order 1 / 2 -> KC | 89.0 / 88.6 | 55.1 / 60.6 | 66.7 / 66.6 | 78.6 / 73.2 | 0.52 / 0.60 | 0.95 / 0.99 | 0.83 / 0.97 |
| ORN pop 200 -> KC | 92.2 | 59.9 | 59.8 | 77.7 | 0.77 | 0.99 | 0.94 |
| vis_lum 400 -> lamina | 86.0 | 61.2 | 64.2 | 79.7 | 0.80 | 0.99 | 0.92 |
| vis_lum 400 -> medulla | 85.9 | 65.2 | 65.8 | 81.9 | 0.82 | 0.94 | 0.90 |
| vis_fill 400 -> medulla | 87.6 | 63.7 | 62.9 | 74.9 | 0.77 | 0.92 | 0.74 |
| photoreceptors -> KC (best of 6) | 52.0 | 54.2 | 53.6 | 63.5 | 0.26 | 0.04 | 0.05 |
| L2+L3 -> KC (best of 3) | 52.9 | 59.7 | 53.6 | 63.8 | 0.19 | -0.08 | -0.02 |
| Mi1+Tm1+Tm2 -> KC (best of 3) | 67.0 | 57.9 | 54.7 | 78.2 | 0.67 | 0.37 | 0.24 |
| always guess train majority | 45.6 | 53.7 | | | | | |

("Best" rows take the best value per column, which flatters those front ends.)

- **High R2 for d1 is not evidence of differencing.** Differences are linear in the values, so the raw curve scores 1.00. The
  useful tests are the gain over the input and over a random expansion.
- **ORN -> KC beats the raw values but not the controls.** It is similar to the PN value control and the random expansion, and
  below static when noiseless. The gain is what a generic nonlinearity gives.
- **The ORN signal is fragile at the MBONs:** for `orn_val` at 200 Hz, 1 Hz noise cuts MBON val mean4 from 84.8 to 61.1;
  for `dcode`, from 92.0 to 89.9.
- **Medulla is 4-9 points above the noiseless random expansion on valood**, but well below `dcode`.
  With 1 Hz noise the gap mostly closes (59.8-65.8 vs 61.3). One deterministic run, no CI.

## 3. Mechanism: do cells difference neighbouring samples?
Each sample was nudged by +/-0.1 around 8 base curves. DC ratio = |sum J| / sum|J|: 1 = pure value cell, 0 = pure differencer.

| stage | median DC ratio | share < 0.3 |
|---|---:|---:|
| ORN value 200 -> ALPN | 0.93 | 8% |
| ORN value 200 -> KC | 0.97 | 0.1% |
| PN value control -> KC | 0.59 | 7% |
| vis_lum 400 -> lamina | 0.96 | 3% |
| **vis_lum 400 -> medulla** | **0.39** | **35%** |
| L2+L3 lum 200 -> medulla | 0.49 | 31% |

- **Medulla:** the mean profile is a positive centre about one sample wide with a broad negative surround (-5% to -8% of peak per
  sample at lags 2-4). This comes from the wiring, given my hand-drawn retinotopic stimulus.
- **Antennal lobe:** no sizeable opponency. Glomeruli also have no natural "neighbouring x", so even strong lateral inhibition
  there would not give spatial differences without a hand-chosen order.

## Caveats
- **This is a verdict on the model, not on real flies.** The model has no spontaneous activity, graded transmission, adaptation
  or synaptic depression. I think these omissions plausibly drive both the ignition and the visual silence; I did not test that.
- **Photoreceptor signs look wrong in the dataset.** Real photoreceptors are histaminergic (inhibitory). Here 6,532 of 7,932 R1-6
  are excitatory and 1,123 inhibitory. L1 is inhibitory, so with no tonic activity its ON pathway is silent. Signs were kept.
- The eye map is a flat approximation and 16% of photoreceptors were unmapped and left silent.
- Not tested: temporal stimuli, other glomerulus selections, gain changes, or nonlinear probes.

## Recommendation to the lead
1. Keep the differencing in the encoder and keep labelling it hand-engineered. Do not claim the fly's front end supplies it.
2. Do not spend GPU time on a plastic run with ORN or photoreceptor clamps in the current model.
3. A fair claim: "medulla wiring yields partial centre-surround opponency in this model, but it does not reach the KCs."
4. Possible follow-up, labelled as a model change: tonic background drive plus inhibitory photoreceptor signs, then rerun
   `feas.py`. Separately, ORN->PN depression or a lower antennal-lobe gain to stop the ignition.

## Commands (from this directory, `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=1`)
`python3 explore.py; python3 explore2.py` (anatomy, CPU) | `python3 feas.py` -> feas.json | `python3 feas2.py` -> feas2.json |
`python3 probe.py` -> probe.json, probe.out (~35 min; `python3 summ.py n0` or `n1` prints every condition) |
`python3 jac.py` -> jac.json | `python3 ctrl.py` -> ctrl.json (random expansion, ignition persistence)
