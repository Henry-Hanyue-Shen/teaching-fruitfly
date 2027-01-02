# W56b: can the brain derive second-order information from first differences?

2027-01-01, 10:09 to 11:44 EST, GPU 1, one job at a time, seed 0. Only train, val and valood were used. `--final` was never passed.
Full-brain topology hash was unchanged (`1e7dbe02...`).

## Answer
- **One config passes my pre-set bar, on one seed:** full brain, `d1codeB` + `dlo` diet (F3). valood concavity is **84.8** and mean 88.9,
  against 78.5 / 86.2 for the seed-0 baseline. It has no d2 input. I recommend it for 3-seed finals.
- **It does not show that the brain derives second-order information.** A linear model with no KC layer, on the same d1 input, gets
  80.2-83.6 on valood concavity. The full brain on the base diet (77.3-78.5) is below that, and F3 is only 1-5 points above it.
- **The gain comes from the training diet and a hand-chosen port map**, not from a change in the brain.
- **Expect regression.** Seed 0 is the best of the lead's three base-diet `d1codeB` seeds (81.6, 76.4, 75.5).

## Criterion (PLAN.md, written before any run)
Pass = valood concavity >= 83.5 and valood mean >= 85.2. The bar was not changed. n=768, so binomial SE is ~1.5 pp for concavity.
The task's baseline of 77.9 / 85.6 is the mean of B_full s0 and s1. Seed 0 alone is 78.5 / 86.2, and the bar was set from seed 0.

## Full-brain runs (S100 R50, eta 32k, 8 epochs, `pre*da`)
Brackets: derivative, monotonicity, extrema, concavity. Rows marked "lead" are the lead's runs (val/valood only), shown for comparison.

| run | input, diet | val | valood | bar |
|---|---|---|---|---|
| lead B_full s0 | d1code, base | 95.6 [93.5 100.0 94.3 94.8] | 86.2 [90.0 97.3 78.9 78.5] | baseline |
| F1 | d1code, dlo | 94.6 [92.4 100.0 95.3 90.6] | 89.3 [92.3 97.8 84.8 82.2] | fail |
| F2 | d1code, moreid | 95.8 [92.7 100.0 95.8 94.5] | 85.5 [91.0 96.5 76.8 77.6] | fail |
| **F3** | **d1codeB, dlo** | 94.9 [90.6 100.0 97.9 90.9] | **88.9 [89.7 96.7 84.2 84.8]** | **pass** |
| lead B_fullB s0 | d1codeB, base | 96.4 [91.9 99.7 97.9 95.8] | 84.8 [89.3 91.8 76.4 81.6] | - |
| lead B_fullB s1 | d1codeB, base | 95.6 [93.5 99.7 96.4 93.0] | 83.8 [88.0 96.2 74.6 76.4] | - |
| lead B_fullB s2 | d1codeB, base | 95.2 [92.4 99.0 97.7 91.9] | 86.2 [88.5 97.7 83.1 75.5] | - |
| lead B_full_dlo s0/s1/s2 | d1code, dlo | 94.8 / 94.2 / 96.3 | 88.5 / 89.7 / 90.2; concavity 82.2 / 83.2 / 81.8 | - |

- **Diversity, not label count:** `dlo` beats `moreid` by 4.6 pp on concavity (F1 vs F2, paired SE over curves 0.9, same number of labels).
- **Ports:** F3 beats F1 by 2.6 pp (paired SE 0.8). That SE ignores seed variance. On the base diet, the three-seed means are equal
  (77.8 for `d1codeB`, 78.1 for `d1code`), so a real port effect is not established.
- **Cost:** `dlo` lowers val concavity by about 4 pp (94.8 to 90.6-90.9).
- **Same-seed repeats differ:** F1 and the lead's B_full_dlo s0 have the same settings, yet valood mean is 89.3 vs 88.5.

## Screens without the fly brain (not evidence about the brain; all runs listed)
NoBrain = random wiring-free expansion. "linear" = no KC nonlinearity. Names are `w56b_<run>`. wall time is the last column.

| run | config | val | valood | s |
|---|---|---|---|---|
| nb_d1code_ref | d1code eta4000 ep8 base p2=none S10R5 pre*da | 97.5 [94.5 100.0 99.0 96.6] | 88.1 [93.4 97.8 81.5 79.8] | 27.0
| nb_d1lin | d1lin eta4000 ep8 base p2=none S10R5 pre*da | 93.9 [90.4 99.2 93.0 93.0] | 68.8 [58.9 80.5 54.3 81.8] | 27.6
| nb_d1lin16 | d1lin eta16000 ep8 base p2=none S10R5 pre*da | 96.2 [93.0 100.0 97.4 94.5] | 71.2 [66.5 79.9 54.0 84.4] | 30.1
| nb_d1code_ep32 | d1code eta4000 ep32 base p2=none S10R5 pre*da | 97.9 [95.1 100.0 99.0 97.4] | 89.1 [93.5 96.5 82.0 84.5] | 128.2
| nb_d1code_dlo | d1code eta4000 ep8 dlo p2=none S10R5 pre*da | 97.8 [94.3 100.0 99.0 97.9] | 93.5 [94.9 99.1 90.4 89.7] | 35.8
| nb_d1codeB_dlo | d1codeB eta4000 ep8 dlo p2=none S10R5 pre*da | 97.3 [93.8 100.0 97.4 98.2] | 92.4 [94.3 98.8 88.2 88.2] | 36.4
| nb_d1lin_dlo | d1lin eta4000 ep8 dlo p2=none S10R5 pre*da | 94.3 [88.0 99.2 96.6 93.2] | 82.4 [80.3 92.2 69.0 88.2] | 35.8
| nb_onoffc_w3g5 | onoffc_w3_s1_g5 eta4000 ep8 base p2=none S10R5 pre*da | 68.8 [80.7 64.3 67.4 62.5] | 65.0 [87.1 65.8 46.2 60.8] | 60.8
| nb_onoffc_w3g5_dlo | onoffc_w3_s1_g5 eta4000 ep8 dlo p2=none S10R5 pre*da | 68.2 [79.2 65.6 68.5 59.6] | 65.7 [81.6 72.5 44.5 63.9] | 54.8
| nb_q_onoffc_d1 | 0,1,2:d1code;3:onoffc_w3_s1_g5 eta4000 ep8 base p2=none S10R5 pre*da | 89.0 [94.5 100.0 97.7 63.8] | 80.8 [92.8 97.0 72.3 61.2] | 48.9
| nb_q_onoffc_d1_dlo | 0,1,2:d1code;3:onoffc_w3_s1_g5 eta4000 ep8 dlo p2=none S10R5 pre*da | 88.5 [94.5 100.0 99.0 60.4] | 85.8 [94.3 98.8 86.5 63.5] | 49.2
| nb_q_self | 0,1,2:d1code;3:d1code eta4000 ep8 dlo p2=none S10R5 pre*da | 97.4 [93.2 100.0 99.0 97.4] | 92.0 [94.0 98.8 86.3 88.8] | 30.1
| nb_d1code_moreid | d1code eta4000 ep8 moreid p2=none S10R5 pre*da | 97.7 [95.1 100.0 98.4 97.4] | 87.8 [93.5 98.4 79.4 79.8] | 36.4
| nb_q_d1lin | 0,1,2:d1code;3:d1lin eta4000 ep8 base p2=none S10R5 pre*da | 97.3 [94.5 100.0 98.7 95.8] | 88.1 [91.7 95.7 79.0 85.9] | 38.9
| nb_q_d1lin_dlo | 0,1,2:d1code;3:d1lin eta4000 ep8 dlo p2=none S10R5 pre*da | 54.6 [21.9 57.0 44.8 94.5] | 57.5 [15.9 87.1 45.3 81.8] | 38.8
| nblin_d1code_dlo | d1code eta4000 ep8 dlo p2=none S10R5 pre*da | 88.2 [93.2 100.0 69.3 90.1] | 79.7 [94.8 99.1 44.5 80.2] | 19.3
| nblin_d1codeB_base | d1codeB eta4000 ep8 base p2=none S10R5 pre*da | 87.6 [90.9 100.0 63.8 95.8] | 79.3 [95.6 97.5 40.8 83.5] | 21.8
| nblin_d1codeB_dlo | d1codeB eta4000 ep8 dlo p2=none S10R5 pre*da | 87.4 [92.2 100.0 66.7 90.9] | 79.7 [94.3 98.6 44.7 81.2] | 20.9

The lead's linear runs (d1code, base, eta 4k/16k/64k/256k) give valood concavity 83.1 / 82.8 / 83.6 / 82.2.

## What limits concavity
- **The information is in the input.** The sign of (right d1 - left d1) at x=0 matches every nonzero valood concavity label.
- **Most cases need a magnitude comparison, not an ON/OFF conjunction.** Only 161 of 648 nonzero-label curves have opposite-sign d1
  around x=0. In 249, the two have the same sign and differ by less than 1.25x. There the log code separates them by under 3 Hz.
- **That near-equal group is the weak spot:** accuracy is 76% in F1, 76% in F3, 70% in F2, 75% in the linear model (dlo) and 89% in
  NoBrain (dlo). F3's gain over F1 is instead mostly on zero-concavity curves (67% to 82%).
- **A random expansion uses the diet better.** With `dlo`, NoBrain rises to 88.2-89.7; the linear model does not improve (80.2-81.2).
  So a nonlinear expansion can go beyond the linear readout here, and NoBrain still beats F3 on the same ports by 3.4 pp (SE 0.9).
- **Micro-saccades (`onoffc`) failed** in all four screens (concavity 60.8-63.9), so I did not spend a full-brain run on them.
- **Linear contrast (`d1lin`) for the concavity question only** gave 85.9 on the base diet but collapsed with `dlo` (val mean 54.6).
  I did not investigate the collapse.

## Hand-engineered parts
- All d1 programs: the encoder computes the first difference and the ON/OFF split, with log contrast (`d1lin`: linear contrast).
- `d1codeB`: channel-to-ALPN ports chosen from the connectome to balance KC reach. Uses no task data.
- `dlo`: 1,536 unlabelled jump curves replaced by labelled random Fourier, cubic and monotone curves, so labels double (1,536 to 3,072).
- `onoffc`: the encoder computes temporal differences, and the gaze path is scripted. `--qprog`: the experimenter picks the input per question.
- No run computes a second difference in the encoder.

## Caveats
- **`dlo` moves training closer to valood.** Median nearest-neighbour distance falls from 0.065 (base) and 0.062 (moreid) to 0.033.
  Better coverage could explain some or all of the gain.
- **Selection bias:** F3 is the best of three full-brain runs, on one seed, and clears the concavity bar by 1.3 pp.
- **Changes to the plan:** 16 epochs (F4) and question-conditioned `d1lin` + `dlo` (F5) were not run, because runs took 24-29 min.
  I dropped them after seeing F1 but before F2 and F3. F5's screen had also collapsed. Linear controls were added later.
- **Not tested on the full brain:** longer training, rule variants, homeostasis, pooling, gaze programs. NoBrain at 32 epochs gained
  4.7 pp on concavity (84.5), so longer training is the most promising one left.

## Recommendation
Pre-register seeds 0-2 of this config, and report it whatever the outcome:

`python3 code/run_t.py --name B_fullB_dlo_s$S --prog d1codeB --diet dlo --S 100 --R 50 --eta 32000 --epochs 8 --eval_every 0 --seed $S --final`

1. **Compare it with** your B_full_dlo (port effect), B_fullB (diet effect), and NoBrain and `nobrain_linear` on `d1codeB` + `dlo`.
2. **Claim derivation by the brain only if** it clearly beats the linear control on concavity across seeds. I do not expect it to beat NoBrain.
3. **If GPU time is short, skip it.** B_full_dlo already answers the diet question, and the port effect is small and uncertain.

## Files
`PLAN.md` (criterion, written before any run) and the screen commands are in the original study workspace. Every screen's exact
arguments and val/valood results are in [../runs/](../runs/) (`w56b_*.json`); the full-brain screens' checkpoints are not
committed.
