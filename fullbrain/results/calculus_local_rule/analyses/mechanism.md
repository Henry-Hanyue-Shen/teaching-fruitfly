# C2: where the full brain differs from NoBrain

Completed 2027-01-01T11:35:51-05:00. All new inference used train calibration, val, or valood; no sealed scoring or saved sealed predictions. All writes are under `workers/codex2/`. Full s3/s4, NoBrain s0–4, and mb_only s1/s2 are included without outcome-based selection.

**Mechanistic verdict.** These validation diagnostics favor **uneven excitation of KC compartments and constrained delivery to the plastic MBON/fixed-decoder interface** as the main measured bottleneck. Input-port asymmetries are real, especially central d1 ON versus OFF, but central d2 ablations do not show gross under-use by the full brain. Its KC response dimensionality is only modestly lower, and it has more individually concavity-selective KCs. Those features reach fewer MBONs; nearly silent α′β′ KCs, weak plastic excitation relative to frozen inhibitory drive, and weaker decoder alignment accompany 25–29 flat outputs. This supports a combined compartment/input and MBON constraint; it does not identify a causal fraction of the sealed deficit or establish one exclusive cause.

**Reconstruction and commands.** Exact `XBrain(variant,"counts",seed)` / `NoBrain(seed)` models and `Program("dcode")`; S=100/R=50, `torch.no_grad`, one GPU process, CUDA_VISIBLE_DEVICES=1, batch 256. Initial train[0:1024] calibrates the fixed global-z decoder; NoBrain gain uses train[0:512], with matrix operations chunked to 256. Only the unused backward transpose was freed. Every saved `w0`, `ek`, `em`, and fixed decoder D matched; every recorded val/valood head reproduced with **0.000 pp discrepancy**. Tiny batching differences in calibration moments are retained and documented.

```bash
cd /tmp/hshen14_fly_calculus_10h_20270101
export CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
runs=(A_nobrain_s0 A_nobrain_s1 A_nobrain_s2 A_nobrain_s3 A_nobrain_s4 A_full_s3 A_full_s4 A_mb_s1 A_mb_s2)
python3 workers/codex2/extract.py --bs 256 --names "${runs[@]}"
python3 workers/codex2/analyze.py --names "${runs[@]}"
python3 workers/codex2/conjunction.py --bs 256 --cap 32 --names "${runs[@]}"
python3 workers/codex2/drives.py --bs 256 --names "${runs[@]}"
python3 workers/codex2/verify.py --names "${runs[@]}"
python3 workers/codex2/errors.py --names "${runs[@]}"
python3 workers/codex2/alignment.py --names "${runs[@]}"
python3 workers/codex2/subtypes.py --names A_full_s3 A_full_s4 A_mb_s1 A_mb_s2
python3 workers/codex2/aggregate.py && python3 workers/codex2/plot_results.py && python3 workers/codex2/make_report.py
```

Actual scheduling used `workflow.py cpu` and `workflow.py gpu --wait-pid 2501457`, followed by `python3 workers/codex2/finish_gpu.py` for checked current extraction and the NoBrain conjunction calibration replay. GPU work was serialized. Final `verify.py` independently recomputed all saved predictions/accuracies with NumPy and checked tie-aware AUC against sklearn. Scripts, logs, source snapshots, and hashes are retained.

**Baseline (%; mean±sample SD).** D/M/E/C = derivative sign / monotonicity / extrema 0,1,2+ / concavity sign. Each split has 768 rows; only 384 val rows carry these labels, versus 768 valood rows. Activity/rank use all rows; AUC uses valid labels. Labelled-only rank sensitivity is also in JSON.

| Arm (seeds) | Split | D | M | E | C | Mean |
|---|---|---:|---:|---:|---:|---:|
| full (2) | val | 95.8±1.5 | 100.0±0.0 | 98.0±0.6 | 97.9±0.7 | 97.9±0.0 |
| full (2) | valood | 90.6±1.2 | 97.1±0.5 | 76.5±6.0 | 83.3±0.7 | 86.9±2.1 |
| NoBrain (5) | val | 96.0±0.3 | 99.9±0.1 | 98.9±0.4 | 98.8±0.8 | 98.4±0.2 |
| NoBrain (5) | valood | 92.3±0.4 | 94.6±1.6 | 71.3±0.9 | 90.5±1.0 | 87.1±0.7 |
| mb_only (2) | val | 88.3±2.6 | 99.3±0.9 | 89.6±1.5 | 90.4±0.4 | 91.9±1.3 |
| mb_only (2) | valood | 85.9±1.2 | 94.1±0.3 | 69.0±2.0 | 80.9±3.7 | 82.5±0.8 |

The two full seeds nearly tie NoBrain on mean valood accuracy; stronger M/E offset weaker C. These validation diagnostics are not a new estimate of the previously reported sealed ≈4-pp aggregate gap.

**Channel silencing: accuracy loss in pp, D/M/E/C vectors (seed means).** All five replicas of each selected channel are set to zero; weights, gain, and decoder stay fixed. d1-center={15,16,47,48}; d1-near={14:17,46:49}; d2-center={79,110}; d2-near={78:80,109:111}, endpoints inclusive. Far = all other channels of that derivative order (56 each). Full per-seed values and SDs, including mb_only, are in `numbers.json`.

| Silenced channels | Full val | NoBrain val | Full valood | NoBrain valood |
|---|---:|---:|---:|---:|
| d1_center | 16.5/1.2/2.5/4.2 | 8.5/0.2/0.5/1.1 | 15.6/3.0/2.5/1.7 | 12.1/0.9/-1.3/1.2 |
| d1_near | 34.8/1.0/5.7/5.9 | 13.1/0.3/1.1/2.4 | 31.0/2.5/4.2/-0.5 | 20.6/2.0/-1.0/4.2 |
| d2_center | 2.5/0.0/1.8/3.8 | 2.0/-0.1/2.1/4.3 | -0.3/-0.3/4.0/3.1 | -1.3/0.4/0.2/3.7 |
| d2_near | 4.8/0.5/3.3/7.2 | 5.7/-0.1/3.5/5.4 | 2.2/0.6/6.4/6.5 | -0.3/0.9/1.7/7.5 |
| d1_far | 15.1/36.8/49.9/20.1 | 24.4/25.7/56.1/15.6 | 7.5/47.6/21.9/4.5 | 13.9/6.6/18.7/9.0 |
| d2_far | 10.5/16.1/24.0/16.5 | 13.4/18.4/40.3/20.7 | 7.0/27.4/23.1/10.4 | 11.8/29.9/42.1/14.1 |
| d1_all | 50.3/46.7/41.4/32.2 | 48.2/32.6/54.4/23.2 | 34.2/46.6/24.7/4.6 | 32.0/7.5/18.0/9.0 |
| d2_all | 10.9/15.5/21.4/35.0 | 11.7/22.0/49.1/30.7 | 7.0/27.0/23.7/29.2 | 10.2/36.0/50.3/29.8 |
| d2_on0 | 1.6/0.0/0.4/2.5 | 1.5/0.0/1.0/2.8 | -0.7/-0.1/2.7/1.3 | -0.8/0.2/0.5/2.0 |
| d2_off0 | 0.9/0.0/1.4/1.3 | 0.6/-0.1/1.1/1.6 | 0.4/-0.3/1.3/1.8 | -0.5/0.2/-0.3/1.7 |
| d1_on0 | 2.3/1.2/2.0/1.0 | 7.0/0.2/0.2/0.5 | 2.5/1.8/1.2/0.5 | 9.5/0.5/-0.3/0.7 |
| d1_off0 | 15.4/0.0/0.5/3.1 | 9.5/0.0/0.3/0.6 | 17.1/1.2/1.5/1.1 | 11.6/0.3/-1.1/0.5 |
| d2_neighbors | 4.8/0.1/1.6/4.0 | 5.3/-0.1/1.1/0.3 | 4.2/1.0/3.3/3.6 | 0.8/0.4/0.4/2.3 |

**KC/MBON code after training (5,177 KCs; 96 MBONs).** Activity: response >0.5 Hz. Flat: across-row sample SD≤0.5 Hz. PR=(Σλ)²/Σλ²; eRank=exp H(λ/Σλ), using centered response-covariance eigenvalues. Selective counts require best-polarity AUC≥.8 **and SD>0.5 Hz**; sign AUC excludes zero, M is monotone vs not, E is best one-vs-rest count class. Raw AUCs for every class/unit, including zero-sign classes and weak-rate units, are in `*_unit_metrics.npz`; KC rates use the runner’s float16 storage and AUC handles ties.

| Arm | Split/layer | Active % | PR | eRank | Flat units | Selective D/M/E/C |
|---|---|---:|---:|---:|---:|---:|
| full | val/KC | 14.40 | 7.05±0.21 | 17.26±0.77 | 2209.5±118.1 | 775.0/40.0/41.0/1335.0 |
| full | val/MBON | 60.68 | 4.03±0.66 | 6.33±0.70 | 24.5±4.9 | 26.5/12.5/13.5/39.0 |
| full | valood/KC | 14.46 | 7.27±0.06 | 16.59±0.44 | 2423.5±113.8 | 601.0/0.0/0.0/904.0 |
| full | valood/MBON | 60.34 | 3.68±0.12 | 6.35±0.08 | 27.0±2.8 | 21.5/3.0/3.0/38.0 |
| NoBrain | val/KC | 13.97 | 7.75±0.23 | 19.94±0.71 | 1091.8±43.1 | 332.8/0.0/0.0/569.8 |
| NoBrain | val/MBON | 81.22 | 4.08±0.12 | 6.17±0.22 | 0.0±0.0 | 42.2/24.8/28.0/47.6 |
| NoBrain | valood/KC | 14.00 | 8.05±0.17 | 19.13±0.47 | 1762.0±23.8 | 154.6/0.0/0.0/378.2 |
| NoBrain | valood/MBON | 83.14 | 3.80±0.17 | 6.38±0.20 | 0.0±0.0 | 37.2/13.0/13.2/43.4 |
| mb_only | val/KC | 33.22 | 5.62±0.01 | 11.54±0.01 | 1215.0±11.3 | 701.0/91.0/95.0/1650.5 |
| mb_only | val/MBON | 72.63 | 4.04±0.12 | 6.03±0.16 | 7.0±2.8 | 23.0/30.0/33.0/35.5 |
| mb_only | valood/KC | 37.97 | 5.42±0.01 | 11.09±0.02 | 1308.5±13.4 | 715.0/0.0/0.0/1187.0 |
| mb_only | valood/MBON | 75.42 | 4.28±0.61 | 7.05±0.59 | 7.5±3.5 | 19.0/5.0/5.0/29.5 |

At initialization (val), full KC activity/PR = 4.28%/8.61, versus NoBrain 13.97%/7.75. NoBrain KC responses are unchanged by learning; full KC responses change through recurrence. Numerical covariance rank and response PR are distinct from G1’s structural projection rank.

**Conjunctions.** Use labelled val+valood curves only: 57 eligible adjacent opposite-d1 sign/orientation pairs, ≥10 examples per pair, at most 32 evenly spaced examples; 3,330 presentations per checkpoint silence A, B, or both. An AND-like unit has intact mean≥2 Hz, either single deletion leaves ≤50%, and interaction F−F_Aoff−F_Boff+F_bothoff>1 Hz. Counts are operational, not significance-tested or proofs of dedicated extremum computation. “Direct” additionally requires excitatory access to both constituent channels.

| Arm | Directly blind adjacent pairs /62 | KCs with any direct adjacent pair | AND-like KC | AND-like KC with direct pair | AND-like MBON |
|---|---:|---:|---:|---:|---:|
| full | 17.0 | 486.0 | 89.5±2.1 | 89.0±2.8 | 1.5±0.7 |
| NoBrain | 0.0 | 657.0 | 112.6±8.6 | 112.6±8.6 | 0.6±0.5 |
| mb_only | 17.0 | 486.0 | 78.5±0.7 | 78.5±0.7 | 4.5±0.7 |

Natural-stimulus AND-preference screens (AUC≥.7, mean11≥1.5×both singleton means, ≥1-Hz difference) are separately saved; their larger counts are associative. Strict counts exclude distributed/inhibitory encodings and do not order E performance: full has fewer such KCs but higher valood E. The 17 blind **opposite-sign** adjacent pairs here differ from G1’s 16 **same-sign** neighbouring pairs. Opposite ON/OFF rails at the same position never coactivate, so 0 shared KCs for ch79/110 alone does not establish missing sign information.

**Learning.** Per-MBON drift is ||w_m−w0_m||/||w0_m||; all 96 values per run are in `mbon_learning.csv` and JSON. Head loading = L2 of each class-centered fixed-decoder column. Correlations are descriptive across 96 MBONs. Contrast-projected Δw sums Δw_e times the observed val KC class-mean contrast, then correlates that MBON vector with the decoder’s class contrast (mean over classes).

| Arm | Global drift | Median MBON drift | Drift vs loading Pearson D/M/E/C | Contrast-projected Δw Pearson D/M/E/C |
|---|---:|---:|---:|---:|
| full | 4.85±0.52 | 2.89±0.35 | -0.02/0.13/0.06/0.14 | 0.39/0.32/0.33/0.36 |
| NoBrain | 0.49±0.03 | 0.46±0.03 | 0.45/0.33/0.28/0.33 | 0.70/0.65/0.63/0.76 |
| mb_only | 8.62±0.21 | 5.48±0.34 | 0.03/0.06/0.12/0.08 | 0.32/0.33/0.34/0.17 |

**Channel reliance and error location.** On valood, central d2 deletion costs C **3.13±0.74 pp full vs 3.67±0.86 NoBrain**; near-zero d2 costs **6.51±2.21 vs 7.50±2.02**. All-d2 C loss varies sharply by seed: full s3/s4 **10.55/47.79 pp**, mean 29.17 versus NoBrain 29.77. Thus the first full seed alone would misleadingly suggest broad d2 under-use. Central d1 ON deletion costs D **2.47±0.92 vs 9.45±4.00**, OFF **17.06±0.55 vs 11.56±2.69**; the polarity imbalance persists in balanced accuracy. At x≈0, the real graph has 24 direct KCs for the maximum pair (15,48) versus 3 for the minimum pair (47,16); the strict intervention finds 4 versus 0 AND-like KCs in each full seed.

D depends strongly on near-zero d1 (deletion loss 31.0 pp full versus 20.6 NoBrain on valood); M draws on distributed d1/d2, with the class-balance qualification below. E depends more on d2 in NoBrain: all-d2 loss 50.3 versus 23.7 pp full (balanced loss 38.3 versus 18.2); far-d1 deletion also hurts both arms. C uses both central and off-center d2, with similar mean all-d2 dependence and large seed variability.

**Class balance matters.** All-d1 deletion makes every NoBrain seed predict “not monotone” on all 768 valood curves: raw M=87.11% is the majority baseline, balanced M=33.33%. Full balanced M after deletion is 36.62/40.44%; both arms lose M information. Baseline balanced M is 97.65% full versus 97.81% NoBrain; full's E advantage remains (81.52% vs 77.70%). The C deficit remains under matching decoder seeds 3/4: full 83.33% versus NoBrain 89.65% (same D matrices). Full's zero-concavity-class accuracy is 60.42% versus 76.33% NoBrain; deleting far d2 raises these to 97.5%/100%, while worsening total C accuracy. Off-center drive can interfere with this class, but deletion is an artificial intervention, not a causal explanation of the whole deficit.

**Activity reaches compartments unevenly.** On valood the 917 α′β′ (`KCapbp`) KCs are active only 0.129%/0.046% of unit×curve responses in full s3/s4, versus γ-main 24.34–28.42%; α′β′ activity was 0% at initialization. Exactly 20 flat MBONs in each full seed are α′β′-dominated. Flat MBONs' graph-connected presynaptic KCs are active 2.58%/3.65% of responses, versus 14.61%/12.52% for varying outputs. NoBrain maintains 14.00% KC activity on every curve; the full brain's per-curve ranges are 9.35–22.79%/6.86–19.43%. Matching a pooled activity fraction therefore leaves substantial differences in which cells and compartments carry the signal.

Full has 904 mean varying KCs with best-polarity d2 AUC≥.8 versus 378.2 NoBrain, yet only **59/96** MBONs in each full seed have graph access to at least 5 such KCs of each sign polarity, versus **96/96** in every NoBrain seed. Access is a topology diagnostic (including edges whose learned weight is zero), not a current measurement; selective-unit counts can be redundant. Across the 96 full MBONs, response SD correlates with KC fan-in at r=.566/.518 on val. Full's contrast-projected Δw aligns with the concavity decoder at r=.362 versus .762 NoBrain (mean over classes/seeds), despite much larger weight drift.

**Measured MBON input opposition.** Passive instrumentation averages the final 50/100 steps; values below are means over curves and the indicated MBON group, in model mV. Each cell is **flat / varying**; NoBrain has no flat units. Frozen means signed net non-KC drive, not inhibitory synapse count. Negative frozen input exists in both full groups; weak plastic drive is the distinguishing part of the flat group's net balance.

| Arm/seed, valood | Frozen drive | Plastic KC drive | Net drive | Time net≤7 mV (%) |
|---|---:|---:|---:|---:|
| full s3 | −54.06 / −61.69 | 5.69 /188.40 | −48.37 /126.70 |99.997 /18.04 |
| full s4 | −75.24 / −45.47 |15.23 /161.87 | −60.01 /116.40 |99.999 /18.53 |
| NoBrain mean, 5 seeds | — /0.00 | — /10.27 | — /10.27 | — /16.86 |
| mb_only mean, 2 seeds | −53.36 /−38.82 |12.11 /551.81 | −41.25 /512.99 |99.996 /18.13 |

Frozen-input variation exceeds plastic-input variation for 40/41 full MBONs (16/17 among varying outputs). These measurements show the operating-point constraint; they do not isolate the effect of removing inhibition, since recurrent states would change. All val counterparts and 96 individual values are in JSON/NPZ. NoBrain's gain and recurrence differ, so current magnitudes are not a matched-drive comparison.

**Dimensionality and controls.** Variance-standardizing varying units gives valood KC PR 16.99 full versus 19.21 NoBrain, and MBON PR 5.04 versus 4.88. Restricting val to labelled curves gives KC PR 5.89 versus 6.32. Thus the modest response-rank difference is robust to these checks; structural P-matrix rank is not response rank. The mb_only control has fewer flat valood MBONs (10/5) yet lower mean accuracy 82.45%, versus full 86.87%, and lower KC PR. Removing the rest of the brain is not a general rescue; flat-unit count or overall activity alone is insufficient.

**Numerical caveat.** Initial current checks stopped on small rate discrepancies: first the recorded versus reconstructed NoBrain gain, then an overly strict 0.001-Hz maximum-error test. NoBrain was rerun with the validated reconstructed gain. An unmodified full-brain GPU repeat itself differed by 0.1063 Hz max, 5.15e−5 Hz mean, with identical predictions. Final instrumented runs differ from saved rates by ≤0.3973 Hz max and ≤9.70e−5 Hz mean, with **zero prediction or flat-classification disagreements** across all runs/splits. The stopped-run logs and repeat check are retained; none changed the baseline accuracy reproduction claim.

**Caveats and recommendation.** Full/mb_only have only two seeds; per-seed ablation variability matters. Deleting correlated channels is an out-of-distribution intervention, and 56-channel far-field deletions are not size-matched to central deletions. Indirect paths can transmit channels with no direct KC coverage. NoBrain changes inhibition/normalization, positive claw sampling, and output fan-in; drift scales also reflect different selected learning rates/gains. AUC and rank do not prove task information sufficiency; no causal percentage of the deficit is identified. The dcode front end supplies finite differences; this is not de novo differencing.
Recommendation: test the already proposed balanced sensory ports, then a preregistered compartment/output-availability control or trained diagnostic probe of frozen KC vs MBON codes. Use these to distinguish sensory starvation from the fixed-decoder/MBON interface before assigning the sealed gap to one mechanism.

Artifacts committed here: [decoder_alignment.json](mechanism_data/decoder_alignment.json), [subtype_activity.json](mechanism_data/subtype_activity.json), [ablation heatmap](mechanism_data/ablation_heatmap.png), [code and learning plot](mechanism_data/code_and_learning.png). The per-run feature/unit/intervention NPZs and the full `numbers.json` (4.3 MB) stay in the original study workspace.
