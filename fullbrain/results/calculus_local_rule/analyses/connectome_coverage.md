# Worker G1 Report: FlyWire v783 Connectome Coverage & Bottleneck Analysis

**What was done:** Pure-numpy structural audit of FlyWire v783 (`edges.npz`: 15,091,983 edges; `neurons.tsv`: 138,639 neurons; `fb_core.old_mb_sets`: 685 ALPN, 5,177 KC, 96 MBON; 27,848 ALPN→KC and 62,261 KC→MBON edges) to diagnose why the full brain underperforms the wiring-free `NoBrain` analog on Calc-I `dcode` (~83 vs ~88 OOD). No sealed test splits were evaluated.

**Exact commands & generated files (all under `WS/workers/agy/`):**
```bash
python3 /tmp/hshen14_fly_calculus_10h_20270101/workers/agy/analyze_connectome.py   # -> summary.json, dcode_channels.csv, mbon_summary.csv
python3 /tmp/hshen14_fly_calculus_10h_20270101/workers/agy/deep_dive.py            # -> balanced_1L1R_map.json; KC mix, pnkc_shuf, centered rank
python3 /tmp/hshen14_fly_calculus_10h_20270101/workers/agy/verify_details.py       # 2-hop reachability, dcodeP s0/s1 checks, MBON tails
```

## 1. Task 1 — ALPN→KC Input Coverage (`dcode` vs `dcodeP` vs `NoBrain`)

**Root cause of inequality:** **366/685 (53.4%) ALPNs make zero synapses onto KCs**, and **383/685 (55.9%) make zero excitatory KC synapses** (17 make inhibitory GABA/Glu KC synapses; 211/685 ALPNs are GABA/Glu). Just **246 uniglomerular ACh ALPNs** (229 KC-connected) supply **95.6%** (314,285/328,622) of all excitatory ALPN→KC synapses (mean 1,278 syn, 105 KCs), while 400 multiglomerular ALPNs (222 ACh, 170 GABA, 8 Glu) average 37 syn. Moreover, ALPN→KC wiring is **98.2% ipsilateral** (97.9% edges), and silent tail ALPNs 630–684 drop 24 KC-connected cells (7.6% of synapses). Because `mb['alpn']` is sorted by `root_id` (lag-1 corr: syn 0.049, side −0.003), contiguous 5-ALPN `dcode` blocks behave statistically like random `dcodeP` permutations.

| Wiring / Mapping (126 ch, exc ALPN→KC) | Syn mean | Syn Gini | Syn [min, med, max] | Zero ch (tot/exc) | Distinct KCs mean (Gini) | 1-hemi ch | Zero ch-pairs (/7875) | Zero adj-d1 (/62) | 2-hop ch/MBON |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| **`dcode` (real, 5 contig ALPNs)** | 2,409 | **0.501** | [0, 1846, 11472] | **3 / 4** | 198.9 (**0.473**) | **64** | **2,757 (35.0%)** | **16** | 86.5 [58–119] |
| `dcodeP` (100 seeds, mean±sd) | 2,399 | 0.483±.02 | [0, –, 11877±1773] | 5.8 / **7.1±2.3** | 198.0 (0.453±.02) | 58.6 | 2,734 (34.7%) | 21.7 | – |
| `pnkc_shuf` (20 seeds, XBrain) | 2,409 | **0.471** | [0, –, –] | – / 3.0 | 195.7 (0.462) | 3.1* | 1,929 (24.5%) | 14.2 | – |
| `NoBrain` (20 seeds, 7 unif claws) | 3,128 | **0.042** | [2566, –, 3744] | **0 / 0** | 260.0 (**0.035**) | **0** | **0.2 (0.0%)** | **0.0** | **126.0** [126] |
| *Balanced 1L+1R (302 exc ALPNs)* | 2,608 | **0.182** | [1956, 2094, 8960] | **0 / 0** | 218.5 (0.196) | **0** | **44 (0.6%)** | **0** | **117.2** [84–126] |

*\*`pnkc_shuf` preserves each ALPN's out-degree (the 366 dead ALPNs stay dead, Gini 0.471) while scrambling hemisphere targets (KC 1-hemi drops 58→3.1). `dcode` total-synapse (exc+inh) Gini is 0.499 (3 zero ch); `d1code` (64×10 ALPNs) still has syn Gini 0.387, min 4 syn (3 KCs), 9 1-hemi ch.*

**Worst / blind channels in `dcode`** (13 channels reach ≤5 exc KCs, 28 reach ≤50; full 126-ch table in `dcode_channels.csv`):

| ch | Signal / `x` | Exc / Inh syn | Exc KCs (L/R) | 5 ALPN types (`cell_type[side,NT,syn]`) |
|---:|---|---:|---:|---|
| 51 | `d1_OFF [+0.1875,+0.25]` | **0 / 0** | **0** | `M_lvPNm41[L,ACh,0]`×2, `M_lvPNm46[R,ACh,0]`, `M_lv2PN9t49b[L,GABA,0]`, `M_lPNm11A[L,ACh,0]` |
| 52 | `d1_OFF [+0.25,+0.3125]` | **0 / 61** | **0** | **`VA1v_vPN[R,GABA,61]`** (*purely inhibitory!*), `VP5+_l2PN[L,0]`, `M_vPNml65/83`, `CB2711` |
| 82 | `d2_ON +0.1875` | **0 / 0** | **0** | `M_vPNml67/55[L/R,GABA,0]`, `M_lvPNm27[L,0]`, `VL2a_vPN[R,GABA,0]`, `VP2+VC5_l2PN[R,0]` |
| 118 | `d2_OFF +0.5000` | **0 / 0** | **0** | `M_lvPNm42[R,0]`, `M_lv2PN9t49a[R,GABA,0]`, `M_vPNml60/72/54[GABA,0]` |
| 20 | `d1_ON [+0.25,+0.3125]` | **2 / 0** | **1** (1/0) | `VP2+_adPN[L,ACh,2]` (100% `KCg-s`!) + 4 dead ALPNs |
| 86 | `d2_ON +0.4375` | **3 / 117** | **1** (1/0) | **`VP4_vPN[L,GABA,117]`** (*97.5% inh!*), `M_adPNm8[L,ACh,3]` + 3 dead ALPNs |
| 50/107 | `d1_OFF +0.16` / `d2_OFF -0.19` | **4/0** ; **5/0** | **3**(L) ; **1**(R) | `DL3_lPN[L,ACh,4]` + 4 dead ; `M_adPNm8[R,ACh,5]` + 4 dead |

**Critical `x≈0` channels & KC subtype mix** (across 123 nonzero ch: mean 60.0% `KCg-m`, 28.6% `KCab`, 7.4% `KCapbp`; rare visual skew e.g. `ch 4` 68% `KCab-p`, `ch 58` 49% `KCab-p`, `ch 52` 46% `KCg-d`):

| ch | Signal / `x` | Exc syn (pct) | KCs (L/R) | 2-hop MBONs | KC mix (g-m/ab/a'b') | Active ALPNs (`cell_type[side,syn]`) |
|---:|---|---:|---:|---:|---|---|
| 15 | `d1_ON [-0.0625,0]` | 3,793 (p79) | 287 (156/131) | 94/96 | 66/18/12% | `VP3+VP1l_ivPN[L,1658]`, `VM5d_adPN[L,1298]`, `D_adPN[R,837]` (+2 dead) |
| **16** | **`d1_ON [0,+0.0625]`** | **275 (p16)** | **40 (40/0)** | **50/96** | 82/15/2% | **`DA2_lPN[L,275]`**, `VP1m+_lvPN[R,Glu,4]` (+3 dead) — **weak, L-only** |
| 47/48 | `d1_OFF [-.06,0]` / `[0,+.06]` | 1,830 / 3,546 | 131(129/2) / 238(208/30) | 69 / 91 | 66/27/7 / 54/41/4% | `VM5v/VA1v/DL2d[L]` / `DM6/VC3/VP5+Z[L], VA1d[R]` |
| **79** | **`d2_ON x=0`** | 1,957 (p52) | **150 (150/0)** | **56/96** | 78/17/5% | **`VA7l_adPN[L,1956]`**, `M_lPNm11B[L,1]` (+2 dead, 1 inh) — **L-only** |
| **110** | **`d2_OFF x=0`** | 2,645 (p65) | **190 (0/190)** | **57/96** | 62/24/13% | **`VM6_adPN[R,2645]`** (+4 dead) — **R-only** |
| 80/111 | `d2 ON/OFF x=+0.0625` | 573 / 522 | 50(L) / 65(R) | 50 / 55 | 68/28/4 / 64/25/11% | `DA1[L,306]+DA3[L,267]` / `VA5_lPN[R,522]` — **both 1-hemi** |

- **Severe `x≈0` hemisphere split:** `d2_ON@0` (`ch 79`) is 100% Left while `d2_OFF@0` (`ch 110`) is 100% Right (**0 KCs** co-receive both); `ch 16` (`d1_ON` at `0+`) reaches only 40 Left KCs (**3 KCs** co-sample `(15,16)`, **2 KCs** co-sample `(16,48)`).
- **Prediction for lead's `A_dcodeP`:** `dcodeP` seed 0 puts **0 exc syn** on `ch 79` (`d2_ON@0`, 7 zero ch); seed 1 puts **0 exc syn** on `ch 15` (`d1_ON[-0.0625,0]`, 10 zero ch). Expect `A_dcodeP` to stay `< NoBrain` with seed-specific drops (`concavity@0` on s0; `deriv@0` on s1).

## 2. Task 2 — Non-ALPN Inputs to Kenyon Cells

Of **943,190 total synapses** onto the 5,177 KCs (811,035 exc; 132,155 inh), **59.5% of excitatory** and **99.4% of inhibitory** (65.1% overall) come from **non-ALPN neurons** (12.7% of exc is non-ALPN & non-KC).

| Presynaptic population → KC | Pre cells | Target KCs | Exc syn (% of exc) | Inh syn (% of inh) | % of all KC syn | Notes |
|---|---:|---:|---:|---:|---:|---|
| **KC recurrent (`KC→KC`)** | 5,177 | 5,177 | **379,338 (46.8%)** | 0 (0.0%) | 40.2% | 94.8% same-subtype, 99.98% ipsilateral |
| **ALPN (`mb['alpn']`)** | 319 | 4,887 | **328,622 (40.5%)** | 772 (0.6%) | 34.9% | Mean 5.33 exc claws/KC (5.75 olfactory); 323 KCs have 0 |
| **APL** (global GABA feedback) | 2 | 5,177 | 0 (0.0%) | **98,654 (74.7%)** | 10.5% | Driven 88.5% by KC(+), 2.5% by ALPN(+) |
| **DAN** (PAM / PPL1) | 328 | 5,170 | **60,657 (7.5%)** | 0 (0.0%) | 6.4% | `top_nt=dopamine` → `sgn=+1` (exc) in Shiu model |
| **Lateral Horn** (`LHPV/CENT/LN`) | 94 | 2,740 | 7,019 (0.9%) | **9,340 (7.1%)** | 1.7% | `LHPV3c1` (+6,880), `LHPV12a1` (−4,349; gets 4.6k ALPN syn) |
| **Visual PNs / optic** (VPN) | 287 | 427 | 13,543 (1.7%) | 457 (0.3%) | 1.5% | Targets visual KCs (`aMe12`, `MTe32/30`, `LTe25`) |
| **MBON feedback** (`MBON→KC`) | 94 | 4,456 | 3,902 (0.5%) | **9,304 (7.0%)** | 1.4% | Led by GABAergic `MBON09` (−1,974), `MBON06` (−1,481) |
| **MB-C1** (GABAergic calyx/MB) | 4 | 3,047 | 0 (0.0%) | **11,926 (9.0%)** | 1.3% | Driven 50.4% by KC(+), 16.6% by ALPN(+) |
| **DPM** | 2 | 4,055 | 9,280 (1.1%) | 0 (0.0%) | 1.0% | `top_nt=dopamine` → `sgn=+1` in Shiu (95.2% KC-driven) |
| Other central / DN / AN | 637 | 1,635 | 8,674 (1.1%) | 1,702 (1.3%) | 1.1% | Misc central interneurons |

- **KC subtype heterogeneity:** Visual KCs — **`KCg-d`** (n=295: only **15.9%** have any exc ALPN claw, mean 0.42; 3.8% of exc from ALPN vs 34.4% VPN) and **`KCab-p`** (n=128: 50.8% w/ALPN, mean 0.81; 1.1% ALPN exc) — render **~8.2% of KCs (423/5,177) largely ALPN-deaf**. Even olfactory `KCapbp` (n=917) averages only 4.01 ALPN claws (21.3% of exc; 58.5% KC-KC, 16.5% DAN) vs `KCg-m` (6.25 claws, 53.5%) and `KCab` (6.05 claws, 40.8%).
- **ALPN off-target drive:** Only **25.9%** (329k/1.27M) of ALPN output synapses go to KCs; **51.9%** go to LH (28.5%) and other central neurons (23.4%). The 366 KC-blind ALPNs still emit 267k synapses (47% central, 34% LH; 40% inh), feeding KCs indirectly via `LHPV12a1`, `MB-C1`, `LHPV3c1`, and DANs (181k `X→KC` synapses on 2-hop `ALPN→X→KC` intermediates).

## 3. Task 3 — KC→MBON Block, Compartmentalization & Non-KC MBON Drive

The 62,261 plastic KC→MBON synapses (256,719 syn) are strongly skewed, compartmentalized, and heavily diluted by frozen non-KC inputs (`mbon_summary.csv` lists all 96 MBONs across 35 cell types):
- **Extreme fan-in skew:** MBON KC in-degree spans **44–2,220** (50×; med 502, Gini **0.458** vs `NoBrain` 0.021 [587–712]); KC synapses span **47–10,474** (**222×**; med 1,426, Gini **0.568** vs `NoBrain` 0.028 [2,337–3,020]). Top 10 MBONs hold **34.4%** of all KC→MBON synapses; bottom 24 hold **1.3%**. **11 MBONs** have `<100` KCs, **23** `<150` KCs, **20** `<200` KC syn.
- **Frozen non-KC MBON drive:** Across all 96 MBONs (381,461 total input syn), **32.7%** (20.1% exc; **100% of 59,970 inh syn**) are frozen non-KC synapses (`Other_central` 18.2%, `MBON→MBON` 5.2% [14.1k inh: `MBON09/06/03/11/30`], `DAN` 4.0%, `LH` 2.7%, `APL` 1.0%, `DPM` 0.8%). **39/96 MBONs** get `>50%` non-KC inputs; **43/96** have `nonKC_inh > 0.5×kc_syn` (14 have `nonKC_inh > kc_syn`). This matches `WS/out/`: `F1_dcode` has only **16.5%** active MBONs at init (25.5% active on *any* val curve in `chk_pnkc_frozen`) and leaves **21–26% of MBONs flat** (`sd ≤ 0.5 Hz`) post-training vs **100%** active/varying in `NoBrain` (even at matched 4.3% KC sparsity in `sel_nb043`).

| MBON compartment / tail examples | n (L/R) | Dom KC (purity) | Mean KC deg | Mean KC syn | Non-KC % | 2-hop ch (/126) | Notable low-KC / visual / hub types |
|---|---:|---|---:|---:|---:|---:|---|
| **`KCapbp` compartment** | 40 (20/20) | `KCapbp` (93.2%) | 348 | 1,452 | **51.5%** | 80.2 | Low: `MBON15`(87 KCs), `MBON10`(110, 72% nonKC), `MBON15-like`(151) |
| **`KCab` compartment** | 20 (10/10) | `KCab` (88.4%) | 1,023 | 4,740 | 17.9% | 84.8 | Hubs: `MBON22`(1,829 KCs), `MBON02`(1,731); ipsi `MBON14/18` ~78 ch |
| **`KCg-m` compartment** | 30 (15/15) | `KCg-m` (81.0%) | 881 | 3,344 | 44.7% | 97.9 | Low: `MBON25,34`(min 44 KCs/47 syn), `MBON33/35`(91% nonKC); Hubs: `MBON11`(2,138), `MBON09`(1,681), `MBON05`(10.2k syn) |
| **Visual (`KCg-d` / `KCab-p`)** | 6 (3/3) | `KCg-d`/`ab-p` (57%) | 240 | 582 | 53.5% | 77.7 | `MBON27`(64% `KCg-d`), `MBON19`(n=4, 130 KCs, 53% `KCab-p`) |

- **Strict lobe & hemisphere compartmentalization collapses effective rank:** **72/96 MBONs** are ≥95% ipsilateral (only 22 bilateral: `MBON01–06, 09, 25/34`), limiting ipsilateral MBONs to ~78–85/126 `dcode` channels (mean 86.5, min 58 vs **126/126** in `NoBrain`):

| Matrix (double-centered / DC-removed) | Real PR | Real eRank | Real top-5 var | `NoBrain` PR | `NoBrain` eRank | `NoBrain` top-5 var |
|---|---:|---:|---:|---:|---:|---:|
| `P` (`KC→MBON`, 96×5177, weighted) | **8.4** | 14.7 | 75.2% | **92.7** | 93.8 | 6.9% |
| `P` (row-normalized: removes degree skew) | **21.7** | 41.7 | 43.6% | **93.3** | 94.1 | 6.6% |
| 2-hop `M2` (`ch→KC→MBON`, 96×126, row-norm) | **2.5** | 4.8 | 90.4% | **52.4** | 63.7 | 16.9% |

## 4. Interpretation, Caveats & Recommendations to the Lead

**Why full brain < `NoBrain` (~83 vs ~88 OOD) — ranked connectomic hypotheses:**
1. **ALPN→KC coverage loss + hemisphere fragmentation (Primary):** Mapping 126 channels across all 685 ALPNs wastes 55.9% of ports on non-excitatory/LH-only ALPNs, leaving 4 exc-blind channels, 13 on ≤5 KCs, 64 single-hemisphere channels (incl. `d1_ON@0+`, `d2_ON@0`, `d2_OFF@0`), and **35.0% of channel pairs with 0 co-sampling KCs** (16/62 adjacent `d1` pairs) — directly hurting extrema counting and `x=0` heads.
2. **MBON fan-in skew, compartmentalization & frozen inhibition vs `FairDecoder(norm='global')` (Co-primary):** A 222× KC-synapse skew, 39/96 non-KC-dominated MBONs, and `MBON→MBON`/central inhibition leave ~25% of MBONs flat and collapse `P` effective rank (PR 8.4 vs 92.7), starving the uniform Gaussian decoder `D_h` of independent dimensions and amplifying seed variance (family SD 12.4 in F1).
3. **KC-KC recurrence + APL sparsity / non-ALPN drive (Secondary):** `KC→KC` intra-lobe excitation (46.8% of exc) + `APL`/`MB-C1`/`LH` inhibition yields only 4.3% active KCs on `dcode` (vs 14% in `NoBrain`; `sel_nb043` shows 4.3% KC sparsity alone drops `NoBrain` valood ~88→85.7, accounting for part—not all—of the gap).

**Caveats:** Static graph analysis (`edges.npz` counts/signs), not full rate-model dynamics; 2-hop linear rank (`M2`) measures init before `KC→MBON` plasticity differentiates MBONs within compartments; indirect `ALPN→LH/DAN→KC` paths could partially transmit signals from the 366 KC-blind ALPNs (noisily and largely inhibitorily).

**Recommendations to the lead:**
1. **Run a connectome-aware balanced `dcode` port assignment (zero topology change):** Use `WS/workers/agy/balanced_1L1R_map.json` (126 channels load-balanced 1L+1R over the 302 exc KC-connected ALPNs). Purely by choosing *which sensory ALPNs receive which channel*, exc-syn Gini drops **0.501→0.182**, zero ch **4→0**, 1-hemi ch **64→0**, blind pairs **35.0%→0.6%** (adj-d1 **16→0**), and 2-hop ch/MBON **86.5→117.2** — cleanly separating *sensory-port mismatch* from *intrinsic connectome limits*.
2. **Interpret `A_dcodeP` and `A_pnkc` with care:** Both leave the 366 dead ALPNs dead (`dcodeP` s0/s1 zero out `ch 79`/`ch 15` at `x=0`), so neither tests uniform channel coverage.
3. **MBON-side test:** Compare `norm='per_mbon'` or `--p2 homeo` to test whether recovering the ~25% silent/low-fan-in MBONs closes the remaining gap and cuts family seed variance.
