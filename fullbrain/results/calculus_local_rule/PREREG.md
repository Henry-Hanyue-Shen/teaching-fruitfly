<!-- Curated copy of the study's pre-registration. Only operational (compute-scheduling) notes were removed; every
hypothesis, arm, decision rule, selection and timestamp is unchanged. Analysis labels: C1 = code audit
(analyses/audit.md), C2 = mechanism (analyses/mechanism.md), G1 = connectome coverage (analyses/connectome_coverage.md),
W56 = sensory front ends (analyses/front_end.md), W56b = d1-only search (analyses/d1_search.md). Files under logs/ and
workers/ refer to the original study workspace; the run outputs are in runs/. -->

# 10h sprint pre-registration (written 2027-01-01 ~03:42 EST (corrected; originally mis-typed as 03:55), before any sealed-test evaluation in this workspace)

Common protocol (unchanged from extra sprint unless stated): Calc-I 4 heads (derivative sign@0, monotonicity, extrema 0/1/2+,
concavity@0), sealed tests iid/family/parameter/composition (n=384/354/384/384 labelled), selection splits val + valood only.
Local rule `pre*da` on the 62,261 KC->MBON magnitudes, cosine schedule, bs 128, S=100 R=50, fixed global-z decoder
(never trained), `--final` only for the arms listed here. OOD mean = mean(family, parameter, composition).
Every arm listed is reported whatever the outcome. Reused finals: extra-sprint F1 (full, dcode, s0-2) and F2 (mb_only, s0)
with byte-identical engine (XBrain('full') == TBrain('full'), hash 1e7dbe02...).

## H1 Connectome contribution on dcode (8 ep, eta 32k for brain-based arms)
 A_full s3,s4 (+F1 s0-2 -> 5 seeds) | A_mb s1,s2 (+F2 s0 -> 3 seeds)
 A_nobrain (code/tcore2.NoBrain wiring-free P1 analog: random 7-claw ALPN->KC, APL-like 14% KC sparsity, 62,261 random
   KC->MBON plastic synapses, same f-I, same rule/decoder/epochs).  eta chosen from {4k,8k,16k,32k,64k,128k} by seed-0 mean of
   val and valood accuracy (8 ep), then seeds 0-4 final.
 A_pnkc (full brain, ALPN->KC partners permuted) s0,s1,s2 ; A_shufdeg (degree-preserving whole-brain shuffle) s0 if the
   initial dynamics are healthy (no NaN, max rate < 500 Hz; checked on val only) ; A_dcodeP (channel->ALPN permuted) s0,s1.
 Decision rule: "connectome contributes" iff full-brain OOD mean > nobrain OOD mean by > 2 pooled SD (Welch t p<.05, 5 vs 5)
 AND > mb_only and > pnkc/shufdeg. Otherwise report "not detected".

## H2 Brain must derive second-order information (d1code: d1 ON/OFF log only, no d2)
 B_full s0,s1,s2 ; B_mb s0 ; B_nobrain s0-4 (eta re-selected as above) ; no-brain TRAINED linear / expansion readouts (3 seeds).
 Prediction: concavity head falls for every arm; the question is whether the full brain loses less than nobrain.
 Same decision rule per head (concavity primary).

## H3 Stability (family variance): 5 full-brain seeds above; per-head tables; failure analysis by held-out family.
Further pre-registrations (temporal/working-memory presentation, diets, mechanistic) are appended below with timestamps
BEFORE their final runs.
- ~03:46 (mis-typed earlier as 04:05) selection (logs/sel_nobrain_grid.txt): nobrain eta=4000 for both dcode and d1code (grid edge; landscape flat, OOD-val 85.4-88.2 over 4k-128k)
- ~03:58 added (before any of these finals): shuffle_deg passed the health check (val only: no NaN, max 357 Hz, KC 2.0% active);
  note coalescing merges duplicate (pre,post) pairs: 14,972,609 frozen edges (synapse totals preserved). A_shufdeg s0,s1.
  NoBrain sensitivity: full brain has 4.3% KCs active at INIT (14% after training); A_nobrain_kc043 s0-4 with --kc_active 0.043,
  eta re-selected on the same grid (selection splits). Both reported whatever the outcome.
- ~04:02 fairness: full-brain eta/epoch selection on selection splits (seed 0): eta {8k,16k(extra sprint),32k,64k,128k} x 8 ep and
  32k x 16 ep. If a setting beats 32k/8ep on mean(val,valood) by >1 pp, a 3-seed full-brain final with it (A_fullT) is added and
  compared to nobrain; otherwise the 32k/8ep finals stand.
- ~04:10 added: A_nblin (NoBrain linear=True: no KC nonlinearity, 65,760 plastic input->MBON synapses, same rule/decoder) dcode & d1code,
  eta from the same grid (seed 0, selection), seeds 0-2 final. Prediction: extrema head fails OOD (needs nonlinearity).
  H4 memory probe (code/memprobe.py, train/val only): stimulus 400 ms then blank 400 ms; decay of activity and of linear-probe
  decodability per 100-ms bin, full vs mb_only (w0; and a trained F1 checkpoint).

## Second registration block, appended 2027-01-01 ~10:12 EST, BEFORE any of the runs below
(Arms registered above that had not yet finished were run with their original commands; nothing about them changed.)
H5 Sensory-port mismatch vs intrinsic connectome (idea: G1/Antigravity; code enc.balanced_map, connectome-only, no data).
 Same 126 dcode channels (and 64 d1code channels) but each channel drives a load-balanced set of >=1 left + >=1 right
 KC-connected excitatory ALPNs (302 ALPNs; other ALPNs silent). Topology/signs/rule/decoder/epochs unchanged.
 A_fullB (prog dcodeB, full, eta 32k, 8 ep) s0,s1,s2 ; B_fullB (prog d1codeB) s0,s1,s2 ;
 A_nobrainB / B_nobrainB: NoBrain on the same port rates, eta re-selected on {4k,16k,64k} (seed 0, selection splits only,
 mean(val,valood)), then s0-4 finals.
 Decision: "port mismatch explains the full-vs-nobrain gap" iff A_fullB OOD > A_full OOD by > 2 pooled SD (Welch p<.05).
 "Connectome contributes" (H1 rule) re-tested as A_fullB vs A_nobrainB. Concavity head primary for B_*B.
 Also (already registered, finishing): A_nobrain_kc043 s0-4 with eta chosen on its grid {2k..128k}; A_nblin dcode/d1code s0-2.
 Everything is reported whatever the outcome.
 - ~10:16 (before any H5 run): dcodeB port map = G1's workers/agy/balanced_1L1R_map.json (copied to code/bal126.json; exc-syn/ch 1956-8960, Gini .18, every ch >=1L+>=1R); d1codeB uses enc.balanced_map LPT (Gini .16, min 4074).
 - ~10:12 selections (selection splits only; logs/small_jobs2.out, mean(val,valood), seed 0): A_nb043 eta 128k (grid 2k-128k:
   90.8/91.7/92.5/92.1/92.7/92.6/93.1; edge of grid); A_nobrainB (dcodeB) 16k (93.35/93.45/92.45 for 4k/16k/64k);
   B_nobrainB (d1codeB) 16k (92.45/92.55/91.6); A_nblin (dcode) 4k (90.65/88.4/85.85/87.1 for 4k/16k/64k/256k);
   B_nblin (d1code) 4k (85.6/85.1/82.2/82.45). Finals launched with these (code/small_jobs3.sh).
 - ~10:42 H6 CURRICULUM/DIET (selection evidence: W56b NoBrain screens on val/valood only, workers/w56b/REPORT/PLAN; d1code+dlo
   valood 93.5 vs 88.1 base). diet.py `dlo` replaces the 1,536 unlabelled jump curves with labelled random smooth curves
   (no held-out family generators). Finals, whatever W56b's full-brain screens show:
   B_full_dlo (d1code, dlo, 32k, 8 ep) s0,s1,s2 ; B_nobrain_dlo (NoBrain, d1code, dlo, eta 4k as the base selection) s0-4 ;
   B_full_moreid s0,s1 and B_nobrain_moreid s0-4 (label-count control: +1,536 labelled curves from the SAME train families).
   A_full_dlo (dcode, dlo) s0,s1 ; A_nobrain_dlo s0-4.
   Questions: does the diet raise family/composition concavity for the brain (concavity primary)? does the brain gain more than
   NoBrain (H1 rule)? dlo vs moreid separates diversity from label count. Caveat noted in advance: dlo brings train closer to
   valood (W56b: NN distance .065 -> .033), so gains may be coverage, not better derivation.
 - ~11:45 H7 LOCAL MBON HOMEOSTASIS (motivated by C2 interim mechanism, val/valood only: full-brain flat MBONs are KCapbp-
   dominated and receive ~2.6% active KC input). run_t --p2 homeo: per-MBON intrinsic bias, db = eta_h*(10 Hz - rate_m)/100,
   |b|<=10 mV; local, 96 params, no edge change. Selection (seed 0, dcode, 32k, 8 ep, val+valood mean): eta_h in {0.25, 1.0};
   winner -> A_fullH s0,s1,s2 finals, compared with A_full (5 seeds) and A_nobrain. Reported whatever the outcome; if neither
   setting beats A_full s0's selection score (mean(val,valood) of F1_dcode_s0 = 92.15; corrected from a mistyped 91.7 within a minute, before any H7 run) the finals still run with the better one.
 - ~11:56 full-brain fairness selection (seed 0, mean(val,valood)): 32k/8ep (F1_s0) 92.15; 8k 89.95; 64k 90.65; 128k 90.0;
   32k/16ep 91.95 -> no setting beats 32k/8ep by >1 pp; A_fullT NOT run (as pre-registered). H7 selection: eta_h .25 -> 91.45,
   1.0 -> 91.5 (both below 92.15); A_fullH finals with eta_h 1.0 as pre-registered.
 - ~11:58 extra seeds to reduce n for thin arms (decided on n alone, all reported whatever the outcome; original-seed results
   already known): A_full_dlo s2, B_full_dlo s3, B_mb s1, A_shufdeg s2, A_dcodeP s2.
 - ~12:27 (W56b recommendation, workers/w56b/REPORT.md; selection-only evidence): B_fullB_dlo (d1codeB + dlo, full brain) s0-2;
   and the control W56b names as decisive for "brain derives concavity": B_nblin_dlo (NoBrain linear, d1code + dlo, eta 4k) s0-2.
   Claim "brain-derived 2nd-order" only if B_full_dlo concavity OOD > B_nblin_dlo by >2 pooled SD (p<.05). Reported regardless.
