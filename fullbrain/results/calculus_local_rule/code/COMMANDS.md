# Commands for every run in `../runs/`

Reconstructed from the `args` block stored in each run JSON (only non-default flags are shown). Run from the study
workspace root; see [../README.md](../README.md#code-and-reproduction) for the external dependencies. The four reused finals `F1_dcode_s0–2` and
`F2_mbonly_dcode_s0` were produced by the preceding sprint's `run_t.py`, whose training engine is byte-identical to this one
(connectome hash `1e7dbe02…`; see [../analyses/audit.md](../analyses/audit.md)). `--final` marks the pre-registered runs that
evaluate the sealed test splits; all other runs use the selection splits (val, valood) only.

## Final (sealed-test) runs (92)

| run | command |
|---|---|
| `A_dcodeP_s0` | `python3 code/run_t.py --name A_dcodeP_s0 --prog dcodeP --S 100 --R 50 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_dcodeP_s1` | `python3 code/run_t.py --name A_dcodeP_s1 --prog dcodeP --S 100 --R 50 --seed 1 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_dcodeP_s2` | `python3 code/run_t.py --name A_dcodeP_s2 --prog dcodeP --S 100 --R 50 --seed 2 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_fullB_s0` | `python3 code/run_t.py --name A_fullB_s0 --prog dcodeB --S 100 --R 50 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_fullB_s1` | `python3 code/run_t.py --name A_fullB_s1 --prog dcodeB --S 100 --R 50 --seed 1 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_fullB_s2` | `python3 code/run_t.py --name A_fullB_s2 --prog dcodeB --S 100 --R 50 --seed 2 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_fullH_s0` | `python3 code/run_t.py --name A_fullH_s0 --prog dcode --S 100 --R 50 --eta 32000 --epochs 8 --p2 homeo --eta_h 1 --final --eval_every 0` |
| `A_fullH_s1` | `python3 code/run_t.py --name A_fullH_s1 --prog dcode --S 100 --R 50 --seed 1 --eta 32000 --epochs 8 --p2 homeo --eta_h 1 --final --eval_every 0` |
| `A_fullH_s2` | `python3 code/run_t.py --name A_fullH_s2 --prog dcode --S 100 --R 50 --seed 2 --eta 32000 --epochs 8 --p2 homeo --eta_h 1 --final --eval_every 0` |
| `A_full_dlo_s0` | `python3 code/run_t.py --name A_full_dlo_s0 --prog dcode --S 100 --R 50 --eta 32000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `A_full_dlo_s1` | `python3 code/run_t.py --name A_full_dlo_s1 --prog dcode --S 100 --R 50 --seed 1 --eta 32000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `A_full_dlo_s2` | `python3 code/run_t.py --name A_full_dlo_s2 --prog dcode --S 100 --R 50 --seed 2 --eta 32000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `A_full_s3` | `python3 code/run_t.py --name A_full_s3 --prog dcode --S 100 --R 50 --seed 3 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_full_s4` | `python3 code/run_t.py --name A_full_s4 --prog dcode --S 100 --R 50 --seed 4 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_mb_s1` | `python3 code/run_t.py --name A_mb_s1 --prog dcode --S 100 --R 50 --variant mb_only --seed 1 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_mb_s2` | `python3 code/run_t.py --name A_mb_s2 --prog dcode --S 100 --R 50 --variant mb_only --seed 2 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_nb043_s0` | `python3 code/run_t.py --name A_nb043_s0 --prog dcode --variant nobrain --eta 128000 --epochs 8 --final --eval_every 0 --kc_active 0.043` |
| `A_nb043_s1` | `python3 code/run_t.py --name A_nb043_s1 --prog dcode --variant nobrain --seed 1 --eta 128000 --epochs 8 --final --eval_every 0 --kc_active 0.043` |
| `A_nb043_s2` | `python3 code/run_t.py --name A_nb043_s2 --prog dcode --variant nobrain --seed 2 --eta 128000 --epochs 8 --final --eval_every 0 --kc_active 0.043` |
| `A_nb043_s3` | `python3 code/run_t.py --name A_nb043_s3 --prog dcode --variant nobrain --seed 3 --eta 128000 --epochs 8 --final --eval_every 0 --kc_active 0.043` |
| `A_nb043_s4` | `python3 code/run_t.py --name A_nb043_s4 --prog dcode --variant nobrain --seed 4 --eta 128000 --epochs 8 --final --eval_every 0 --kc_active 0.043` |
| `A_nblin_s0` | `python3 code/run_t.py --name A_nblin_s0 --prog dcode --variant nobrain_linear --eta 4000 --epochs 8 --final --eval_every 0` |
| `A_nblin_s1` | `python3 code/run_t.py --name A_nblin_s1 --prog dcode --variant nobrain_linear --seed 1 --eta 4000 --epochs 8 --final --eval_every 0` |
| `A_nblin_s2` | `python3 code/run_t.py --name A_nblin_s2 --prog dcode --variant nobrain_linear --seed 2 --eta 4000 --epochs 8 --final --eval_every 0` |
| `A_nobrainB_s0` | `python3 code/run_t.py --name A_nobrainB_s0 --prog dcodeB --variant nobrain --eta 16000 --epochs 8 --final --eval_every 0` |
| `A_nobrainB_s1` | `python3 code/run_t.py --name A_nobrainB_s1 --prog dcodeB --variant nobrain --seed 1 --eta 16000 --epochs 8 --final --eval_every 0` |
| `A_nobrainB_s2` | `python3 code/run_t.py --name A_nobrainB_s2 --prog dcodeB --variant nobrain --seed 2 --eta 16000 --epochs 8 --final --eval_every 0` |
| `A_nobrainB_s3` | `python3 code/run_t.py --name A_nobrainB_s3 --prog dcodeB --variant nobrain --seed 3 --eta 16000 --epochs 8 --final --eval_every 0` |
| `A_nobrainB_s4` | `python3 code/run_t.py --name A_nobrainB_s4 --prog dcodeB --variant nobrain --seed 4 --eta 16000 --epochs 8 --final --eval_every 0` |
| `A_nobrain_dlo_s0` | `python3 code/run_t.py --name A_nobrain_dlo_s0 --prog dcode --variant nobrain --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `A_nobrain_dlo_s1` | `python3 code/run_t.py --name A_nobrain_dlo_s1 --prog dcode --variant nobrain --seed 1 --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `A_nobrain_dlo_s2` | `python3 code/run_t.py --name A_nobrain_dlo_s2 --prog dcode --variant nobrain --seed 2 --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `A_nobrain_dlo_s3` | `python3 code/run_t.py --name A_nobrain_dlo_s3 --prog dcode --variant nobrain --seed 3 --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `A_nobrain_dlo_s4` | `python3 code/run_t.py --name A_nobrain_dlo_s4 --prog dcode --variant nobrain --seed 4 --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `A_nobrain_s0` | `python3 code/run_t.py --name A_nobrain_s0 --prog dcode --variant nobrain --eta 4000 --epochs 8 --final --eval_every 0` |
| `A_nobrain_s1` | `python3 code/run_t.py --name A_nobrain_s1 --prog dcode --variant nobrain --seed 1 --eta 4000 --epochs 8 --final --eval_every 0` |
| `A_nobrain_s2` | `python3 code/run_t.py --name A_nobrain_s2 --prog dcode --variant nobrain --seed 2 --eta 4000 --epochs 8 --final --eval_every 0` |
| `A_nobrain_s3` | `python3 code/run_t.py --name A_nobrain_s3 --prog dcode --variant nobrain --seed 3 --eta 4000 --epochs 8 --final --eval_every 0` |
| `A_nobrain_s4` | `python3 code/run_t.py --name A_nobrain_s4 --prog dcode --variant nobrain --seed 4 --eta 4000 --epochs 8 --final --eval_every 0` |
| `A_pnkc_s0` | `python3 code/run_t.py --name A_pnkc_s0 --prog dcode --S 100 --R 50 --variant pnkc_shuf --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_pnkc_s1` | `python3 code/run_t.py --name A_pnkc_s1 --prog dcode --S 100 --R 50 --variant pnkc_shuf --seed 1 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_pnkc_s2` | `python3 code/run_t.py --name A_pnkc_s2 --prog dcode --S 100 --R 50 --variant pnkc_shuf --seed 2 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_shufdeg_s0` | `python3 code/run_t.py --name A_shufdeg_s0 --prog dcode --S 100 --R 50 --variant shuffle_deg --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_shufdeg_s1` | `python3 code/run_t.py --name A_shufdeg_s1 --prog dcode --S 100 --R 50 --variant shuffle_deg --seed 1 --eta 32000 --epochs 8 --final --eval_every 0` |
| `A_shufdeg_s2` | `python3 code/run_t.py --name A_shufdeg_s2 --prog dcode --S 100 --R 50 --variant shuffle_deg --seed 2 --eta 32000 --epochs 8 --final --eval_every 0` |
| `B_fullB_dlo_s0` | `python3 code/run_t.py --name B_fullB_dlo_s0 --prog d1codeB --S 100 --R 50 --eta 32000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_fullB_dlo_s1` | `python3 code/run_t.py --name B_fullB_dlo_s1 --prog d1codeB --S 100 --R 50 --seed 1 --eta 32000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_fullB_dlo_s2` | `python3 code/run_t.py --name B_fullB_dlo_s2 --prog d1codeB --S 100 --R 50 --seed 2 --eta 32000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_fullB_s0` | `python3 code/run_t.py --name B_fullB_s0 --prog d1codeB --S 100 --R 50 --eta 32000 --epochs 8 --final --eval_every 0` |
| `B_fullB_s1` | `python3 code/run_t.py --name B_fullB_s1 --prog d1codeB --S 100 --R 50 --seed 1 --eta 32000 --epochs 8 --final --eval_every 0` |
| `B_fullB_s2` | `python3 code/run_t.py --name B_fullB_s2 --prog d1codeB --S 100 --R 50 --seed 2 --eta 32000 --epochs 8 --final --eval_every 0` |
| `B_full_dlo_s0` | `python3 code/run_t.py --name B_full_dlo_s0 --prog d1code --S 100 --R 50 --eta 32000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_full_dlo_s1` | `python3 code/run_t.py --name B_full_dlo_s1 --prog d1code --S 100 --R 50 --seed 1 --eta 32000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_full_dlo_s2` | `python3 code/run_t.py --name B_full_dlo_s2 --prog d1code --S 100 --R 50 --seed 2 --eta 32000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_full_dlo_s3` | `python3 code/run_t.py --name B_full_dlo_s3 --prog d1code --S 100 --R 50 --seed 3 --eta 32000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_full_moreid_s0` | `python3 code/run_t.py --name B_full_moreid_s0 --prog d1code --S 100 --R 50 --eta 32000 --epochs 8 --final --eval_every 0 --diet moreid` |
| `B_full_moreid_s1` | `python3 code/run_t.py --name B_full_moreid_s1 --prog d1code --S 100 --R 50 --seed 1 --eta 32000 --epochs 8 --final --eval_every 0 --diet moreid` |
| `B_full_s0` | `python3 code/run_t.py --name B_full_s0 --prog d1code --S 100 --R 50 --eta 32000 --epochs 8 --final --eval_every 0` |
| `B_full_s1` | `python3 code/run_t.py --name B_full_s1 --prog d1code --S 100 --R 50 --seed 1 --eta 32000 --epochs 8 --final --eval_every 0` |
| `B_full_s2` | `python3 code/run_t.py --name B_full_s2 --prog d1code --S 100 --R 50 --seed 2 --eta 32000 --epochs 8 --final --eval_every 0` |
| `B_mb_s0` | `python3 code/run_t.py --name B_mb_s0 --prog d1code --S 100 --R 50 --variant mb_only --eta 32000 --epochs 8 --final --eval_every 0` |
| `B_mb_s1` | `python3 code/run_t.py --name B_mb_s1 --prog d1code --S 100 --R 50 --variant mb_only --seed 1 --eta 32000 --epochs 8 --final --eval_every 0` |
| `B_nblin_dlo_s0` | `python3 code/run_t.py --name B_nblin_dlo_s0 --prog d1code --variant nobrain_linear --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_nblin_dlo_s1` | `python3 code/run_t.py --name B_nblin_dlo_s1 --prog d1code --variant nobrain_linear --seed 1 --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_nblin_dlo_s2` | `python3 code/run_t.py --name B_nblin_dlo_s2 --prog d1code --variant nobrain_linear --seed 2 --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_nblin_s0` | `python3 code/run_t.py --name B_nblin_s0 --prog d1code --variant nobrain_linear --eta 4000 --epochs 8 --final --eval_every 0` |
| `B_nblin_s1` | `python3 code/run_t.py --name B_nblin_s1 --prog d1code --variant nobrain_linear --seed 1 --eta 4000 --epochs 8 --final --eval_every 0` |
| `B_nblin_s2` | `python3 code/run_t.py --name B_nblin_s2 --prog d1code --variant nobrain_linear --seed 2 --eta 4000 --epochs 8 --final --eval_every 0` |
| `B_nobrainB_s0` | `python3 code/run_t.py --name B_nobrainB_s0 --prog d1codeB --variant nobrain --eta 16000 --epochs 8 --final --eval_every 0` |
| `B_nobrainB_s1` | `python3 code/run_t.py --name B_nobrainB_s1 --prog d1codeB --variant nobrain --seed 1 --eta 16000 --epochs 8 --final --eval_every 0` |
| `B_nobrainB_s2` | `python3 code/run_t.py --name B_nobrainB_s2 --prog d1codeB --variant nobrain --seed 2 --eta 16000 --epochs 8 --final --eval_every 0` |
| `B_nobrainB_s3` | `python3 code/run_t.py --name B_nobrainB_s3 --prog d1codeB --variant nobrain --seed 3 --eta 16000 --epochs 8 --final --eval_every 0` |
| `B_nobrainB_s4` | `python3 code/run_t.py --name B_nobrainB_s4 --prog d1codeB --variant nobrain --seed 4 --eta 16000 --epochs 8 --final --eval_every 0` |
| `B_nobrain_dlo_s0` | `python3 code/run_t.py --name B_nobrain_dlo_s0 --prog d1code --variant nobrain --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_nobrain_dlo_s1` | `python3 code/run_t.py --name B_nobrain_dlo_s1 --prog d1code --variant nobrain --seed 1 --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_nobrain_dlo_s2` | `python3 code/run_t.py --name B_nobrain_dlo_s2 --prog d1code --variant nobrain --seed 2 --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_nobrain_dlo_s3` | `python3 code/run_t.py --name B_nobrain_dlo_s3 --prog d1code --variant nobrain --seed 3 --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_nobrain_dlo_s4` | `python3 code/run_t.py --name B_nobrain_dlo_s4 --prog d1code --variant nobrain --seed 4 --eta 4000 --epochs 8 --final --eval_every 0 --diet dlo` |
| `B_nobrain_moreid_s0` | `python3 code/run_t.py --name B_nobrain_moreid_s0 --prog d1code --variant nobrain --eta 4000 --epochs 8 --final --eval_every 0 --diet moreid` |
| `B_nobrain_moreid_s1` | `python3 code/run_t.py --name B_nobrain_moreid_s1 --prog d1code --variant nobrain --seed 1 --eta 4000 --epochs 8 --final --eval_every 0 --diet moreid` |
| `B_nobrain_moreid_s2` | `python3 code/run_t.py --name B_nobrain_moreid_s2 --prog d1code --variant nobrain --seed 2 --eta 4000 --epochs 8 --final --eval_every 0 --diet moreid` |
| `B_nobrain_moreid_s3` | `python3 code/run_t.py --name B_nobrain_moreid_s3 --prog d1code --variant nobrain --seed 3 --eta 4000 --epochs 8 --final --eval_every 0 --diet moreid` |
| `B_nobrain_moreid_s4` | `python3 code/run_t.py --name B_nobrain_moreid_s4 --prog d1code --variant nobrain --seed 4 --eta 4000 --epochs 8 --final --eval_every 0 --diet moreid` |
| `B_nobrain_s0` | `python3 code/run_t.py --name B_nobrain_s0 --prog d1code --variant nobrain --eta 4000 --epochs 8 --final --eval_every 0` |
| `B_nobrain_s1` | `python3 code/run_t.py --name B_nobrain_s1 --prog d1code --variant nobrain --seed 1 --eta 4000 --epochs 8 --final --eval_every 0` |
| `B_nobrain_s2` | `python3 code/run_t.py --name B_nobrain_s2 --prog d1code --variant nobrain --seed 2 --eta 4000 --epochs 8 --final --eval_every 0` |
| `B_nobrain_s3` | `python3 code/run_t.py --name B_nobrain_s3 --prog d1code --variant nobrain --seed 3 --eta 4000 --epochs 8 --final --eval_every 0` |
| `B_nobrain_s4` | `python3 code/run_t.py --name B_nobrain_s4 --prog d1code --variant nobrain --seed 4 --eta 4000 --epochs 8 --final --eval_every 0` |
| `F1_dcode_s0` | `python3 code/run_t.py --name F1_dcode_s0 --prog dcode --S 100 --R 50 --eta 32000 --epochs 8 --final --eval_every 0` |
| `F1_dcode_s1` | `python3 code/run_t.py --name F1_dcode_s1 --prog dcode --S 100 --R 50 --seed 1 --eta 32000 --epochs 8 --final --eval_every 0` |
| `F1_dcode_s2` | `python3 code/run_t.py --name F1_dcode_s2 --prog dcode --S 100 --R 50 --seed 2 --eta 32000 --epochs 8 --final --eval_every 0` |
| `F2_mbonly_dcode_s0` | `python3 code/run_t.py --name F2_mbonly_dcode_s0 --prog dcode --S 100 --R 50 --variant mb_only --eta 32000 --epochs 8 --final --eval_every 0` |

## Selection-only runs (val/valood; η grids, fairness checks, health checks, d1 screens) (62)

| run | command |
|---|---|
| `chk_pnkc_frozen` | `python3 code/run_t.py --name chk_pnkc_frozen --arm frozen --prog dcode --S 100 --R 50 --variant pnkc_shuf` |
| `chk_shufdeg_frozen` | `python3 code/run_t.py --name chk_shufdeg_frozen --arm frozen --prog dcode --S 100 --R 50 --variant shuffle_deg` |
| `sel_fullH_eh0.25` | `python3 code/run_t.py --name sel_fullH_eh0.25 --prog dcode --S 100 --R 50 --eta 32000 --epochs 8 --p2 homeo --eta_h 0.25 --eval_every 0` |
| `sel_fullH_eh1` | `python3 code/run_t.py --name sel_fullH_eh1 --prog dcode --S 100 --R 50 --eta 32000 --epochs 8 --p2 homeo --eta_h 1 --eval_every 0` |
| `sel_full_dcode_ep16` | `python3 code/run_t.py --name sel_full_dcode_ep16 --prog dcode --S 100 --R 50 --eta 32000 --epochs 16 --eval_every 0` |
| `sel_full_dcode_eta128k` | `python3 code/run_t.py --name sel_full_dcode_eta128k --prog dcode --S 100 --R 50 --eta 128000 --epochs 8 --eval_every 0` |
| `sel_full_dcode_eta64k` | `python3 code/run_t.py --name sel_full_dcode_eta64k --prog dcode --S 100 --R 50 --eta 64000 --epochs 8 --eval_every 0` |
| `sel_full_dcode_eta8k` | `python3 code/run_t.py --name sel_full_dcode_eta8k --prog dcode --S 100 --R 50 --eta 8000 --epochs 8 --eval_every 0` |
| `sel_nb043_dcode_eta128000` | `python3 code/run_t.py --name sel_nb043_dcode_eta128000 --prog dcode --variant nobrain --eta 128000 --epochs 8 --eval_every 0 --kc_active 0.043` |
| `sel_nb043_dcode_eta16000` | `python3 code/run_t.py --name sel_nb043_dcode_eta16000 --prog dcode --variant nobrain --eta 16000 --epochs 8 --eval_every 0 --kc_active 0.043` |
| `sel_nb043_dcode_eta2000` | `python3 code/run_t.py --name sel_nb043_dcode_eta2000 --prog dcode --variant nobrain --epochs 8 --eval_every 0 --kc_active 0.043` |
| `sel_nb043_dcode_eta32000` | `python3 code/run_t.py --name sel_nb043_dcode_eta32000 --prog dcode --variant nobrain --eta 32000 --epochs 8 --eval_every 0 --kc_active 0.043` |
| `sel_nb043_dcode_eta4000` | `python3 code/run_t.py --name sel_nb043_dcode_eta4000 --prog dcode --variant nobrain --eta 4000 --epochs 8 --eval_every 0 --kc_active 0.043` |
| `sel_nb043_dcode_eta64000` | `python3 code/run_t.py --name sel_nb043_dcode_eta64000 --prog dcode --variant nobrain --eta 64000 --epochs 8 --eval_every 0 --kc_active 0.043` |
| `sel_nb043_dcode_eta8000` | `python3 code/run_t.py --name sel_nb043_dcode_eta8000 --prog dcode --variant nobrain --eta 8000 --epochs 8 --eval_every 0 --kc_active 0.043` |
| `sel_nbB_d1codeB_eta16000` | `python3 code/run_t.py --name sel_nbB_d1codeB_eta16000 --prog d1codeB --variant nobrain --eta 16000 --epochs 8 --eval_every 0` |
| `sel_nbB_d1codeB_eta4000` | `python3 code/run_t.py --name sel_nbB_d1codeB_eta4000 --prog d1codeB --variant nobrain --eta 4000 --epochs 8 --eval_every 0` |
| `sel_nbB_d1codeB_eta64000` | `python3 code/run_t.py --name sel_nbB_d1codeB_eta64000 --prog d1codeB --variant nobrain --eta 64000 --epochs 8 --eval_every 0` |
| `sel_nbB_dcodeB_eta16000` | `python3 code/run_t.py --name sel_nbB_dcodeB_eta16000 --prog dcodeB --variant nobrain --eta 16000 --epochs 8 --eval_every 0` |
| `sel_nbB_dcodeB_eta4000` | `python3 code/run_t.py --name sel_nbB_dcodeB_eta4000 --prog dcodeB --variant nobrain --eta 4000 --epochs 8 --eval_every 0` |
| `sel_nbB_dcodeB_eta64000` | `python3 code/run_t.py --name sel_nbB_dcodeB_eta64000 --prog dcodeB --variant nobrain --eta 64000 --epochs 8 --eval_every 0` |
| `sel_nb_d1code_eta128000` | `python3 code/run_t.py --name sel_nb_d1code_eta128000 --prog d1code --variant nobrain --eta 128000 --epochs 8 --eval_every 0` |
| `sel_nb_d1code_eta16000` | `python3 code/run_t.py --name sel_nb_d1code_eta16000 --prog d1code --variant nobrain --eta 16000 --epochs 8 --eval_every 0` |
| `sel_nb_d1code_eta32000` | `python3 code/run_t.py --name sel_nb_d1code_eta32000 --prog d1code --variant nobrain --eta 32000 --epochs 8 --eval_every 0` |
| `sel_nb_d1code_eta4000` | `python3 code/run_t.py --name sel_nb_d1code_eta4000 --prog d1code --variant nobrain --eta 4000 --epochs 8 --eval_every 0` |
| `sel_nb_d1code_eta64000` | `python3 code/run_t.py --name sel_nb_d1code_eta64000 --prog d1code --variant nobrain --eta 64000 --epochs 8 --eval_every 0` |
| `sel_nb_d1code_eta8000` | `python3 code/run_t.py --name sel_nb_d1code_eta8000 --prog d1code --variant nobrain --eta 8000 --epochs 8 --eval_every 0` |
| `sel_nb_dcode_eta128000` | `python3 code/run_t.py --name sel_nb_dcode_eta128000 --prog dcode --variant nobrain --eta 128000 --epochs 8 --eval_every 0` |
| `sel_nb_dcode_eta16000` | `python3 code/run_t.py --name sel_nb_dcode_eta16000 --prog dcode --variant nobrain --eta 16000 --epochs 8 --eval_every 0` |
| `sel_nb_dcode_eta32000` | `python3 code/run_t.py --name sel_nb_dcode_eta32000 --prog dcode --variant nobrain --eta 32000 --epochs 8 --eval_every 0` |
| `sel_nb_dcode_eta4000` | `python3 code/run_t.py --name sel_nb_dcode_eta4000 --prog dcode --variant nobrain --eta 4000 --epochs 8 --eval_every 0` |
| `sel_nb_dcode_eta64000` | `python3 code/run_t.py --name sel_nb_dcode_eta64000 --prog dcode --variant nobrain --eta 64000 --epochs 8 --eval_every 0` |
| `sel_nb_dcode_eta8000` | `python3 code/run_t.py --name sel_nb_dcode_eta8000 --prog dcode --variant nobrain --eta 8000 --epochs 8 --eval_every 0` |
| `sel_nblin_d1code_eta16000` | `python3 code/run_t.py --name sel_nblin_d1code_eta16000 --prog d1code --variant nobrain_linear --eta 16000 --epochs 8 --eval_every 0` |
| `sel_nblin_d1code_eta256000` | `python3 code/run_t.py --name sel_nblin_d1code_eta256000 --prog d1code --variant nobrain_linear --eta 256000 --epochs 8 --eval_every 0` |
| `sel_nblin_d1code_eta4000` | `python3 code/run_t.py --name sel_nblin_d1code_eta4000 --prog d1code --variant nobrain_linear --eta 4000 --epochs 8 --eval_every 0` |
| `sel_nblin_d1code_eta64000` | `python3 code/run_t.py --name sel_nblin_d1code_eta64000 --prog d1code --variant nobrain_linear --eta 64000 --epochs 8 --eval_every 0` |
| `sel_nblin_dcode_eta16000` | `python3 code/run_t.py --name sel_nblin_dcode_eta16000 --prog dcode --variant nobrain_linear --eta 16000 --epochs 8 --eval_every 0` |
| `sel_nblin_dcode_eta256000` | `python3 code/run_t.py --name sel_nblin_dcode_eta256000 --prog dcode --variant nobrain_linear --eta 256000 --epochs 8 --eval_every 0` |
| `sel_nblin_dcode_eta4000` | `python3 code/run_t.py --name sel_nblin_dcode_eta4000 --prog dcode --variant nobrain_linear --eta 4000 --epochs 8 --eval_every 0` |
| `sel_nblin_dcode_eta64000` | `python3 code/run_t.py --name sel_nblin_dcode_eta64000 --prog dcode --variant nobrain_linear --eta 64000 --epochs 8 --eval_every 0` |
| `w56b_F1_d1code_dlo` | `python3 code/run_t.py --name w56b_F1_d1code_dlo --prog d1code --S 100 --R 50 --eta 32000 --epochs 8 --eval_every 0 --diet dlo` |
| `w56b_F2_d1code_moreid` | `python3 code/run_t.py --name w56b_F2_d1code_moreid --prog d1code --S 100 --R 50 --eta 32000 --epochs 8 --eval_every 0 --diet moreid` |
| `w56b_F3_d1codeB_dlo` | `python3 code/run_t.py --name w56b_F3_d1codeB_dlo --prog d1codeB --S 100 --R 50 --eta 32000 --epochs 8 --eval_every 0 --diet dlo` |
| `w56b_nb_d1codeB_dlo` | `python3 code/run_t.py --name w56b_nb_d1codeB_dlo --prog d1codeB --variant nobrain --eta 4000 --epochs 8 --eval_every 0 --diet dlo` |
| `w56b_nb_d1code_dlo` | `python3 code/run_t.py --name w56b_nb_d1code_dlo --prog d1code --variant nobrain --eta 4000 --epochs 8 --eval_every 0 --diet dlo` |
| `w56b_nb_d1code_ep32` | `python3 code/run_t.py --name w56b_nb_d1code_ep32 --prog d1code --variant nobrain --eta 4000 --epochs 32 --eval_every 0` |
| `w56b_nb_d1code_moreid` | `python3 code/run_t.py --name w56b_nb_d1code_moreid --prog d1code --variant nobrain --eta 4000 --epochs 8 --eval_every 0 --diet moreid` |
| `w56b_nb_d1code_ref` | `python3 code/run_t.py --name w56b_nb_d1code_ref --prog d1code --variant nobrain --eta 4000 --epochs 8 --eval_every 0` |
| `w56b_nb_d1lin` | `python3 code/run_t.py --name w56b_nb_d1lin --prog d1lin --variant nobrain --eta 4000 --epochs 8 --eval_every 0` |
| `w56b_nb_d1lin16` | `python3 code/run_t.py --name w56b_nb_d1lin16 --prog d1lin --variant nobrain --eta 16000 --epochs 8 --eval_every 0` |
| `w56b_nb_d1lin_dlo` | `python3 code/run_t.py --name w56b_nb_d1lin_dlo --prog d1lin --variant nobrain --eta 4000 --epochs 8 --eval_every 0 --diet dlo` |
| `w56b_nb_onoffc_w3g5` | `python3 code/run_t.py --name w56b_nb_onoffc_w3g5 --prog onoffc_w3_s1_g5 --variant nobrain --eta 4000 --epochs 8 --eval_every 0` |
| `w56b_nb_onoffc_w3g5_dlo` | `python3 code/run_t.py --name w56b_nb_onoffc_w3g5_dlo --prog onoffc_w3_s1_g5 --variant nobrain --eta 4000 --epochs 8 --eval_every 0 --diet dlo` |
| `w56b_nb_q_d1lin` | `python3 code/run_t.py --name w56b_nb_q_d1lin --prog d1code --qprog '0,1,2:d1code;3:d1lin' --variant nobrain --eta 4000 --epochs 8 --eval_every 0` |
| `w56b_nb_q_d1lin_dlo` | `python3 code/run_t.py --name w56b_nb_q_d1lin_dlo --prog d1code --qprog '0,1,2:d1code;3:d1lin' --variant nobrain --eta 4000 --epochs 8 --eval_every 0 --diet dlo` |
| `w56b_nb_q_onoffc_d1` | `python3 code/run_t.py --name w56b_nb_q_onoffc_d1 --prog d1code --qprog '0,1,2:d1code;3:onoffc_w3_s1_g5' --variant nobrain --eta 4000 --epochs 8 --eval_every 0` |
| `w56b_nb_q_onoffc_d1_dlo` | `python3 code/run_t.py --name w56b_nb_q_onoffc_d1_dlo --prog d1code --qprog '0,1,2:d1code;3:onoffc_w3_s1_g5' --variant nobrain --eta 4000 --epochs 8 --eval_every 0 --diet dlo` |
| `w56b_nb_q_self` | `python3 code/run_t.py --name w56b_nb_q_self --prog d1code --qprog '0,1,2:d1code;3:d1code' --variant nobrain --eta 4000 --epochs 8 --eval_every 0 --diet dlo` |
| `w56b_nblin_d1codeB_base` | `python3 code/run_t.py --name w56b_nblin_d1codeB_base --prog d1codeB --variant nobrain_linear --eta 4000 --epochs 8 --eval_every 0` |
| `w56b_nblin_d1codeB_dlo` | `python3 code/run_t.py --name w56b_nblin_d1codeB_dlo --prog d1codeB --variant nobrain_linear --eta 4000 --epochs 8 --eval_every 0 --diet dlo` |
| `w56b_nblin_d1code_dlo` | `python3 code/run_t.py --name w56b_nblin_d1code_dlo --prog d1code --variant nobrain_linear --eta 4000 --epochs 8 --eval_every 0 --diet dlo` |

## Memory probes (`../memory/`)

| run | command |
|---|---|
| `mem_full_w0` | `python3 code/memprobe.py --variant full --name full_w0` |
| `mem_mb_w0` | `python3 code/memprobe.py --variant mb_only --name mb_w0` |
| `mem_full_A_full_s3` | `python3 code/memprobe.py --variant full --ckpt ckpt/A_full_s3.npz --name full_A_full_s3` |
