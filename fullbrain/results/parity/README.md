# Parity: reference checkpoints evaluated by the Rust engine

Each reference checkpoint (learned KC→MBON weights + its stored fixed decoder) is evaluated by the Rust CUDA engine
on the identical splits (bit-identical stimuli). "calib err" recomputes the decoder calibration mean from the initial
brain and compares it with the stored one. Accuracy %, mean over heads; Δ = largest per-head difference.

| checkpoint | eval | split | Rust mean | reference mean | max per-head Δ (pp) |
|---|---|---|---:|---:|---:|
| calculus_bptt_full_counts_s0 | init_eval | composition | 34.05 | 34.05 | 0.00 |
| calculus_bptt_full_counts_s0 | init_eval | family | 23.49 | 23.49 | 0.00 |
| calculus_bptt_full_counts_s0 | init_eval | iid | 35.94 | 35.87 | 0.26 |
| calculus_bptt_full_counts_s0 | init_eval | parameter | 27.99 | 28.06 | 0.26 |
| calculus_bptt_full_counts_s0 | init_eval | val | 32.62 | 32.62 | 0.00 |
| calculus_bptt_full_counts_s0 | final_eval | composition | 41.54 | 41.60 | 0.26 |
| calculus_bptt_full_counts_s0 | final_eval | family | 41.14 | 41.14 | 0.00 |
| calculus_bptt_full_counts_s0 | final_eval | iid | 44.21 | 44.21 | 0.00 |
| calculus_bptt_full_counts_s0 | final_eval | parameter | 35.22 | 35.22 | 0.00 |
| calculus_bptt_full_counts_s0 | final_eval | val | 44.14 | 44.14 | 0.00 |
| final_calculus_rule_hw_s0 | init_eval | composition | 34.05 | 34.05 | 0.00 |
| final_calculus_rule_hw_s0 | init_eval | family | 23.49 | 23.49 | 0.00 |
| final_calculus_rule_hw_s0 | init_eval | iid | 35.94 | 35.94 | 0.00 |
| final_calculus_rule_hw_s0 | init_eval | parameter | 27.99 | 28.06 | 0.26 |
| final_calculus_rule_hw_s0 | init_eval | val | 32.62 | 32.62 | 0.00 |
| final_calculus_rule_hw_s0 | final_eval | composition | 44.47 | 44.47 | 0.00 |
| final_calculus_rule_hw_s0 | final_eval | family | 44.23 | 44.23 | 0.00 |
| final_calculus_rule_hw_s0 | final_eval | iid | 62.11 | 62.11 | 0.00 |
| final_calculus_rule_hw_s0 | final_eval | parameter | 41.02 | 41.02 | 0.00 |
| final_calculus_rule_hw_s0 | final_eval | val | 63.28 | 63.28 | 0.00 |
| final_calculus_rule_hl_s0 | init_eval | composition | 34.05 | 34.05 | 0.00 |
| final_calculus_rule_hl_s0 | init_eval | family | 23.49 | 23.49 | 0.00 |
| final_calculus_rule_hl_s0 | init_eval | iid | 35.94 | 35.94 | 0.00 |
| final_calculus_rule_hl_s0 | init_eval | parameter | 27.99 | 28.06 | 0.26 |
| final_calculus_rule_hl_s0 | init_eval | val | 32.62 | 32.62 | 0.00 |
| final_calculus_rule_hl_s0 | final_eval | composition | 51.17 | 51.17 | 0.00 |
| final_calculus_rule_hl_s0 | final_eval | family | 52.36 | 52.36 | 0.00 |
| final_calculus_rule_hl_s0 | final_eval | iid | 67.84 | 67.84 | 0.00 |
| final_calculus_rule_hl_s0 | final_eval | parameter | 42.84 | 42.84 | 0.00 |
| final_calculus_rule_hl_s0 | final_eval | val | 69.79 | 69.79 | 0.00 |
| final_calculus_rule_cma_s0 | init_eval | composition | 34.05 | 34.05 | 0.00 |
| final_calculus_rule_cma_s0 | init_eval | family | 23.49 | 23.49 | 0.00 |
| final_calculus_rule_cma_s0 | init_eval | iid | 35.94 | 35.94 | 0.00 |
| final_calculus_rule_cma_s0 | init_eval | parameter | 27.99 | 28.06 | 0.26 |
| final_calculus_rule_cma_s0 | init_eval | val | 32.62 | 32.62 | 0.00 |
| final_calculus_rule_cma_s0 | final_eval | composition | 41.99 | 41.99 | 0.00 |
| final_calculus_rule_cma_s0 | final_eval | family | 43.84 | 43.84 | 0.00 |
| final_calculus_rule_cma_s0 | final_eval | iid | 57.36 | 57.36 | 0.00 |
| final_calculus_rule_cma_s0 | final_eval | parameter | 40.56 | 40.56 | 0.00 |
| final_calculus_rule_cma_s0 | final_eval | val | 55.60 | 55.60 | 0.00 |
| symbolic_bptt_full_counts_s0 | init_eval | test | 33.56 | 33.56 | 0.00 |
| symbolic_bptt_full_counts_s0 | init_eval | val | 33.96 | 33.96 | 0.00 |
| symbolic_bptt_full_counts_s0 | final_eval | test | 43.71 | 43.71 | 0.00 |
| symbolic_bptt_full_counts_s0 | final_eval | val | 44.77 | 44.77 | 0.00 |
| symbolic_bptt_full_counts_s0_resume5 | init_eval | val | 33.96 | 33.96 | 0.00 |
| symbolic_bptt_full_counts_s0_resume5 | final_eval | val | 46.23 | 46.23 | 0.00 |
| final_symbolic_rule_hw_s0 | init_eval | test | 33.56 | 33.56 | 0.00 |
| final_symbolic_rule_hw_s0 | init_eval | val | 33.96 | 33.96 | 0.00 |
| final_symbolic_rule_hw_s0 | final_eval | test | 35.73 | 35.73 | 0.00 |
| final_symbolic_rule_hw_s0 | final_eval | val | 34.75 | 34.75 | 0.00 |
| final_symbolic_rule_hl_s0 | init_eval | test | 33.56 | 33.56 | 0.00 |
| final_symbolic_rule_hl_s0 | init_eval | val | 33.96 | 33.96 | 0.00 |
| final_symbolic_rule_hl_s0 | final_eval | test | 48.44 | 48.44 | 0.00 |
| final_symbolic_rule_hl_s0 | final_eval | val | 48.18 | 48.18 | 0.00 |
| final_symbolic_rule_cma_s0 | init_eval | test | 33.56 | 33.56 | 0.00 |
| final_symbolic_rule_cma_s0 | init_eval | val | 33.96 | 33.96 | 0.00 |
| final_symbolic_rule_cma_s0 | final_eval | test | 35.83 | 35.83 | 0.00 |
| final_symbolic_rule_cma_s0 | final_eval | val | 34.71 | 34.71 | 0.00 |
| sym_rule_hw_eta1000_probe | init_eval | val | 33.96 | 33.96 | 0.00 |
| sym_rule_hw_eta1000_probe | final_eval | val | 34.88 | 34.88 | 0.00 |
| symbolic_bptt_full_randmag_s0 | init_eval | test | 33.48 | 33.48 | 0.00 |
| symbolic_bptt_full_randmag_s0 | init_eval | val | 32.99 | 32.99 | 0.00 |
| symbolic_bptt_full_randmag_s0 | final_eval | test | 46.47 | 46.47 | 0.00 |
| symbolic_bptt_full_randmag_s0 | final_eval | val | 47.46 | 47.46 | 0.00 |
| symbolic_bptt_full_rewire_s0 | init_eval | test | 33.60 | 33.60 | 0.00 |
| symbolic_bptt_full_rewire_s0 | init_eval | val | 34.92 | 34.92 | 0.00 |
| symbolic_bptt_full_rewire_s0 | final_eval | test | 45.49 | 45.49 | 0.00 |
| symbolic_bptt_full_rewire_s0 | final_eval | val | 45.25 | 45.25 | 0.00 |

68 evaluations; largest per-head difference 0.26 pp. The same checkpoint evaluated on the CPU engine
(`cpu_symbolic_bptt_counts.json`) gives identical accuracies and health statistics.
