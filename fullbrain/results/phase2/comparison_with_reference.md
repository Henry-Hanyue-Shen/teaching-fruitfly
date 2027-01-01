# Rust rerun vs reference implementation (same stimuli, labels, seeds)

Accuracy %, final weights. "Δ" = Rust − reference. Both runs start from identical inputs; the Rust engine
is bitwise deterministic, the reference used non-deterministic GPU sparse reductions, so online-learning
trajectories can drift apart (largest for high-gain rules).

| run | split | Rust per head | reference per head | Rust mean | ref mean | Δ mean | max abs Δ head |
|---|---|---|---|---:|---:|---:|---:|
| calculus_bptt_full_counts_s0 | composition | 33.9, 52.9, 30.2, 27.3 | 35.4, 60.9, 37.5, 32.6 | 36.1 | 41.6 | -5.5 | 8.1 |
| calculus_bptt_full_counts_s0 | family | 44.6, 43.8, 46.6, 31.4 | 45.5, 40.9, 47.4, 30.8 | 41.6 | 41.1 | +0.5 | 2.9 |
| calculus_bptt_full_counts_s0 | iid | 40.1, 56.0, 53.1, 37.8 | 38.5, 56.8, 45.3, 36.2 | 46.7 | 44.2 | +2.5 | 7.8 |
| calculus_bptt_full_counts_s0 | parameter | 24.7, 47.7, 33.1, 39.3 | 34.9, 42.2, 30.2, 33.6 | 36.2 | 35.2 | +1.0 | 10.2 |
| calculus_bptt_full_counts_s0 | val | 34.1, 51.8, 52.3, 41.9 | 38.5, 50.0, 43.0, 45.1 | 45.1 | 44.1 | +0.9 | 9.4 |
| calculus_frozen_v2 | composition | 24.5, 38.5, 35.7, 37.5 | 24.5, 38.5, 35.7, 37.5 | 34.0 | 34.0 | -0.0 | 0.0 |
| calculus_frozen_v2 | family | 15.8, 26.8, 31.0, 20.3 | 15.8, 26.8, 31.0, 20.3 | 23.5 | 23.5 | -0.0 | 0.0 |
| calculus_frozen_v2 | iid | 24.0, 47.1, 43.8, 28.9 | 24.0, 47.1, 43.8, 28.9 | 35.9 | 35.9 | -0.0 | 0.0 |
| calculus_frozen_v2 | parameter | 17.2, 29.7, 34.1, 31.0 | 17.2, 29.9, 34.1, 31.0 | 28.0 | 28.1 | -0.1 | 0.3 |
| calculus_frozen_v2 | val | 20.6, 41.1, 41.4, 27.3 | 20.6, 41.1, 41.4, 27.3 | 32.6 | 32.6 | -0.0 | 0.0 |
| final_calculus_rule_cma_s0 | composition | 38.3, 40.6, 31.0, 45.1 | 39.1, 70.8, 40.1, 18.0 | 38.7 | 42.0 | -3.3 | 30.2 |
| final_calculus_rule_cma_s0 | family | 45.2, 52.1, 65.6, 35.6 | 54.0, 53.1, 40.9, 27.4 | 49.6 | 43.8 | +5.8 | 24.7 |
| final_calculus_rule_cma_s0 | iid | 41.9, 57.3, 54.2, 45.1 | 58.6, 65.4, 56.2, 49.2 | 49.6 | 57.4 | -7.7 | 16.7 |
| final_calculus_rule_cma_s0 | parameter | 34.6, 41.7, 47.7, 40.4 | 42.2, 52.9, 28.6, 38.5 | 41.1 | 40.6 | +0.5 | 19.0 |
| final_calculus_rule_cma_s0 | val | 48.4, 49.7, 58.9, 45.1 | 59.1, 65.1, 53.1, 45.1 | 50.5 | 55.6 | -5.1 | 15.4 |
| final_calculus_rule_hl_s0 | composition | 49.5, 62.0, 39.6, 48.4 | 50.8, 64.3, 41.9, 47.7 | 49.9 | 51.2 | -1.3 | 2.3 |
| final_calculus_rule_hl_s0 | family | 76.0, 59.6, 44.8, 33.1 | 75.4, 57.6, 44.3, 32.2 | 53.4 | 52.4 | +1.0 | 2.1 |
| final_calculus_rule_hl_s0 | iid | 72.1, 66.7, 60.7, 68.5 | 73.2, 69.8, 58.3, 70.1 | 67.0 | 67.8 | -0.8 | 3.1 |
| final_calculus_rule_hl_s0 | parameter | 44.3, 47.7, 33.6, 39.3 | 44.3, 49.5, 36.2, 41.4 | 41.2 | 42.8 | -1.6 | 2.6 |
| final_calculus_rule_hl_s0 | val | 69.5, 70.6, 63.3, 71.6 | 68.8, 74.0, 63.5, 72.9 | 68.8 | 69.8 | -1.0 | 3.4 |
| final_calculus_rule_hw_s0 | composition | 51.3, 59.1, 25.8, 43.0 | 50.5, 58.1, 27.9, 41.4 | 44.8 | 44.5 | +0.3 | 2.1 |
| final_calculus_rule_hw_s0 | family | 70.1, 45.3, 31.2, 33.6 | 67.5, 45.1, 30.7, 33.6 | 45.1 | 44.2 | +0.8 | 2.5 |
| final_calculus_rule_hw_s0 | iid | 70.1, 68.0, 51.3, 62.2 | 68.8, 63.5, 50.3, 65.9 | 62.9 | 62.1 | +0.8 | 4.4 |
| final_calculus_rule_hw_s0 | parameter | 42.4, 48.7, 28.1, 40.4 | 44.0, 47.9, 29.2, 43.0 | 39.9 | 41.0 | -1.1 | 2.6 |
| final_calculus_rule_hw_s0 | val | 69.0, 67.7, 53.9, 61.5 | 68.8, 63.0, 55.7, 65.6 | 63.0 | 63.3 | -0.3 | 4.7 |
| final_symbolic_rule_cma_s0 | test | 54.1, 50.0, 13.0, 20.6, 57.8 | 53.8, 49.0, 16.8, 15.3, 44.3 | 39.1 | 35.8 | +3.3 | 13.5 |
| final_symbolic_rule_cma_s0 | val | 51.9, 47.7, 10.9, 19.4, 55.9 | 51.1, 47.0, 15.1, 14.3, 46.1 | 37.1 | 34.7 | +2.4 | 9.8 |
| final_symbolic_rule_hl_s0 | test | 87.3, 49.9, 17.5, 25.3, 59.1 | 85.6, 51.1, 19.3, 26.6, 59.6 | 47.8 | 48.4 | -0.6 | 1.8 |
| final_symbolic_rule_hl_s0 | val | 86.7, 52.1, 16.3, 24.4, 57.7 | 85.5, 51.3, 18.8, 27.1, 58.2 | 47.4 | 48.2 | -0.7 | 2.7 |
| final_symbolic_rule_hw_s0 | test | 50.5, 49.1, 17.6, 16.8, 44.3 | 50.5, 49.1, 17.6, 17.2, 44.3 | 35.7 | 35.7 | -0.1 | 0.3 |
| final_symbolic_rule_hw_s0 | val | 48.5, 47.1, 15.1, 16.8, 46.0 | 48.6, 47.1, 15.2, 16.8, 46.0 | 34.7 | 34.7 | -0.0 | 0.1 |
| symbolic_bptt_full_counts_s0 | test | 68.8, 53.5, 25.3, 22.5, 53.3 | 68.6, 52.1, 24.3, 21.6, 52.0 | 44.7 | 43.7 | +1.0 | 1.5 |
| symbolic_bptt_full_counts_s0 | val | 69.7, 55.4, 24.5, 24.3, 54.2 | 70.0, 54.8, 23.4, 22.8, 52.8 | 45.6 | 44.8 | +0.9 | 1.6 |
| symbolic_bptt_full_randmag_s0 | test | 69.3, 57.9, 23.7, 21.6, 55.1 | 71.1, 57.0, 25.6, 23.0, 55.5 | 45.5 | 46.5 | -0.9 | 1.9 |
| symbolic_bptt_full_randmag_s0 | val | 71.4, 60.3, 25.6, 22.1, 55.1 | 72.9, 59.2, 25.9, 23.9, 55.4 | 46.9 | 47.5 | -0.6 | 1.9 |
| symbolic_bptt_full_rewire_s0 | test | 66.0, 55.0, 24.5, 22.5, 56.7 | 67.2, 55.1, 25.4, 23.0, 56.6 | 44.9 | 45.5 | -0.6 | 1.2 |
| symbolic_bptt_full_rewire_s0 | val | 67.0, 58.5, 24.0, 21.8, 54.9 | 67.2, 58.1, 23.3, 22.3, 55.4 | 45.2 | 45.3 | -0.0 | 0.7 |
| symbolic_frozen_v2 | test | 47.8, 49.9, 12.1, 8.9, 49.1 | 47.8, 49.9, 12.1, 8.9, 49.1 | 33.6 | 33.6 | +0.0 | 0.0 |
| symbolic_frozen_v2 | val | 49.9, 48.3, 13.6, 9.9, 48.1 | 49.9, 48.3, 13.6, 9.9, 48.1 | 34.0 | 34.0 | +0.0 | 0.0 |

## Frozen brain + trained linear readouts (reservoir controls)

Same features (identical forward pass); readout training uses the same recipe but its own shuffling stream.

| run | readout | split | Rust mean | ref mean | Δ |
|---|---|---|---:|---:|---:|
| calculus_frozen_v2 | DN | composition | 52.2 | 52.2 | -0.0 |
| calculus_frozen_v2 | DN | family | 60.4 | 60.4 | +0.0 |
| calculus_frozen_v2 | DN | iid | 80.3 | 80.3 | -0.0 |
| calculus_frozen_v2 | DN | parameter | 56.0 | 56.0 | -0.0 |
| calculus_frozen_v2 | DN | val | 80.4 | 80.4 | -0.0 |
| calculus_frozen_v2 | KC | composition | 54.0 | 54.0 | -0.0 |
| calculus_frozen_v2 | KC | family | 74.1 | 74.1 | -0.0 |
| calculus_frozen_v2 | KC | iid | 90.8 | 90.8 | +0.0 |
| calculus_frozen_v2 | KC | parameter | 50.9 | 50.9 | -0.0 |
| calculus_frozen_v2 | KC | val | 90.6 | 90.6 | -0.0 |
| calculus_frozen_v2 | MBON | composition | 47.1 | 47.1 | -0.0 |
| calculus_frozen_v2 | MBON | family | 54.3 | 54.3 | -0.0 |
| calculus_frozen_v2 | MBON | iid | 61.3 | 61.3 | -0.0 |
| calculus_frozen_v2 | MBON | parameter | 50.4 | 50.3 | +0.1 |
| calculus_frozen_v2 | MBON | val | 60.7 | 60.7 | +0.0 |
| calculus_frozen_v2 | input | composition | 65.4 | 65.4 | -0.0 |
| calculus_frozen_v2 | input | family | 70.3 | 70.3 | -0.0 |
| calculus_frozen_v2 | input | iid | 86.7 | 86.7 | -0.0 |
| calculus_frozen_v2 | input | parameter | 66.6 | 66.6 | -0.0 |
| calculus_frozen_v2 | input | val | 85.6 | 85.6 | -0.0 |
| calculus_frozen_v2 | param_matched_KC | composition | 54.0 | 54.0 | -0.0 |
| calculus_frozen_v2 | param_matched_KC | family | 74.1 | 74.1 | -0.0 |
| calculus_frozen_v2 | param_matched_KC | iid | 90.8 | 90.8 | +0.0 |
| calculus_frozen_v2 | param_matched_KC | parameter | 50.9 | 50.9 | -0.0 |
| calculus_frozen_v2 | param_matched_KC | val | 90.6 | 90.6 | -0.0 |
| calculus_frozen_v2 | param_matched_active | composition | 56.1 | 56.3 | -0.1 |
| calculus_frozen_v2 | param_matched_active | family | 75.4 | 73.1 | +2.2 |
| calculus_frozen_v2 | param_matched_active | iid | 92.8 | 92.7 | +0.1 |
| calculus_frozen_v2 | param_matched_active | parameter | 61.7 | 58.1 | +3.6 |
| calculus_frozen_v2 | param_matched_active | val | 93.0 | 92.0 | +1.0 |
| calculus_frozen_v2 | param_matched_rand | composition | 46.7 | 47.1 | -0.4 |
| calculus_frozen_v2 | param_matched_rand | family | 68.8 | 67.8 | +1.0 |
| calculus_frozen_v2 | param_matched_rand | iid | 84.0 | 83.6 | +0.5 |
| calculus_frozen_v2 | param_matched_rand | parameter | 53.1 | 53.5 | -0.4 |
| calculus_frozen_v2 | param_matched_rand | val | 85.4 | 85.1 | +0.3 |
| symbolic_frozen_v2 | DN | test | 66.5 | 66.5 | +0.0 |
| symbolic_frozen_v2 | DN | val | 66.6 | 66.6 | +0.0 |
| symbolic_frozen_v2 | KC | test | 86.5 | 86.5 | +0.0 |
| symbolic_frozen_v2 | KC | val | 85.6 | 85.6 | -0.0 |
| symbolic_frozen_v2 | MBON | test | 47.2 | 47.2 | -0.0 |
| symbolic_frozen_v2 | MBON | val | 47.4 | 47.4 | +0.0 |
| symbolic_frozen_v2 | input | test | 42.1 | 42.1 | +0.0 |
| symbolic_frozen_v2 | input | val | 40.8 | 40.8 | +0.0 |
| symbolic_frozen_v2 | param_matched_KC | test | 83.6 | 83.6 | +0.0 |
| symbolic_frozen_v2 | param_matched_KC | val | 82.4 | 82.4 | +0.0 |
| symbolic_frozen_v2 | param_matched_active | test | 91.5 | 91.4 | +0.1 |
| symbolic_frozen_v2 | param_matched_active | val | 91.5 | 91.6 | -0.0 |
| symbolic_frozen_v2 | param_matched_rand | test | 68.6 | 68.6 | +0.0 |
| symbolic_frozen_v2 | param_matched_rand | val | 68.0 | 68.1 | -0.0 |

## Learning curves (val mean %, per epoch)

| run | Rust | reference |
|---|---|---|
| calculus_bptt_full_counts_s0 | 34.1, 35.5, 37.9, 40.3, 43.6, 44.1, 45.2, 45.1 | 33.3, 34.3, 37.2, 41.0, 42.6, 43.2, 43.8, 44.1 |
| final_calculus_rule_cma_s0 | 48.2, 50.5 | 49.9, 55.6 |
| final_calculus_rule_hl_s0 | 59.4, 68.8 | 59.3, 69.8 |
| final_calculus_rule_hw_s0 | 54.2, 63.0 | 53.9, 63.3 |
| final_symbolic_rule_cma_s0 | 34.5, 37.1 | 37.1, 34.7 |
| final_symbolic_rule_hl_s0 | 42.2, 47.4 | 35.9, 48.2 |
| final_symbolic_rule_hw_s0 | 34.6, 34.7 | 34.7, 34.7 |
| symbolic_bptt_full_counts_s0 | 40.3, 41.1, 42.9, 43.8, 44.5, 45.2, 45.4, 45.6 | 40.2, 41.1, 43.2, 42.9, 43.9, 44.6, 44.8, 44.8 |
| symbolic_bptt_full_randmag_s0 | 39.0, 41.4, 43.7, 44.5, 45.7, 46.3, 46.9, 46.9 | 39.2, 42.4, 44.4, 45.9, 46.7, 47.1, 47.4, 47.5 |
| symbolic_bptt_full_rewire_s0 | 38.4, 40.3, 41.8, 43.0, 44.4, 44.9, 45.2, 45.2 | 38.1, 40.5, 42.0, 42.8, 43.9, 44.8, 45.2, 45.3 |

Largest per-head difference over all final evaluations: 30.2 pp.
