#### symbolic — split `val` (accuracy %, final weights)

| arm | trainable params | xor2 | parity4 | add3x3_mod8 | listops1 | random_table8 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen brain, fixed decoder (floor) | 0 | 49.9 | 48.3 | 13.6 | 9.9 | 48.1 | 34.0 |
| P1 BPTT, counts init | 62261 | 69.7 | 55.4 | 24.5 | 24.3 | 54.2 | 45.6 |
| P1 BPTT, randomised magnitudes | 62261 | 71.4 | 60.3 | 25.6 | 22.1 | 55.1 | 46.9 |
| P1 BPTT, KC→MBON rewired | 56407 | 67.0 | 58.5 | 24.0 | 21.8 | 54.9 | 45.2 |
| P1 local rule: hand-written pre·da | 62261 | 48.5 | 47.1 | 15.1 | 16.8 | 46.0 | 34.7 |
| P1 local rule: HL-selected | 62261 | 86.7 | 52.1 | 16.3 | 24.4 | 57.7 | 47.4 |
| P1 local rule: HL-selected | 62261 | 85.3 | 50.7 | 17.3 | 26.2 | 57.7 | 47.4 |
| P1 local rule: CMA-ES-selected | 62261 | 51.9 | 47.7 | 10.9 | 19.4 | 55.9 | 37.1 |
| P1 local rule: CMA-ES-selected | 62261 | 54.6 | 51.7 | 11.5 | 13.5 | 54.6 | 37.2 |
| frozen brain + TRAINED linear readout: KC | 113916 | 99.2 | 73.0 | 94.9 | 85.1 | 75.6 | 85.6 |
| frozen brain + TRAINED linear readout: MBON | 2134 | 64.6 | 55.4 | 20.3 | 39.0 | 57.7 | 47.4 |
| frozen brain + TRAINED linear readout: param_matched_KC | 62304 | 99.6 | 67.5 | 90.6 | 81.8 | 72.4 | 82.4 |
| frozen brain + TRAINED linear readout: param_matched_active | 62304 | 99.7 | 87.4 | 97.4 | 92.6 | 80.7 | 91.5 |
| frozen brain + TRAINED linear readout: param_matched_rand | 62304 | 90.3 | 60.9 | 58.3 | 63.9 | 66.7 | 68.0 |
| frozen brain + TRAINED linear readout: DN | 28600 | 77.4 | 65.4 | 59.7 | 61.6 | 68.9 | 66.6 |
| frozen brain + TRAINED linear readout: input | 15092 | 49.3 | 48.4 | 13.1 | 37.2 | 55.9 | 40.8 |

#### symbolic — split `test` (accuracy %, final weights)

| arm | trainable params | xor2 | parity4 | add3x3_mod8 | listops1 | random_table8 | mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| frozen brain, fixed decoder (floor) | 0 | 47.8 | 49.9 | 12.1 | 8.9 | 49.1 | 33.6 |
| P1 BPTT, counts init | 62261 | 68.8 | 53.5 | 25.3 | 22.5 | 53.3 | 44.7 |
| P1 BPTT, randomised magnitudes | 62261 | 69.3 | 57.9 | 23.7 | 21.6 | 55.1 | 45.5 |
| P1 BPTT, KC→MBON rewired | 56407 | 66.0 | 55.0 | 24.5 | 22.5 | 56.7 | 44.9 |
| P1 local rule: hand-written pre·da | 62261 | 50.5 | 49.1 | 17.6 | 16.8 | 44.3 | 35.7 |
| P1 local rule: HL-selected | 62261 | 87.3 | 49.9 | 17.5 | 25.3 | 59.1 | 47.8 |
| P1 local rule: HL-selected | 62261 | 84.7 | 50.2 | 16.9 | 25.9 | 59.3 | 47.4 |
| P1 local rule: CMA-ES-selected | 62261 | 54.1 | 50.0 | 13.0 | 20.6 | 57.8 | 39.1 |
| P1 local rule: CMA-ES-selected | 62261 | 53.1 | 51.4 | 14.8 | 13.5 | 54.3 | 37.4 |
| frozen brain + TRAINED linear readout: KC | 113916 | 99.4 | 74.4 | 95.3 | 87.6 | 76.0 | 86.5 |
| frozen brain + TRAINED linear readout: MBON | 2134 | 62.4 | 54.4 | 21.7 | 37.0 | 60.4 | 47.2 |
| frozen brain + TRAINED linear readout: param_matched_KC | 62304 | 99.6 | 70.4 | 91.1 | 82.8 | 74.4 | 83.6 |
| frozen brain + TRAINED linear readout: param_matched_active | 62304 | 99.9 | 86.5 | 96.5 | 92.3 | 82.1 | 91.5 |
| frozen brain + TRAINED linear readout: param_matched_rand | 62304 | 91.1 | 62.9 | 58.2 | 61.8 | 69.1 | 68.6 |
| frozen brain + TRAINED linear readout: DN | 28600 | 78.2 | 66.2 | 60.3 | 58.9 | 69.0 | 66.5 |
| frozen brain + TRAINED linear readout: input | 15092 | 49.3 | 50.3 | 15.9 | 37.9 | 57.2 | 42.1 |

#### calculus — split `val` (accuracy %, final weights)

| arm | trainable params | derivative_sign | monotonicity | extrema_0_1_2plus | concavity_sign | mean |
|---|---:|---:|---:|---:|---:|---:|
| frozen brain, fixed decoder (floor) | 0 | 20.6 | 41.1 | 41.4 | 27.3 | 32.6 |
| P1 BPTT, counts init | 62261 | 34.1 | 51.8 | 52.3 | 41.9 | 45.1 |
| P1 local rule: hand-written pre·da | 62261 | 69.0 | 67.7 | 53.9 | 61.5 | 63.0 |
| P1 local rule: HL-selected | 62261 | 69.5 | 70.6 | 63.3 | 71.6 | 68.8 |
| P1 local rule: HL-selected | 62261 | 70.8 | 74.2 | 65.4 | 74.2 | 71.2 |
| P1 local rule: CMA-ES-selected | 62261 | 48.4 | 49.7 | 58.9 | 45.1 | 50.5 |
| P1 local rule: CMA-ES-selected | 62261 | 58.1 | 54.2 | 56.0 | 59.1 | 56.8 |
| frozen brain + TRAINED linear readout: KC | 62136 | 87.2 | 95.8 | 90.4 | 88.8 | 90.6 |
| frozen brain + TRAINED linear readout: MBON | 1164 | 68.8 | 64.8 | 53.1 | 56.2 | 60.7 |
| frozen brain + TRAINED linear readout: param_matched_KC | 62136 | 87.2 | 95.8 | 90.4 | 88.8 | 90.6 |
| frozen brain + TRAINED linear readout: param_matched_active | 62280 | 89.1 | 96.9 | 93.2 | 93.0 | 93.0 |
| frozen brain + TRAINED linear readout: param_matched_rand | 62280 | 85.7 | 88.0 | 82.0 | 85.7 | 85.4 |
| frozen brain + TRAINED linear readout: DN | 15600 | 78.4 | 84.4 | 78.1 | 80.7 | 80.4 |
| frozen brain + TRAINED linear readout: input | 8232 | 89.1 | 90.4 | 72.4 | 90.6 | 85.6 |

#### calculus — split `composition` (accuracy %, final weights)

| arm | trainable params | derivative_sign | monotonicity | extrema_0_1_2plus | concavity_sign | mean |
|---|---:|---:|---:|---:|---:|---:|
| frozen brain, fixed decoder (floor) | 0 | 24.5 | 38.5 | 35.7 | 37.5 | 34.0 |
| P1 BPTT, counts init | 62261 | 33.9 | 52.9 | 30.2 | 27.3 | 36.1 |
| P1 local rule: hand-written pre·da | 62261 | 51.3 | 59.1 | 25.8 | 43.0 | 44.8 |
| P1 local rule: HL-selected | 62261 | 49.5 | 62.0 | 39.6 | 48.4 | 49.9 |
| P1 local rule: HL-selected | 62261 | 49.7 | 59.1 | 37.2 | 51.3 | 49.3 |
| P1 local rule: CMA-ES-selected | 62261 | 38.3 | 40.6 | 31.0 | 45.1 | 38.7 |
| P1 local rule: CMA-ES-selected | 62261 | 42.2 | 35.9 | 37.0 | 53.1 | 42.1 |
| frozen brain + TRAINED linear readout: KC | 62136 | 53.6 | 60.9 | 57.3 | 44.3 | 54.0 |
| frozen brain + TRAINED linear readout: MBON | 1164 | 49.5 | 58.3 | 38.3 | 42.2 | 47.1 |
| frozen brain + TRAINED linear readout: param_matched_KC | 62136 | 53.6 | 60.9 | 57.3 | 44.3 | 54.0 |
| frozen brain + TRAINED linear readout: param_matched_active | 62280 | 56.5 | 50.0 | 54.9 | 63.0 | 56.1 |
| frozen brain + TRAINED linear readout: param_matched_rand | 62280 | 51.6 | 44.8 | 45.6 | 44.8 | 46.7 |
| frozen brain + TRAINED linear readout: DN | 15600 | 53.1 | 59.4 | 50.3 | 46.1 | 52.2 |
| frozen brain + TRAINED linear readout: input | 8232 | 64.1 | 71.9 | 49.5 | 76.0 | 65.4 |

#### calculus — split `family` (accuracy %, final weights)

| arm | trainable params | derivative_sign | monotonicity | extrema_0_1_2plus | concavity_sign | mean |
|---|---:|---:|---:|---:|---:|---:|
| frozen brain, fixed decoder (floor) | 0 | 15.8 | 26.8 | 31.0 | 20.3 | 23.5 |
| P1 BPTT, counts init | 62261 | 44.6 | 43.8 | 46.6 | 31.4 | 41.6 |
| P1 local rule: hand-written pre·da | 62261 | 70.1 | 45.3 | 31.2 | 33.6 | 45.1 |
| P1 local rule: HL-selected | 62261 | 76.0 | 59.6 | 44.8 | 33.1 | 53.4 |
| P1 local rule: HL-selected | 62261 | 78.5 | 60.7 | 44.5 | 41.2 | 56.2 |
| P1 local rule: CMA-ES-selected | 62261 | 45.2 | 52.1 | 65.6 | 35.6 | 49.6 |
| P1 local rule: CMA-ES-selected | 62261 | 70.9 | 51.0 | 53.6 | 38.1 | 53.4 |
| frozen brain + TRAINED linear readout: KC | 62136 | 96.6 | 77.1 | 78.1 | 44.6 | 74.1 |
| frozen brain + TRAINED linear readout: MBON | 1164 | 85.6 | 51.8 | 54.2 | 25.7 | 54.3 |
| frozen brain + TRAINED linear readout: param_matched_KC | 62136 | 96.6 | 77.1 | 78.1 | 44.6 | 74.1 |
| frozen brain + TRAINED linear readout: param_matched_active | 62280 | 97.5 | 76.3 | 77.1 | 50.6 | 75.4 |
| frozen brain + TRAINED linear readout: param_matched_rand | 62280 | 94.9 | 70.6 | 67.4 | 42.1 | 68.8 |
| frozen brain + TRAINED linear readout: DN | 15600 | 91.8 | 63.3 | 56.2 | 30.2 | 60.4 |
| frozen brain + TRAINED linear readout: input | 8232 | 98.6 | 72.7 | 61.5 | 48.6 | 70.3 |

#### calculus — split `iid` (accuracy %, final weights)

| arm | trainable params | derivative_sign | monotonicity | extrema_0_1_2plus | concavity_sign | mean |
|---|---:|---:|---:|---:|---:|---:|
| frozen brain, fixed decoder (floor) | 0 | 24.0 | 47.1 | 43.8 | 28.9 | 35.9 |
| P1 BPTT, counts init | 62261 | 40.1 | 56.0 | 53.1 | 37.8 | 46.7 |
| P1 local rule: hand-written pre·da | 62261 | 70.1 | 68.0 | 51.3 | 62.2 | 62.9 |
| P1 local rule: HL-selected | 62261 | 72.1 | 66.7 | 60.7 | 68.5 | 67.0 |
| P1 local rule: HL-selected | 62261 | 71.9 | 72.9 | 61.7 | 72.1 | 69.7 |
| P1 local rule: CMA-ES-selected | 62261 | 41.9 | 57.3 | 54.2 | 45.1 | 49.6 |
| P1 local rule: CMA-ES-selected | 62261 | 55.2 | 54.2 | 50.8 | 58.9 | 54.8 |
| frozen brain + TRAINED linear readout: KC | 62136 | 88.3 | 94.5 | 91.4 | 89.1 | 90.8 |
| frozen brain + TRAINED linear readout: MBON | 1164 | 62.5 | 66.9 | 55.5 | 60.2 | 61.3 |
| frozen brain + TRAINED linear readout: param_matched_KC | 62136 | 88.3 | 94.5 | 91.4 | 89.1 | 90.8 |
| frozen brain + TRAINED linear readout: param_matched_active | 62280 | 90.4 | 95.3 | 94.3 | 91.1 | 92.8 |
| frozen brain + TRAINED linear readout: param_matched_rand | 62280 | 83.1 | 88.3 | 77.9 | 87.0 | 84.0 |
| frozen brain + TRAINED linear readout: DN | 15600 | 76.8 | 82.0 | 79.9 | 82.3 | 80.3 |
| frozen brain + TRAINED linear readout: input | 8232 | 89.8 | 90.9 | 74.0 | 91.9 | 86.7 |

#### calculus — split `parameter` (accuracy %, final weights)

| arm | trainable params | derivative_sign | monotonicity | extrema_0_1_2plus | concavity_sign | mean |
|---|---:|---:|---:|---:|---:|---:|
| frozen brain, fixed decoder (floor) | 0 | 17.2 | 29.7 | 34.1 | 31.0 | 28.0 |
| P1 BPTT, counts init | 62261 | 24.7 | 47.7 | 33.1 | 39.3 | 36.2 |
| P1 local rule: hand-written pre·da | 62261 | 42.4 | 48.7 | 28.1 | 40.4 | 39.9 |
| P1 local rule: HL-selected | 62261 | 44.3 | 47.7 | 33.6 | 39.3 | 41.2 |
| P1 local rule: HL-selected | 62261 | 44.3 | 52.9 | 34.9 | 41.7 | 43.4 |
| P1 local rule: CMA-ES-selected | 62261 | 34.6 | 41.7 | 47.7 | 40.4 | 41.1 |
| P1 local rule: CMA-ES-selected | 62261 | 36.2 | 43.0 | 39.3 | 39.8 | 39.6 |
| frozen brain + TRAINED linear readout: KC | 62136 | 52.3 | 44.8 | 65.9 | 40.6 | 50.9 |
| frozen brain + TRAINED linear readout: MBON | 1164 | 67.4 | 60.7 | 41.9 | 31.5 | 50.4 |
| frozen brain + TRAINED linear readout: param_matched_KC | 62136 | 52.3 | 44.8 | 65.9 | 40.6 | 50.9 |
| frozen brain + TRAINED linear readout: param_matched_active | 62280 | 71.9 | 40.6 | 71.4 | 62.8 | 61.7 |
| frozen brain + TRAINED linear readout: param_matched_rand | 62280 | 63.5 | 46.4 | 59.9 | 42.4 | 53.1 |
| frozen brain + TRAINED linear readout: DN | 15600 | 60.2 | 54.9 | 58.6 | 50.3 | 56.0 |
| frozen brain + TRAINED linear readout: input | 8232 | 83.1 | 41.1 | 61.5 | 80.7 | 66.6 |

#### Weight / health statistics of trained arms

| run | drift ‖w−w0‖/‖w0‖ | Spearman(w,w0) | min w | max w | frac w≈0 | sign violations | NaN | frac_active (val) | active_KC | active_MBON | wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| calculus_bptt_full_counts_s0 | 0.779 | 0.689 | 0.00 | 96.0 | 0.001 | 0 | false | 0.0185 | 0.020 | 0.174 | 2110.1 |
| final_calculus_rule_cma_s0 | 2.240 | 0.654 | 0.00 | 200.0 | 0.061 | 0 | false | 0.0178 | 0.017 | 0.265 | 153.0 |
| final_calculus_rule_cmarust_s0 | 1.848 | 0.685 | 0.00 | 200.0 | 0.039 | 0 | false | 0.0185 | 0.018 | 0.315 | 135.1 |
| final_calculus_rule_hl_s0 | 1.332 | 0.863 | 0.00 | 161.5 | 0.000 | 0 | false | 0.0182 | 0.018 | 0.274 | 89.1 |
| final_calculus_rule_hlrust_s0 | 1.484 | 0.832 | 0.00 | 183.1 | 0.000 | 0 | false | 0.0180 | 0.016 | 0.266 | 137.4 |
| final_calculus_rule_hw_s0 | 0.983 | 0.858 | 0.00 | 200.0 | 0.024 | 0 | false | 0.0187 | 0.021 | 0.259 | 108.8 |
| final_symbolic_rule_cma_s0 | 2.946 | 0.586 | 0.00 | 200.0 | 0.081 | 0 | false | 0.0263 | 0.036 | 0.239 | 155.5 |
| final_symbolic_rule_cmarust_s0 | 2.778 | 0.602 | 0.00 | 200.0 | 0.098 | 0 | false | 0.0264 | 0.036 | 0.309 | 184.6 |
| final_symbolic_rule_hl_s0 | 3.520 | 0.468 | 0.00 | 167.0 | 0.001 | 0 | false | 0.0281 | 0.037 | 0.384 | 142.4 |
| final_symbolic_rule_hlrust_s0 | 3.901 | 0.432 | 0.00 | 179.0 | 0.001 | 0 | false | 0.0278 | 0.036 | 0.386 | 206.4 |
| final_symbolic_rule_hw_s0 | 1.871 | 0.707 | 0.00 | 200.0 | 0.034 | 0 | false | 0.0275 | 0.037 | 0.259 | 130.3 |
| symbolic_bptt_full_counts_s0 | 1.581 | 0.466 | 0.00 | 96.0 | 0.000 | 0 | false | 0.0270 | 0.036 | 0.171 | 2355.0 |
| symbolic_bptt_full_randmag_s0 | 1.398 | 0.522 | 0.00 | 108.0 | 0.000 | 0 | false | 0.0266 | 0.036 | 0.167 | 2348.3 |
| symbolic_bptt_full_rewire_s0 | 1.367 | 0.514 | 0.00 | 109.1 | 0.000 | 0 | false | 0.0267 | 0.036 | 0.158 | 2935.3 |

#### Learning curves (val mean over heads, %)

- calculus_bptt_full_counts_s0: 34.1, 35.5, 37.9, 40.3, 43.6, 44.1, 45.2, 45.1
- final_calculus_rule_cma_s0: 48.2, 50.5
- final_calculus_rule_cmarust_s0: 48.0, 56.8
- final_calculus_rule_hl_s0: 59.4, 68.8
- final_calculus_rule_hlrust_s0: 62.2, 71.2
- final_calculus_rule_hw_s0: 54.2, 63.0
- final_symbolic_rule_cma_s0: 34.5, 37.1
- final_symbolic_rule_cmarust_s0: 38.4, 37.2
- final_symbolic_rule_hl_s0: 42.2, 47.4
- final_symbolic_rule_hlrust_s0: 38.8, 47.4
- final_symbolic_rule_hw_s0: 34.6, 34.7
- symbolic_bptt_full_counts_s0: 40.3, 41.1, 42.9, 43.8, 44.5, 45.2, 45.4, 45.6
- symbolic_bptt_full_randmag_s0: 39.0, 41.4, 43.7, 44.5, 45.7, 46.3, 46.9, 46.9
- symbolic_bptt_full_rewire_s0: 38.4, 40.3, 41.8, 43.0, 44.4, 44.9, 45.2, 45.2
