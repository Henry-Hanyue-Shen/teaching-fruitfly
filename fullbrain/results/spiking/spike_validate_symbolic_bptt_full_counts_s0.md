# Rate-trained, spiking-evaluated checkpoint

Checkpoint: `results/reference/ckpt/symbolic_bptt_full_counts_s0.npz`.

512 test samples (IDs 5120–5631), 512 separate training calibration samples.

| Head | Rate w0 | Rate trained | Spikes w0, fixed z | Spikes trained, fixed z | Spikes w0, recalibrated z | Spikes trained, recalibrated z |
|---|---:|---:|---:|---:|---:|---:|
| xor2 | 46.88% | 66.41% | 47.66% | 47.66% | 47.85% | 47.66% |
| parity4 | 52.34% | 54.30% | 47.46% | 47.46% | 50.20% | 47.46% |
| add3x3_mod8 | 10.74% | 23.63% | 9.96% | 9.96% | 12.70% | 13.87% |
| listops1 | 7.81% | 21.09% | 11.13% | 15.62% | 9.77% | 15.62% |
| random_table8 | 48.83% | 52.34% | 45.70% | 45.70% | 54.88% | 54.30% |

| Weights | Mean rate MBON Hz | Mean spiking MBON Hz | Valid Pearson features | Mean Pearson | ALPN requested Hz | ALPN observed Hz |
|---|---:|---:|---:|---:|---:|---:|
| w0 | 10.326 | 121.251 | 70 | 0.2275 | 74.991 | 185.636 |
| trained | 11.261 | 154.670 | 78 | 0.1562 | 74.991 | 185.633 |

| Trained spiking head | Fixed z classes | Fixed z dominant fraction | Recalibrated z classes | Recalibrated z dominant fraction |
|---|---:|---:|---:|---:|
| xor2 | 1 | 100.00% | 1 | 100.00% |
| parity4 | 1 | 100.00% | 1 | 100.00% |
| add3x3_mod8 | 1 | 100.00% | 1 | 100.00% |
| listops1 | 1 | 100.00% | 1 | 100.00% |
| random_table8 | 1 | 100.00% | 1 | 100.00% |

A single predicted class reflects label frequencies rather than stimulus-dependent classification. Per-head histograms, Wilson intervals and per-MBON correlations are in the JSON; constant-feature correlations are null.

Calibration uses only w0 training-input spike features, sample SD (ddof=1) floored at 1 Hz, and unchanged checkpoint decoder matrices.

Wall time: 475.2 s; spiking throughput: 4.857 samples/s; 12 sample threads. Test seed 710000; calibration seed 810000. Global sample IDs domain-separate trials; global neuron indices select ChaCha8 streams.

- Poisson streams differ from torch; comparisons with the reference are statistical, not bitwise.
- CPU LIF uses f64 states and weights, while the GPU reference uses f32 and different sparse reductions.
- Spikes count the full 300 ms from rest; rate features average the second half of 100 steps at 4 ms.
- External ALPN event rates are not clamped ALPN output rates.
- One Poisson realization per stimulus; Wilson intervals cover finite-sample uncertainty only.
- Training-input rate features and trained-weight calibration trials are omitted because neither enters calibration or test scoring.
