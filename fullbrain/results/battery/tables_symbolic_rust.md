# Symbolic battery: Rust and reference

Final-epoch validation accuracy (%), mean over completed seeds. Each cell is Rust / reference; — means unavailable. Partial runs are explicitly identified below.

- full: complete, 801.4 s, 25600 train / 10240 validation, 30 epochs; 35840 simulated samples.
- mb_only: complete, 314.1 s, 25600 train / 10240 validation, 30 epochs; 35840 simulated samples.
- shuffle_deg: complete, 972.8 s, 25600 train / 10240 validation, 30 epochs; 35840 simulated samples.
- sign_shuffle: complete, 2430.1 s, 25600 train / 10240 validation, 30 epochs; 35840 simulated samples.

| task | full:KC | full:DN | full:central | full:central_rand5177 | full:all_rand32k | mb_only:KC | shuffle_deg:central | sign_shuffle:central | full:input_ALPN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| xor2 | 100.0 / 100.0 | 81.7 / 81.6 | 99.8 / 99.8 | 99.9 / 100.0 | 99.9 / 99.9 | 100.0 / 100.0 | 99.8 / 99.8 | 99.7 / 99.7 | 50.0 / 50.0 |
| parity4 | 84.7 / 84.7 | 68.2 / 68.2 | 98.2 / 98.1 | 85.3 / 85.2 | 91.1 / 91.1 | 92.7 / 92.7 | 97.0 / 97.0 | 92.9 / 92.8 | 50.8 / 50.8 |
| parity5 | 56.8 / 56.8 | 61.7 / 61.7 | 86.4 / 86.5 | 69.4 / 69.4 | 74.7 / 74.7 | 55.2 / 55.2 | 88.5 / 88.5 | 85.7 / 85.7 | 49.4 / 49.4 |
| parity8 | 49.9 / 49.9 | 53.6 / 53.6 | 66.5 / 66.5 | 57.2 / 57.2 | 60.5 / 60.6 | 50.0 / 50.0 | 73.1 / 73.1 | 59.4 / 60.2 | 49.9 / 49.9 |
| random_table8 | 81.7 / 81.7 | 70.3 / 70.3 | 93.3 / 93.2 | 81.4 / 81.2 | 85.0 / 85.0 | 83.4 / 83.4 | 94.2 / 94.2 | 83.1 / 83.1 | 56.5 / 56.5 |
| add3x3_mod8 | 99.0 / 99.0 | 67.2 / 67.2 | 99.6 / 99.7 | 96.4 / 96.4 | 98.6 / 98.6 | 99.8 / 99.8 | 99.3 / 99.3 | 96.8 / 97.0 | 13.3 / 13.3 |
| listops1 | 94.6 / 94.6 | 62.2 / 62.2 | 99.3 / 99.2 | 94.0 / 93.9 | 96.6 / 96.6 | 96.7 / 96.7 | 98.7 / 98.7 | 93.1 / 93.5 | 41.9 / 41.9 |
| digits_sum_mod10 | 99.1 / 99.1 | 63.9 / 63.9 | 99.7 / 99.7 | 98.2 / 98.3 | 98.9 / 98.9 | 99.9 / 99.9 | 99.6 / 99.6 | 94.1 / 95.0 | 11.1 / 11.1 |

## Held-out relevant combinations

Final-epoch accuracy (%), readout seed 0.

| task | full:KC | full:DN | full:central | full:central_rand5177 | full:all_rand32k | mb_only:KC | shuffle_deg:central | sign_shuffle:central | full:input_ALPN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| xor2 | 0.0 / 0.0 | 0.2 / 0.2 | 1.1 / 1.2 | 2.5 / 2.5 | 0.9 / 0.9 | 0.0 / 0.0 | 3.1 / 3.1 | 0.0 / 0.0 | 0.0 / 0.0 |
| parity3 | 0.2 / 0.2 | 0.5 / 0.5 | 1.7 / 1.6 | 0.0 / 0.0 | 0.7 / 0.7 | 0.1 / 0.1 | 8.9 / 8.9 | 0.0 / 0.0 | 0.0 / 0.0 |
| equal3 | 60.6 / 60.6 | 81.2 / 81.2 | 60.1 / 60.1 | 65.6 / 66.1 | 63.3 / 63.3 | 63.4 / 63.4 | 57.8 / 57.8 | 65.5 / 65.6 | 86.6 / 86.6 |
| add3x3_mod8 | 0.5 / 0.5 | 2.7 / 2.7 | 0.4 / 0.4 | 1.1 / 1.1 | 0.8 / 0.9 | 0.0 / 0.0 | 0.3 / 0.3 | 1.1 / 0.7 | 0.0 / 0.0 |
| listops1 | 40.4 / 40.4 | 28.3 / 28.3 | 42.7 / 42.8 | 39.6 / 39.6 | 41.8 / 41.8 | 42.5 / 42.5 | 39.6 / 39.6 | 34.5 / 33.6 | 29.0 / 29.0 |
| digits_sum_mod10 | 0.5 / 0.5 | 1.1 / 1.1 | 1.3 / 1.4 | 0.6 / 0.6 | 1.5 / 1.5 | 0.2 / 0.2 | 0.1 / 0.1 | 0.6 / 0.5 | 0.0 / 0.0 |
| digits_sum | 0.4 / 0.4 | 0.8 / 0.8 | 0.9 / 0.8 | 0.4 / 0.4 | 0.3 / 0.3 | 0.0 / 0.0 | 0.4 / 0.4 | 0.5 / 0.4 | 1.6 / 1.6 |

## Activity

| variant | edges | inhibitory synapse fraction | active | KC active | DN active | MBON active | settle delta Hz |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 15091983 | 0.403689 | 0.026750 | 0.035209 | 0.082563 | 0.155865 | 0.031050 |
| mb_only | 101926 | 0.039013 | 0.019829 | 0.407477 | 0.000000 | 0.454484 | 0.000006 |
| shuffle_deg | 15091983 | 0.403689 | 0.036999 | 0.021720 | 0.080040 | 0.262639 | 0.068861 |
| sign_shuffle | 15091983 | 0.298827 | 0.626206 | 0.970651 | 0.885296 | 0.989583 | 1.742498 |
