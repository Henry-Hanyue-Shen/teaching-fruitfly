# Teaching-trace schema (v1)

Produced by `code/run_t.py --trace [--probe_sets val,valood|all]` through `code/teachtrace.py`.
- One directory per run: `trace/<name>/`.
- All arrays are NumPy `.npz` files (compressed, columnar).
- Load with `np.load(path)`. Join tables on `id`, the global row index into the run's dataset after the diet is applied.
- Example reader: `code/trace_analysis.py trace/<name>`.

**The tracer only observes.** It never writes to `w`, the MBON bias, the decoders, the dataset, or any RNG that training uses.
- Per-exposure rows come from the forward pass the training step already makes. That pass uses the weights from before the batch's update.
- Probes are extra forward passes that make no update, run at epoch boundaries. Nothing reads them back, and the code has no early stopping.

## Files

| file | rows | content |
|---|---|---|
| `meta.json` | 1 | run metadata and fingerprints (below) |
| `manifest.json` | 1 | curriculum/teaching manifest: diet, counts, generator seed, schedule |
| `manifest_perm.npz` | `perm[E, n_train]` int32 | the exact presentation order: global ids, epoch by epoch |
| `examples.npz` | one per dataset example (7,680) | static example table |
| `train_trace.npz` | one per training exposure (E × 3,072 = 24,576 for 8 epochs) | what the model did when it was taught each example |
| `step_trace.npz` | one per plastic update (E × 24 = 192) | update and drift scalars |
| `probe_trace.npz` | (E+1) × \|probe sets\| examples | per-example probe logits and loss |
| `probe_summary.json` | E+1 | per-split, per-head probe accuracy, loss and health |
| `weights.npz` | E+1 snapshots | full plastic weights and bias after every epoch |
| `events.jsonl` | ~40 | chronological event log |

### `examples.npz`

| key | dtype/shape | meaning |
|---|---|---|
| `id` | int32 [N] | global row index (0..7679) |
| `split` | U12 [N] | train / val / iid / family / parameter / composition / valood |
| `family` | U24 [N] | generator family. Base rows use `dataset.json` metadata[0], e.g. affine, exp, sin_cubic. valood rows use quartic/gauss/tanh3/sinplus. Rows replaced by the diet use `dlo_fourier`, `dlo_cubic` or `dlo_monotone` |
| `source` | U16 [N] | `base`, or `dlo_<kind>` / `moreid` for rows the diet replaced |
| `dlo_parity` | U5 [N] | for dlo rows: `even` (d′(0)=0 by construction), `odd` (f″(0)=0 by construction) or `none` |
| `jump` | int8 [N] | base jump intervention flag. Jump rows are unlabelled on all 4 heads |
| `replaced_by_diet` | bool [N] | the row differs from the base dataset |
| `Y` | int8 [N, 4] | labels for derivative_sign, monotonicity, extrema_0_1_2plus, concavity_sign; −1 = unlabelled |
| `curve` | float32 [N, 33] | the sampled curve the encoder sees |

How dlo provenance is recovered:
- `teachtrace.dlo_kinds` replays `diet.rnd`'s RNG stream draw for draw.
- It asserts that the replayed curves equal the rows `diet.apply` inserted, so the kind labels are exact, not inferred.

### `train_trace.npz`: one row per exposure, i.e. one per (epoch, example), in presentation order

| key | dtype/shape | meaning |
|---|---|---|
| `epoch` | int16 | 0..E−1 |
| `step` | int32 | global plastic-update index k (0..E·24−1). The row belongs to the batch that produced update k |
| `pos` | int32 | position inside the epoch's permutation (0..3071) |
| `id` | int32 | example id (join with `examples.npz`) |
| `logits` | float16 [4, 3] | fixed-decoder logits per head, from the pre-update forward. NaN-padded if a head has fewer than 3 classes |
| `loss` | float32 [4] | per-example cross-entropy per head; NaN if unlabelled |
| `da_norm` | float32 [G] | L2 norm over the 96 MBONs of the per-example DAN teaching signal (error-coded, averaged over labelled heads), per trial group. This is the "how hard was this example taught" signal |
| `mbon_mean` | float32 [G] | mean pooled MBON rate (Hz) |
| `mbon_active` | float16 [G] | fraction of MBONs > 0.5 Hz (pooled) |
| `kc_active` | float16 [G] | fraction of KCs > 0.5 Hz (pooled); the brain has 5,177 KCs |
| `kc_mean` | float32 [G] | mean pooled KC rate |
| `heads` | U17 [4] | head names |

Derived quantities:
- `pred = argmax(logits)` and `correct = pred == Y` (only where `Y ≥ 0`).
- `margin = logit[y] − max_{c≠y} logit[c]`.
- These are not stored; they are computed from `logits`.
- G = 1 for all dcode/d1code arms, which have a single trial group.

### `step_trace.npz`: one row per plastic update

| key | meaning |
|---|---|
| `epoch`, `step` | as above |
| `sched` | cosine factor 0.5(1+cos(πk/K)) |
| `lr_eff` | η·sched / n_groups |
| `dw_l2` | ‖w_k − w_{k−1}‖₂ after clamping |
| `drift_l2` | ‖w_k − w0‖₂ |
| `n_at0`, `n_atmax` | plastic synapses at the clamp bounds 0 / 200 |
| `bias_absmax` | max \|MBON bias\| (0 unless `--p2`) |
| `batch_n_labelled`, `batch_loss`, `batch_acc` | [4] per-head labelled count, mean CE and accuracy in the batch (pre-update) |

### `probe_trace.npz` and `probe_summary.json`

- `epoch` is −1 for init, then 0..E−1 after each epoch's last update.
- Each probe row has `id`, `logits` [4,3] and `loss` [4].
- `probe_summary.json` holds, per epoch and split: `acc` [4], `mean_acc`, `loss` [4], and `health`, the simulator's `stats` (active_KC, active_MBON_t, frac_active_MBON_any, max_rate, nan).
- Default probe sets are `val,valood`.
- With `--probe_sets all`, the sealed test splits (iid/family/parameter/composition) are also probed every epoch. This is **analysis only**: nothing selects on it. The pre-registered number is still the final `--final` eval in `out/<name>.json`.

### `weights.npz`

| key | meaning |
|---|---|
| `epoch` | int16 [E+1]: −1 (init), 0..E−1 |
| `w` | float32 [E+1, 62,261]: exact KC→MBON magnitudes after each epoch. `w[-1]` is bit-equal to `ckpt/<name>.npz:w` |
| `bias` | float32 [E+1, 96] |
| `w0`, `ek`, `em` | initial weights and the synapse → (KC index, MBON index) map |

### `events.jsonl`: chronological records `{"t": sec_since_trace_start, "event": kind, ...}`

| event | fields |
|---|---|
| `run_start` | topology hash, code sha, data sha |
| `schedule` | epochs, batch size, steps, order rule, lr rule, rule expr, diet, `adaptive: false` |
| `probe` | epoch, seconds, per-split summary |
| `snapshot` | epoch, ‖w‖, drift, relative drift, clamp counts, frac changed, top-5 drifting MBONs, #MBONs with drift > 1 |
| `epoch_start` | epoch, first 8 ids of the permutation |
| `epoch_end` | epoch, train seconds (excluding probes), mean train loss |
| `run_end` | wall time, topology_unchanged, timing |

### `meta.json`

| field | content |
|---|---|
| `args`, `argv`, `seed` | the run's arguments |
| `topology_before`, `topology_after` | sha256 over every (post, pre, sign) edge the simulator uses. The run asserts they are equal |
| `code` | sha256 of every `code/*.py` / `*.json`, sha256 of every read-only imported module (p1core, fb_core, rules, data_encoders, …), the aggregate hash, and the git HEAD plus dirty files of the workspace |
| `dataset` | sha256 of the post-diet curves and labels, a per-split hash, and the sha256 of the base `dataset.npz` |
| environment | device, CUDA_VISIBLE_DEVICES, torch/cuda/numpy versions, host, pid, start/end times |
| `timing` | `epoch_train_s` (train only), `probe_s` (each probe), `trace_overhead_s` (per-batch bookkeeping) |
| `final_eval_mean` | final eval means |

## Caveats
- **`sec` in the original run log.** In traced runs, the `sec` field of the original per-epoch log line (`logs/<name>.jsonl`) includes that epoch's probe time. Use `meta.timing.epoch_train_s` for training time.
- **No mid-batch information.** Per-example contributions to Δw are not stored. Only the batch-level `dw_l2` and the per-example `da_norm` are kept. Reconstruct with `pre*da` from the snapshots if needed.
- **Snapshots are per epoch only.** There are 24 updates between snapshots; use `step_trace` for within-epoch dynamics.
