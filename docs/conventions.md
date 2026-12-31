# Naming, layout and logging conventions

## Names

- **Project / repository:** `teaching-fruitfly`. **Rust crate:** `teaching-fruitfly` (library
  `teaching_fruitfly`). **Binary:** `fruitfly`.
- **Prose:** "fruit fly" in plain text, *Drosophila* mushroom body (MB) in scientific text. The
  connectome is always "FlyWire v783". Cell classes are written ALPN (antennal-lobe projection neuron),
  KC (Kenyon cell) and MBON (MB output neuron).
- **Files and identifiers:** snake_case throughout. One module per concept: `flywire.rs`,
  `interface.rs`, `tasks.rs`, `dataset.rs`, `model.rs`, `train.rs`, `bench.rs`, `metrics.rs`.
- **Tasks:** `<operation><arity>` or `<operation>_<detail>`, for example `xor2`, `parity5`,
  `add3x3_mod8` and `digits_sum_mod10`. Legacy names (`maj5`, `cmp3`, `d_sum19`, …) are accepted as
  aliases and recorded in each run record as `legacy_task`.
- **Conditions:** describe the single change relative to `plastic`, for example `linear_kc`,
  `alpn_kc_rewired`, `kc_mbon_shuffle_weights` and `holdout25`. A legacy-group → condition map is in
  `python/tools/curate_results.py`.
- **Edge files:** `<pre>_to_<post>.csv` with the header `pre,post,synapses`. Indices are local within
  each class.

## Layout

| path | content | committed? |
|---|---|---|
| `src/`, `tests/` | Rust implementation, unit, parity and smoke tests | yes |
| `data/flywire_mb_v783/` | compact connectome export (about 1.3 MB) + MANIFEST with hashes | yes |
| `data/local/` | your local MNIST / npz inputs for the Python reference | no (gitignored) |
| `docs/` | curated reports and definitions | yes |
| `results/python_reference/` | curated tables and figures from the completed Python runs | yes |
| `results/rust/` | measured Rust runs (summary CSVs + compact run tables) | yes |
| `python/reference/` | the Python implementation that produced the reported results | yes (legacy/reference) |
| `python/prior_rounds/` | archival scripts from the prior MNIST/teachability rounds | yes (archival, not maintained) |
| `python/tools/` | export, fixture and curation scripts | yes |
| `work/` | scratch outputs: bench runs, caches, logs | no (gitignored) |

## Run records (`runs.jsonl`)

There is one JSON object per (suite, condition, task, seed) with schema `teaching-fruitfly/run/v1`.
Fields:

- identity: `run_id = suite/condition/task/s<seed>`, `implementation`, `version`;
- the declared interface and circuit: `code`, `patterns`, `rail_order`, `sigma`, `alpn_kc`,
  `kc_response`, `kc_subset`, `kc_mbon`, `holdout`;
- plasticity: `rule`, `labels`, `frozen`, `epochs`, `lr`, `weight_decay`, `batch_size`, `readout_seed`;
- data: `n_train`, `n_val`, `n_train_patterns`, `n_val_patterns`, `kc_active_frac`, `majority_baseline`;
- outcome: `pre_val_acc`, `best_val_acc`, `best_epoch` (−1 = never beat the initial weights),
  `final_val_acc`, `final_train_acc`, `delta_fro_rel`, `frac_zero_after`, `n_trainable_edges`,
  `n_silent_mbon_init`, `calib_kappa`, `secs`;
- traces: `epoch_trace` (val acc/loss, train loss/acc per epoch) and `step_trace` (val acc at global
  steps 1, 2, 4, …, 16384).

`summary.csv` aggregates by (condition, task): mean and sample SD over seeds of best and final
validation accuracy, in percent.

Raw `runs.jsonl` files (which carry the traces) stay under `work/`. The repository commits only the
summaries and compact per-run tables without traces.
