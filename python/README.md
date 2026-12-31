# Python: reference implementation (legacy) and tools

The Rust crate is the maintained implementation of the symbolic battery. This directory keeps the
**Python code that produced the reported results**, so that every number in `docs/` stays traceable.

## `reference/`: the logical/symbolic feasibility phase (reported results)

| file | original name | role |
|---|---|---|
| `connectome_lib.py` | `flylib.py` | Shiu LIF constants, MB matrix loading (npz, or the committed CSVs), MNIST encoders |
| `circuit_core.py` | `fly_core.py` | shared circuit + trainer: only KC→MBON plastic, fixed Gaussian decoder, AdamW oracle or local rule |
| `symbolic_battery.py` | `logic_symbolic.py` | dual-rail symbolic interface + task battery + controls |
| `mnist_pairs_battery.py` | `logic_mnist_pairs.py` | MNIST image-pair logic tasks (split-half interface) |
| `mnist_pairs_loop.py` | `logic_loop.py` | real MBON→KC / MBON→MBON recurrent second pass (sign-fixed, magnitudes plastic) |
| `prep_mnist_cache.py` | same | rebuilds and verifies the MNIST→ALPN→KC cache |
| `summarize_results.py`, `make_figures.py` | `summarize.py`, same | tables and figures from raw JSONL |
| `jobs/*.jobs`, `run_job_queue.sh`, `run_mnist_pairs_battery.sh` | `jobs_*.txt`, `run_queue.sh`, `run_pairs.sh` | the exact run lists used |

Changes made in this copy: files were renamed, hard-coded host paths were replaced by
repo-relative paths (`FRUITFLY_DATA`, `FRUITFLY_WORK`), and a CSV fallback loader was added so the
symbolic battery runs from the committed connectome export. The math is unchanged. Superseded
launchers, per-job logs, caches and checkpoints are not included. Requirements: `torch`, `numpy`;
`kymatio==0.3.0` for the MNIST cache only; `matplotlib` for figures.

Known issue, kept as is so the record stays faithful: `rewire_kc_mbon` permutes weights within each
KC's real targets instead of rewiring the topology. See the erratum in `docs/feasibility_report.md`.

## `prior_rounds/`: archival

These are the scripts of the earlier MNIST-encoding and teachability rounds. They are summarised in
`docs/prior_mnist_teachability.md`. They expect the original `work/` directory layout and are **not
maintained**.

## `tools/`

| file | role |
|---|---|
| `export_flywire_mb.py` | `mb_graph.npz` → `data/flywire_mb_v783/*.csv` + MANIFEST |
| `export_parity_fixture.py` | Python-reference fixture for `tests/python_parity.rs` |
| `curate_results.py` | original result JSONL → `results/python_reference/*.csv` |
| `curate_rust_results.py` | Rust `runs.jsonl` → compact `results/rust/*` tables |
