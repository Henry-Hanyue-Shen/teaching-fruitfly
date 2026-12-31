# Results

Curated, compact results from completed runs. Everything here is **validation-only** and answers
the feasibility question: does the fixed circuit go from chance to solving the task? Accuracies
are in %. Raw `runs.jsonl` logs, caches and checkpoints are not committed.

| directory | produced by | contents |
|---|---|---|
| `python_reference/` | Python reference on GPU (`python/reference/`) | symbolic battery, MNIST pairs and MNIST-pair loop: per-run tables, mean ± SD summaries, learning curves, interface ceilings, figures |
| `rust/` | Rust crate on CPU (`fruitfly bench`) | 313 symbolic-battery runs: `runs_symbolic.csv`, `summary_symbolic.csv`, `comparison_with_python.csv`, `learning_curves_symbolic.csv` |

Every summary row records `n_seeds` and the seed list, so check it before reading an SD. Rust
control conditions mostly ran with one seed. The commands that generated the Rust tables are in
[docs/rust_port.md](../docs/rust_port.md#exact-bench-commands-and-compute), and the metric
definitions are in [docs/benchmarks.md](../docs/benchmarks.md).
