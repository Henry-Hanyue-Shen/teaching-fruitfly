# Results

Curated, compact results from completed runs. Everything here is **validation-only**; accuracy is
in %. Raw `runs.jsonl` logs, caches and checkpoints are not committed.

| directory | produced by | contents |
|---|---|---|
| `reference/` | completed GPU reference runs | symbolic battery, MNIST pairs and MNIST-pair loop: per-run tables, mean ± SD summaries, learning curves, interface ceilings, figures |
| `rust/` | Rust crate on CPU (`fruitfly bench`) | 313 symbolic-battery runs: `runs_symbolic.csv`, `summary_symbolic.csv`, `comparison_with_reference.csv`, `learning_curves_symbolic.csv` |

Every summary row records `n_seeds` and the seed list, so check it before reading an SD. Rust
control conditions mostly ran with one seed. The commands that generated the Rust tables are in
[docs/rust_implementation.md](../docs/rust_implementation.md#exact-bench-commands-and-compute), and
the metric definitions are in [docs/benchmarks.md](../docs/benchmarks.md).
