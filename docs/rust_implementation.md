# Rust implementation: verification and measured reproduction

The Rust crate (`teaching-fruitfly`, binary `fruitfly`) implements the **symbolic feasibility
battery** natively on CPU. This page describes the modules, the checks against the reference
fixture, and the measured reproduction. Tables are in [results/rust/](../results/rust/).

## Modules

| module | responsibility |
|---|---|
| `flywire.rs` | load the committed FlyWire v783 MB export; signed ALPN→KC, KC→MBON, MBON→KC and MBON→MBON matrices; wiring controls (ALPN→KC source rewire, KC→MBON weight shuffle, **true degree-preserving KC→MBON topology rewire**) |
| `interface.rs` | declared dual-rail (16 rails = 8 bits × on/off) and single-rail glomerular interfaces on real ALPN cell types (declared seed-11 type order, or `--rail-seed`) |
| `tasks.rs` | 31-task logical/symbolic battery (Boolean, parity ladder, composition, lookup, arithmetic, relations, ListOps-style depth-1, clean digits), with legacy-name aliases |
| `dataset.rs` | noisy pattern datasets (σ = 0.15), hold-out splits, frozen ALPN→KC drive and KC rate code |
| `model.rs` | Shiu et al. LIF f–I rate curve and derivative, masked non-negative plastic KC→MBON, fixed calibrated Gaussian decoder |
| `train.rs` | analytic gradient; AdamW + cosine oracle; local three-factor rule; minibatches; deterministic reduction (independent of thread count); epoch and step traces |
| `bench.rs`, `metrics.rs`, `main.rs` | named conditions and suites; `inspect`, `tasks`, `train` and `bench` commands; JSONL run records and CSV summaries |

**Scope.** The crate implements the symbolic battery. The MNIST image-pair battery and the recurrent
MBON→KC loop belong to the completed GPU reference study; their curated results are in
[results/reference/](../results/reference/).

## Verification

All commands were run on this repository (Rust 1.94.1, shared 2×RTX A6000 host, CPU only).

| check | result |
|---|---|
| `cargo fmt --check` | clean |
| `cargo clippy --release --all-targets` | no warnings |
| `cargo test --release` | 17 passed: 10 unit, 4 reference parity, 3 smoke |
| unit tests | finite-difference checks of the analytic gradient and the LIF derivative; LIF curve shape; KC→MBON shapes and init scale; controls preserve degrees and weights; dual-rail constant drive; task label ranges and known identities; training determinism |
| reference parity (`tests/reference_parity.rs` + fixture) | identical rail assignment (dual and single); identical labels on all 256 patterns for every task; forward pass (MBON rates, logits, loss) within rel 1e-4; gradient and 3 AdamW + 3 local-rule update steps within float tolerance |
| smoke (`tests/smoke_training.rs`) | on the real connectome, the plastic circuit learns AND and XOR while the frozen one does not; runs are reproducible per seed; controls change what they claim to change |
| determinism across builds and threads | six recorded bench runs (`plastic`, `kc_mbon_rewired` and `shuffled_labels` × `xor2` and `random_table8`, seed 0) were re-run with the HEAD binary at 8 threads. The originals ran at 10–12 threads. Every accuracy and best epoch matched **exactly** |

Parity is exact for the deterministic parts: connectome, rails, labels, and one forward, gradient
and update step on a fixed batch. It is statistical for full training runs, because the Rust crate
and the reference runs draw noise, decoders and minibatch orders from different random streams.

## Measured reproduction (Rust, CPU)

The runs use the reference sizes: 51,200 noisy training and 10,240 validation samples, batch 512,
30 epochs (200 for `long200`), AdamW lr 1e-3 and wd 1e-4 with a cosine schedule. Accuracy is the
best-epoch validation accuracy in %, mean ± SD over seeds, with the number of seeds in parentheses.
The full tables are in `results/rust/`:

- `summary_symbolic.csv`: 187 (condition, task) groups
- `runs_symbolic.csv`: 313 runs
- `comparison_with_reference.csv`: 169 groups shared with the reference runs
- `learning_curves_symbolic.csv`

| task | plastic reference | plastic Rust | local_rule reference | local_rule Rust | linear_kc reference | linear_kc Rust |
|---|---:|---:|---:|---:|---:|---:|
| xor2 | 100.00 ± 0.00 (3) | 100.00 ± 0.00 (3) | 100.00 ± 0.00 (3) | 100.00 (1) | 100.00 ± 0.00 (3) | 100.00 (1) |
| parity3 | 100.00 ± 0.00 (3) | 99.99 ± 0.01 (3) | 100.00 ± 0.00 (3) | 100.00 (1) | 73.71 ± 5.75 (3) | 82.33 (1) |
| parity5 | 79.59 ± 3.38 (3) | 77.72 ± 3.89 (3) | 90.08 ± 0.94 (3) | 89.51 (1) | 50.49 ± 0.32 (3) | 50.80 (1) |
| parity8 | 58.45 ± 2.10 (3) | 59.68 ± 3.35 (3) | 57.29 ± 1.51 (3) | 59.60 (1) | 52.19 ± 2.58 (3) | 50.62 (1) |
| majority5 | 100.00 ± 0.00 (3) | 100.00 ± 0.00 (3) | 100.00 ± 0.00 (3) | 100.00 (1) | 100.00 ± 0.00 (3) | 100.00 (1) |
| add3x3_mod8 | 98.57 ± 0.64 (3) | 97.99 ± 0.33 (3) | 98.92 ± 0.36 (3) | 98.86 (1) | 59.78 ± 0.22 (3) | 56.36 (1) |
| listops1 | 90.37 ± 2.82 (3) | 90.16 ± 0.94 (3) | 92.12 ± 2.87 (3) | 93.25 (1) | 61.40 ± 0.83 (3) | 61.78 (1) |
| random_table8 | 89.83 ± 0.43 (3) | 88.15 ± 2.07 (3) | 91.56 ± 0.25 (3) | 92.15 (1) | 63.20 ± 1.23 (3) | 63.56 (1) |

Longer schedule (`long200`, 3 seeds each in the reference and Rust): parity-5 99.68 vs 99.08,
parity-8 70.96 vs 70.07, ListOps-1 96.02 vs 95.71, random table-8 98.76 vs 97.60.

**Reproduction summary.** Over all 31 `plastic` tasks, the Rust best-epoch accuracy is within
**1.87 pp** of the reference (median |Δ| 0.00 pp). Over all 169 shared groups the median |Δ| is
0.27 pp, and 139/169 groups are within 2 pp. The larger gaps (up to 9.65 pp) are all single-seed
Rust cells in high-variance conditions: `holdout25` arithmetic and parity, the single-rail
interface, and `linear_kc` parity-3, whose reference SD is 5.75. Frozen and shuffled-label
controls stay at baseline in both. All of the report's feasibility conclusions are reproduced.

## True KC→MBON topology control

The reference "KC→MBON rewired" control only permuted weights within the real edge set (see the
erratum in [feasibility_report.md](feasibility_report.md)). The Rust crate keeps that control as
`kc_mbon_shuffle_weights` and adds `kc_mbon_rewired`, which keeps every KC's out-degree and
synapse counts but sends its edges to **new MBON targets**. The edge set then differs from the
real one.

| task | plastic (real topology) | kc_mbon_rewired |
|---|---:|---:|
| xor2, parity3, majority5, and2, copy_b0 | 100 (3) | 100 (3) |
| add3x3_mod8 | 97.99 ± 0.33 (3) | 99.65 ± 0.13 (3) |
| listops1 | 90.16 ± 0.94 (3) | 93.95 ± 0.38 (3) |
| random_table8 | 88.15 ± 2.07 (3) | 88.68 ± 0.22 (3) |
| parity5 | 77.72 ± 3.89 (3) | **67.55 ± 0.99 (3)** |
| parity8 | 59.68 ± 3.35 (3) | 50.89 ± 0.18 (3) |
| clean-digit tasks (7) | 98.2–100 (1) | 99.8–100 (1) |

**Reading.** Feasibility does not depend on the specific real KC→MBON edge set. Rewired circuits
acquire every task the real circuit acquires, at the same or higher accuracy. The one exception is
the hard parity end (parity-5/8 at 30 epochs), where the real topology is ahead by about 10 pp.
That difference is a hypothesis from three seeds; longer schedules and more seeds will resolve it.
Together with `alpn_kc_rewired`, the essential constraint is the KC f–I nonlinearity (`linear_kc`),
not the specific wiring.

## Exact bench commands and compute

Binary: `cargo build --release` → `target/release/fruitfly`. Each suite was run once. The outputs
went to `work/bench/<suite>/` (gitignored) and were condensed into `results/rust/`.

| suite (runs) | command | Σ job time |
|---|---|---:|
| core (144) | `fruitfly --threads 12 bench --suite core` (seeds 0,1,2) | 33 min |
| controls (77) | `fruitfly --threads 10 bench --suite controls --seeds 0` | 37 min |
| controls_rewired_s12 (22) | `fruitfly --threads 8 bench --suite controls_rewired_s12 --conditions kc_mbon_rewired --tasks controls --seeds 1,2` | 14 min |
| digits (35) | `fruitfly --threads 10 bench --suite digits --conditions plastic,frozen,holdout25,linear_kc,kc_mbon_rewired --tasks digits --seeds 0` | 17 min |
| interface (23) | `fruitfly --threads 12 bench --suite interface` (seed 0) | 12 min |
| long (12) | `fruitfly --threads 12 bench --suite long` (seeds 0,1,2) | 35 min |
| smoke (4) | `fruitfly bench --suite smoke --out-dir work/smoke` | ≈ 1–2 s |

CPU budget limited the control conditions to one seed, plus seeds 1 and 2 for `kc_mbon_rewired`,
where the reference runs used three. The Rust digits suite also omits `shuffled_labels`, `local_rule`
and `kc_mbon_shuffle_weights`. Suites ran several at a time on a shared host, so the per-suite
times are sums of per-job times, not wall-clock.

## Limitations of the Rust reproduction

- CPU only (rayon). There is no GPU backend, and a full `core` suite takes about half an hour.
- The MNIST pair battery and the recurrent MBON→KC loop are not in the Rust crate.
- Agreement for training runs is statistical, not bitwise, for the reasons above.
- The Rust-native `--rail-seed` shuffles use a different RNG from the reference runs. Only the
  declared seed-11 order is shared, through `data/flywire_mb_v783/alpn_type_order_seed11.csv`.
