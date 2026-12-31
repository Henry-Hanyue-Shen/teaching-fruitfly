# teaching-fruitfly

Can a fruit fly (digital) be trained to perform cognitive tasks, such as recognizing numbers or
symbolic reasoning? And can that teach us how to build a recursive, self-improving, adaptive learning
framework that might eventually apply to humans?

## The question: feasibility, not gain

We take the **real, fixed wiring** of the *Drosophila* mushroom body from the FlyWire v783 connectome:
685 antennal-lobe projection neurons (ALPN) → 5,177 Kenyon cells (KC) → 96 mushroom-body output
neurons (MBON). Units follow the Shiu et al. (2024) LIF rate model. We ask whether this circuit can
**acquire** logical and symbolic tasks when

- the topology is frozen (ALPN→KC weights frozen; KC→MBON edge set fixed),
- the input interface and the decoder are declared in advance and **never trained**, and
- **only the 62,261 KC→MBON synaptic weights** change (non-negative), using a backprop oracle or a
  local three-factor rule.

Success means the circuit goes from chance to solving the task while frozen and shuffled-label
controls stay at chance. Beating CNNs or other learners is *not* the criterion, because any MLP
solves these tasks trivially. Comparisons with baselines and wiring controls are secondary
diagnostics: they tell us which constraint decides feasibility.

## Identifying numbers

- **MNIST digits.** With the encoder, ALPN→KC weights and Shiu f–I response fixed, only the
  62,261 KC→MBON weights plastic and a fixed non-trainable decoder, the real mushroom-body circuit
  learns digit classification: validation accuracy rises from chance (8.57%) to **97.00%**
  (gauss0 initialization); the single official test pass is **97.12%**. A local no-autograd rule
  reaches **97.30%** validation. Frozen and shuffled-label controls stay at chance. See
  [prior MNIST/teachability results](docs/prior_mnist_teachability.md).
- **Clean symbolic digits.** With the same fixed connectome and declared bit-rail interface,
  arithmetic on clean digit symbols is acquired: `(a+b) mod 10` reaches **98.7%** validation and
  19-class `a+b` reaches **97.6%**. The full digit task battery is in
  [docs/benchmarks.md](docs/benchmarks.md).

## Identifying symbolic

These are validation results from the Python reference, mean ± SD over 3 seeds, 30 epochs unless
noted ([full report](docs/feasibility_report.md)).

- **Most logical functions of explicit symbols are acquired.** From chance to 100% on AND, OR,
  XOR, XNOR, parity-3/4, majority-5, 2:1 MUX, `(b0∧b1)∨(b2⊕b3)`, a random 4-input table,
  binary→one-of-8 decoding, 2-bit addition, comparison and equality.
- **Arithmetic and operator tables are acquired too:** 3-bit+3-bit mod 8 **98.6%**, an adapted
  **ListOps-style depth-1** operator task **90.4%** (96.0% at 200 epochs).
- **The boundary is parity order:** parity-5 needs a longer schedule (99.7% at 200 epochs);
  **parity-8 is not acquired** (≤ 71%, underfit).
- **The essential constraint is the KC f–I nonlinearity.** With linear KCs, parity-3 falls to
  73.7%, add mod 8 to 59.8% and ListOps to 61.4%. The specific real ALPN→KC wiring is *not*
  essential: random wiring works as well or better.
- **A truth table is not a rule.** On held-out patterns, Boolean functions generalize (97–100%)
  but arithmetic does not (15–61%): it is stored as a lookup table.
- **A local rule is enough** wherever the oracle succeeds (still a supervised error signal).
- **MNIST-digit pair compositions:** separable compositions reach the interface ceiling; XOR,
  same/different and sum stay below it (76/83/38%). A plastic second pass through the **real
  MBON→KC feedback edges** lifts them to 90.0/90.1/55.3%.

Evidence tables: `results/python_reference/summary_symbolic.csv` and
`results/python_reference/summary_mnist_pairs*.csv`. Erratum found during the port: the legacy
"KC→MBON rewired" control only permuted weights within the real edge set. The Rust port adds a
true topology rewire (`kc_mbon_rewired`); see [docs/rust_port.md](docs/rust_port.md).

### Independent reproduction in Rust

The Rust crate re-ran the battery on CPU: 313 runs at the reference sizes, using the same fixed
connectome, interface and decoder ([details](docs/rust_port.md), tables in `results/rust/`).

- **Every feasibility conclusion above is reproduced.** On all 31 tasks, plastic-circuit accuracy
  is within 1.9 pp of Python (median difference 0.0 pp). Frozen and shuffled-label controls stay at
  chance, and `linear_kc` again collapses parity-3, addition and ListOps.
- **New true topology control:** with KC→MBON edges rewired to new MBON targets (degree-preserving),
  every task acquired by the real circuit is still acquired (ListOps-1 94.0 ± 0.4%, add mod 8
  99.7 ± 0.1%, 3 seeds). The specific real KC→MBON edge set is therefore not essential either.
  The one gap is the underfit parity end: parity-5 67.6 ± 1.0% rewired vs 77.7 ± 3.9% real.

## Repository layout

| path | content |
|---|---|
| `src/` | Rust implementation (crate `teaching-fruitfly`, binary `fruitfly`): `flywire.rs` connectome + wiring controls, `interface.rs` dual-rail symbolic interface, `tasks.rs` task battery, `dataset.rs` noisy datasets + frozen KC code, `model.rs` LIF rate model / plastic KC→MBON / fixed decoder, `train.rs` oracle + local rule, `bench.rs` conditions and suites, `metrics.rs` records and tables |
| `tests/` | parity against the Python reference (`python_parity.rs` + fixture) and end-to-end smoke training |
| `data/flywire_mb_v783/` | compact FlyWire v783 MB export (1.3 MB, CC BY 4.0), see [data/README.md](data/README.md) |
| `docs/` | [feasibility report](docs/feasibility_report.md), [status](docs/status.md), [benchmarks](docs/benchmarks.md), [methods and limitations](docs/methods_and_limitations.md), [Rust port](docs/rust_port.md), [prior MNIST/teachability rounds](docs/prior_mnist_teachability.md), [conventions](docs/conventions.md) |
| `results/python_reference/` | curated tables and figures from the completed Python runs |
| `results/rust/` | measured Rust runs (summaries, compact run tables, comparison with Python) |
| `python/` | the Python reference that produced the reported results (legacy), archival prior-round scripts, export/curation tools |

## Quickstart

```bash
cargo build --release
cargo test --release                                   # unit + Python-parity + smoke tests (about 1 s after build)
cargo run --release -- inspect                         # connectome, interface and initial-circuit statistics
cargo run --release -- tasks                           # task battery, conditions, suites
cargo run --release -- train --tasks xor2,parity3 --epochs 5 --verbose
cargo run --release -- train --tasks parity3 --kc-response linear      # the essential-constraint ablation
cargo run --release -- bench --suite smoke --out-dir work/smoke         # 4 runs, about 1 s
cargo run --release -- bench --suite core --out-dir work/core           # full battery, 3 seeds (CPU: about 30–60 min)
cargo run --release -- bench --conditions plastic,kc_mbon_rewired --tasks listops1,parity5 --seeds 0,1,2
```

Every bench writes `runs.jsonl` (one record per run, with epoch and step traces) and `summary.csv`.
Use `--threads N` on shared machines. The defaults reproduce the reference sizes: 51,200 train and
10,240 validation samples, batch 512, 30 epochs, AdamW lr 1e-3, wd 1e-4, cosine schedule.

## Implementations

- **Rust (maintained):** the complete symbolic-battery pipeline, written natively in Rust and
  running on the CPU. It covers connectome loading, the declared interface, the KC code, the plastic
  KC→MBON layer with an analytic gradient, the AdamW oracle and the local three-factor rule, every
  control condition, evaluation and logging. A parity test checks it against the Python reference:
  identical connectome, rails and labels, and matching forward pass, gradient and optimiser steps.
- **Python (`python/reference`, legacy):** produced every number in the report, on GPUs. It is the
  only implementation of the MNIST image-pair battery and the recurrent MBON→KC loop, which are not
  yet ported.

## Data and attribution

- **FlyWire v783 connectome** (CC BY 4.0): Dorkenwald et al., *Nature* 634, 124–138 (2024); Schlegel
  et al., *Nature* 634, 139–152 (2024); FlyWire Consortium.
- **LIF model constants and the neurotransmitter-signed graph:** Shiu et al., *Nature* 634, 210–219
  (2024).
- **MNIST** (prior rounds and image-pair battery only): LeCun, Bottou, Bengio and Haffner (1998). It
  is not redistributed here.

## Reproducibility limits

- Validation-only results; best-epoch selection is mildly optimistic (final epochs are within about
  0.3 pp).
- Rust and Python use different random streams. Agreement between them is statistical, not bitwise.
  Each implementation is seed-for-seed deterministic, and Rust results do not depend on the thread
  count.
- This is a rate surrogate, not a spiking simulation. Only the MB subnetwork is modelled, with no
  DAN/APL dynamics, and the error signal is supervised.
- The symbolic interface is engineered: one declared assignment of real ALPN cell types to bit rails.

## Roadmap

1. **Memory and recurrence for sequence tasks:** present tokens one at a time through the dual-rail
   code, carry state through the real MBON→KC loop, and target nested ListOps (depth 2+) and SCAN.
   Port the loop model to Rust first.
2. **Loop attribution:** a parameter-matched non-recurrent control, a true topology rewire of the
   loop, T = 1 versus T = 3, and a local (eligibility-trace) rule for the loop.
3. **Reward-only plasticity:** a scalar reward × eligibility trace (a DAN-like signal) on XOR,
   parity-3 and addition.
4. **Robustness:** more interface assignment seeds (`--rail-seed`), glomerulus-grouped rails, and a
   sweep over noise σ.
5. **Rule generalization:** structured codes (thermometer and number-line) and curricula, to test
   whether arithmetic *rules* rather than lookup become feasible.

## Status and license

The logical/symbolic phase is complete. The Rust port covers the symbolic battery; see
[docs/status.md](docs/status.md). The code license has not been chosen yet. The data in
`data/flywire_mb_v783/` remains under its original CC BY 4.0 terms.
