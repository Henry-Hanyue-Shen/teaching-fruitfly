# Phase-1 frozen-brain symbolic battery (`ffb battery`)

The frozen full brain (and three control graphs) is driven through the dual-rail ALPN interface
(seed-7 stimuli, 25,600 training / 10,240 validation samples, 31 tasks). Multi-head linear readouts
are trained on ten neuron sets (KC, MBON, DN, central, random subsets, VPN, optic, the input
itself) with 2 readout seeds and 30 epochs. Held-out fits remove 25% of the task-relevant input
combinations of seven tasks from training.

- `symbolic_<variant>_g1.0.json`: per readout, per task, final and best validation accuracy per
  seed, held-out-combination accuracy, activity regime, graph statistics and timing.
- `tables_symbolic_rust.md`: Rust / reference for the milestone rows, held-out combinations and
  activity regimes. `comparisons.json`: all task × readout differences.

Variants: `full`; `mb_only` (only the four ALPN/KC/MBON blocks of the old model);
`shuffle_deg` (post targets permuted across all edges, keeping every neuron's out- and in-degree,
counts and signs; duplicates merged, 306 self-loops); `sign_shuffle` (per-neuron signs permuted;
the network runs away: 63% of neurons active, so it is not a matched-regime control).

Largest validation difference from the reference over all task × readout means: 0.13 pp (full),
2.4 pp (sign_shuffle, in the runaway regime). Readout features are rounded to binary16 as in the
reference, and the feature moments follow the reference reduction order
([../../ATEN_LICENSE_NOTICE.md](../../ATEN_LICENSE_NOTICE.md)).

```bash
ffb battery --variant full --backend cuda --data data/derived/v783 --mb ../data/flywire_mb_v783 --out results/battery
```
