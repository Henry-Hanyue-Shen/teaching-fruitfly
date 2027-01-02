# Full-brain results

Everything under `phase1/`, `battery/`, `phase2/`, `parity/` and `spiking/` was produced by this crate (seed 0,
RTX A6000 for the rate model, CPU for the spiking model). `reference/` holds the outputs of the
earlier GPU implementation of the same study, for comparison only. `calculus_local_rule/` is a later
pre-registered study run with the Python/PyTorch study code on top of that GPU implementation (seeds 0–4).

| directory | content |
|---|---|
| `phase1/` | `ffb stats` and `ffb reach` JSON; sugar GRN → MN9 spiking run (`sugar_mn9_summary.txt`, active-neuron rates, MN9 raster, run metadata) |
| `phase2/runs/` | one JSON per P1 run: arguments, initial/final evaluation per split with activity health, per-epoch history, weight statistics, wall time |
| `phase2/ckpt/` | learned KC→MBON weights, initial weights, plastic edge indices and the fixed decoder of every trained run (`.npz`, readable by `ffb p1-eval`) |
| `phase2/search/` | the Rust HL and CMA-ES search logs (`search_*_rust_v1.json`), the selected rules, and the HL proposer's prompts and answers per round (`hl_proposer/`) |
| `phase2/TABLES.md` | per-head tables for every split, weight/health statistics and learning curves (`ffb tables --runs phase2/runs`) |
| `phase2/comparison_with_reference.md` | Rust rerun vs reference, run by run and head by head |
| `parity/` | the 12 reference checkpoints evaluated by the Rust engine on identical inputs ([README](parity/README.md)) |
| `battery/` | Phase-1 frozen-brain symbolic battery: 4 graph variants × 10 readouts × 31 tasks, held-out combinations ([README](battery/README.md)) |
| `spiking/` | rate-trained BPTT checkpoint evaluated in the Rust Shiu LIF (`ffb spike-validate`) |
| `calculus_local_rule/` | pre-registered Calculus-I study: local `pre*da` rule, fixed decoder, 2–5 seeds per arm, full brain vs wiring-free NoBrain, MB-only, shuffles, encoders, curricula; run JSON, final checkpoints, tables, analyses and code ([README](calculus_local_rule/README.md)) |
| `reference/` | reference per-split accuracies (`phase2_reference_accuracy.csv`), its search logs, its checkpoints (`ckpt/`) and a second run of the reference on two rules (`reference_repeat_runs.json`) |

Run names: `final_<task>_rule_<hw|hl|cma>_s0` re-run the rules selected by the reference search;
`final_<task>_rule_<hl|cma>rust_s0` re-run the rules selected by the Rust search.
