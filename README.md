# teaching-fruitfly

Teaching cognitive and symbolic tasks to a digital *Drosophila* with the real FlyWire v783 wiring.
The repository has two Rust crates:

| part | crate | scope |
|---|---|---|
| **Mushroom body** (repository root) | `teaching-fruitfly`, binary `fruitfly` | the 685 ALPN → 5,177 KC → 96 MBON circuit; only the 62,261 KC→MBON weights learn; task battery, AdamW oracle and local three-factor rule on CPU |
| **Full brain** ([`fullbrain/`](fullbrain/)) | `fruitfly-fullbrain`, binary `ffb` | the whole adult brain (138,639 neurons, 15.09 M connections, 54.5 M synapses): data pipeline, Shiu LIF spiking model, full-brain rate model on CPU/CUDA, KC→MBON plasticity *inside* the full recurrent brain (BPTT and local rules), Heuristic Learning vs CMA-ES, Calculus-I probes, controls, Lean proofs |

## Full brain in brief

- **The whole FlyWire v783 brain runs in Rust.** The public files are converted byte-identically;
  the Shiu LIF reproduces the sugar-GRN → MN9 activation (94.4 Hz); a full-brain rate model runs on
  CPU and CUDA. On identical inputs the Rust engine reproduces the earlier reference runs: 68
  checkpoint evaluations agree within 0.26 pp.
- **Plasticity inside the full brain works, but weakly.** With a fixed decoder, training only the
  62,261 KC→MBON synapses inside the recurrent brain raises a 5-task symbolic battery from 33.6%
  to 44.7% (BPTT, 256 updates) or 47.4–47.8% (HL-selected local rule, 64 updates). A frozen brain
  with a *trained* readout of the same parameter count reaches 83.6–91.5%. The 96-MBON output stage
  is the bottleneck, and the FlyWire synapse counts give no advantage over permuted magnitudes.
- **Heuristic Learning beats equal-budget CMA-ES**, again in the Rust rerun: validation 0.464 vs
  0.394 and sealed test 47.4% vs 37.4%, with 10 full-brain evaluations each. It works as a tuner of
  the three-factor rule, not as rule discovery.
- **Calculus-I graph-property probes do not generalise beyond the input.** No brain arm, plastic
  or frozen, beats a no-brain readout of the input on held-out parameter ranges or compositions.
  These are classifiers, not calculus.
- **With a hand-engineered difference encoder, the brain learns Calculus-I heads and generalises OOD, but wiring-free
  random expansion does as well or better.** A pre-registered study with the local `pre*da` rule and a fixed decoder
  reaches 84.5 ± 3.5% OOD (91.2 ± 1.3% with a diverse curriculum). A wiring-free random-expansion control reaches
  88.4 ± 0.6% (94.1 ± 0.5%): a connectome contribution is not detected, and four times longer training does not
  detectably narrow the gap. The real brain does beat MB-only, shuffled and linear controls overall. The claim that it
  derives second-order information on its own is not supported
  ([results](fullbrain/results/calculus_local_rule/)).
- **The rate-trained weights do not transfer to the spiking model.** Predictions collapse to
  constant classes; the rate → spiking reduction and the input interface are mismatched.
- **Frozen full-brain reservoirs** (milestone, reference implementation): the central-brain readout
  learns more of the symbolic battery than the trained MB did (parity-5 86.5% vs 77.7%). A
  degree-preserving shuffled connectome does as well, and no readout generalises to held-out
  task-relevant input combinations (see the correction below).

Details, tables and commands: [fullbrain/README.md](fullbrain/README.md). For a version written for you, give your own
agent [this prompt](#run-a-reader-personalised-report-with-your-own-agent).

# Mushroom-body model

A digital *Drosophila* mushroom body with the real FlyWire v783 wiring. The circuit topology and
the readout are fixed; learning changes only the 62,261 KC→MBON synaptic weights. The circuit
acquires logical, symbolic and digit tasks from a declared interface.

The root crate (`teaching-fruitfly`, binary `fruitfly`) implements the
fixed-connectome rate model, the task battery, training with an analytic-gradient AdamW oracle or a
local three-factor rule, the wiring controls and the evaluation pipeline on CPU.

## Circuit and training setup

- **Circuit:** 685 antennal-lobe projection neurons (ALPN) → 5,177 Kenyon cells (KC) → 96
  mushroom-body output neurons (MBON), the FlyWire v783 mushroom body. ALPN→KC is the real signed
  synapse-count matrix (27,848 edges, gain 0.15), frozen. Unit rates follow the steady-state Shiu
  et al. (2024) LIF f–I curve.
- **Plasticity:** the KC→MBON edge set is the real 62,261-synapse set and stays fixed. Only the
  non-negative weights on those edges change, initialised at the real synapse count × 0.001375.
  ALPN→KC, the KC f–I curve and the MBON standardisation are frozen.
- **Decoder:** a fixed Gaussian 96→C readout, calibrated once on initial MBON rates and never
  trained.
- **Symbolic interface:** 8 explicit binary inputs → 16 rails (bit=1 and bit=0 for each bit),
  assigned as whole ALPN cell types. Active rails are driven at 0.9 and inactive rails at 0.1, plus
  N(0, 0.15) input noise per ALPN. A run uses 51,200 noisy training and 10,240 validation samples,
  batch 512 and 30 epochs, with AdamW (lr 1e-3, wd 1e-4, cosine schedule) unless stated otherwise.

## Identifying numbers

Validation accuracy (%) on the 6,000-image MNIST validation split, best epoch, unless noted. These
are results from the completed GPU reference rounds; curated tables are in
[results/reference/](results/reference/).

- **MNIST digits.** A fixed wavelet-scattering input interface drives the frozen ALPN→KC pathway
  and Shiu f–I response; the decoder is a fixed Gaussian readout. Changing only the 62,261
  KC→MBON weights raises validation accuracy from 8.57% at initialisation to **97.00%** (gauss0
  decoder), and the single official test pass is **97.12%** (9,712/10,000). The local three-factor
  rule reaches **97.30%** validation. Over four seeds, AdamW with gauss0 averages
  96.996 ± 0.034%. Frozen and shuffled-label controls stay at baseline. See
  [prior MNIST and teachability results](docs/prior_mnist_teachability.md).
- **Clean symbolic digits.** With the symbolic interface on the same fixed connectome,
  `(a+b) mod 10` reaches **98.71 ± 0.24%** validation and 19-class `a+b` reaches
  **97.63 ± 1.09%** (mean ± SD, 3 seeds).

## Identifying symbolic

Validation accuracy (%), mean ± SD over 3 seeds and 30 epochs unless noted. These are the completed
GPU reference runs ([full report](docs/feasibility_report.md), tables in
[results/reference/](results/reference/)); the CPU Rust reproduction is described below.

- **Logical functions of explicit symbols are acquired.** From initialisation to about 100% on
  AND, OR, XOR, XNOR, parity-3, majority-5, 2:1 MUX, the composed formula
  `(b0∧b1)∨(b2⊕b3)`, a random 4-input truth table and binary→one-of-8 decoding. Parity-4 reaches
  99.71 ± 0.07%, 2-bit+2-bit addition 100%, comparison 99.99 ± 0.01% and equality 100%.
- **Arithmetic and operator tables are acquired.** 3-bit+3-bit mod 8 reaches **98.57 ± 0.64%**.
  An adapted **ListOps-style depth-1** task (MAX, MIN, SUM mod 8 or ABSDIFF selected by a 2-bit
  operator token, applied to two 3-bit operands) reaches **90.37 ± 2.82%**, rising to
  **96.02 ± 1.33%** at 200 epochs. A random 8-input truth table reaches 89.83 ± 0.43%, and
  98.76 ± 0.24% at 200 epochs.
- **The boundary is parity order.** Parity-4 reaches 99.71 ± 0.07%. Parity-5 reaches
  79.59 ± 3.38% at 30 epochs and 99.68 ± 0.12% at 200. **Parity-8 is not acquired**: 58.45 ± 2.10%
  at 30 epochs and 70.96 ± 1.37% at 200, with training accuracy around 75%, so the failure is
  underfitting.
- **The KC f–I nonlinearity is the essential constraint.** A linear KC response leaves XOR at 100%
  but reduces parity-3 to 73.71 ± 5.75%, parity-5 to 50.49 ± 0.32%, add mod 8 to 59.78 ± 0.22% and
  ListOps-1 to 61.40 ± 0.83%. The real ALPN→KC wiring is not required: degree-preserving rewiring
  gives 99.94 ± 0.04% on add mod 8 and 98.45 ± 0.31% on ListOps-1.
- **Arithmetic is learned as a lookup table, not a rule.** With 25% of input patterns held out,
  Boolean functions generalise (XOR 100%, parity-3 99.98 ± 0.02%, equality 97.02 ± 1.49%) while
  arithmetic does not: add mod 8 61.09 ± 3.52%, ListOps-1 37.01 ± 4.20%, clean-digit
  `(a+b) mod 10` 15.40 ± 3.96% and 19-class `a+b` 10.15 ± 1.24%.
  *Correction from the full-brain study:* this split held out 25% of the 8-bit patterns, so every
  task-relevant bit combination of XOR, parity-3 and equality was still seen in training. Holding
  out 25% of the task-relevant combinations instead gives 0–9% on XOR, parity-3 and add mod 8 for
  every full-brain, MB-only and shuffled readout (systematically wrong, not chance). The Boolean
  "generalisation" above is therefore an evaluation artifact; the mushroom-body model itself has
  not been rerun under the task-relevant split.
- **A local rule is sufficient.** The local three-factor rule (presynaptic KC rate × local f–I
  derivative × class-error broadcast through the frozen decoder, with per-synapse metaplastic
  normalisation) matches or exceeds AdamW on every task tested: parity-5 90.08 ± 0.94% vs
  79.59 ± 3.38%, ListOps-1 92.12 ± 2.87% vs 90.37 ± 2.82%, clean-digit `(a+b) mod 10`
  98.99 ± 0.23% vs 98.71 ± 0.24%. The error signal is supervised.
- **MNIST-digit pairs.** With two digit images presented together, separable compositions reach
  the interface ceiling: AND of the two parities 94.59 ± 0.28%, OR 94.60 ± 0.26%, both digits <5
  93.95 ± 0.33%, a>b 89.53 ± 0.33%. Non-separable compositions stay below it: XOR of parities
  76.48 ± 1.22%, same/different 83.44 ± 0.42%, sum mod 10 37.74 ± 2.43% (60 epochs). A second,
  plastic pass through the real MBON→KC feedback edges lifts these to **90.04 ± 0.58%**,
  **90.10 ± 0.30%** and **55.25 ± 1.95%**.

### Rust reproduction (CPU)

The Rust crate re-ran the symbolic battery at the reference sizes on CPU: 313 runs over 31 tasks
and the control conditions, with the same fixed connectome, interfaces and decoder. Tables are in
[results/rust/](results/rust/), details in
[docs/rust_implementation.md](docs/rust_implementation.md).

- **Reproduction.** On all 31 plastic-condition tasks the Rust accuracy is within 1.87 percentage
  points of the reference runs (median |Δ| 0.00 pp): parity-5 77.72 ± 3.89%, add mod 8
  97.99 ± 0.33%, ListOps-1 90.16 ± 0.94%, random table-8 88.15 ± 2.07%, clean-digit
  `(a+b) mod 10` 98.15% and `a+b` 98.91% (the last two with 1 seed). Over all 169 shared
  (condition, task) groups the median |Δ| is 0.27 pp and 139/169 are within 2 pp. Frozen and
  shuffled-label controls remain at baseline; the linear-KC ablation again reduces parity-3 to
  82.33%, add mod 8 to 56.36% and ListOps-1 to 61.78% (1 seed each).
- **True KC→MBON topology control.** Rewiring each KC's outputs to new MBON targets, preserving
  every KC's out-degree and synapse counts, leaves acquisition intact: 100% on XOR, parity-3,
  majority-5 and AND; add mod 8 99.65 ± 0.13% and ListOps-1 93.95 ± 0.38% (3 seeds). At the
  underfit parity end it is lower: parity-5 67.55 ± 0.99% vs 77.72 ± 3.89% with the real topology;
  parity-8 50.89 ± 0.18% vs 59.68 ± 3.35%. The reference "KC→MBON rewired" control only permuted
  weights within each KC's real targets; the Rust crate keeps that as `kc_mbon_shuffle_weights` and
  adds the topology rewire `kc_mbon_rewired` used here.

## Rust implementation and quickstart (mushroom body)

The crate covers connectome loading, the declared symbolic interfaces, the 31-task battery, the
LIF rate model, the plastic KC→MBON layer with an analytic gradient, the AdamW oracle and the local
three-factor rule, every control condition, evaluation and JSONL/CSV logging.

```bash
cargo build --release
cargo test --release                 # 10 unit, 4 reference-parity, 3 smoke tests
cargo run --release -- inspect       # connectome, interface and initial-circuit statistics
cargo run --release -- tasks         # task battery, conditions, suites
cargo run --release -- train --tasks xor2,parity3 --epochs 5 --verbose
cargo run --release -- train --tasks parity3 --kc-response linear    # KC-ablation example
cargo run --release -- bench --suite smoke --out-dir work/smoke      # 4 runs, about 1 s
cargo run --release -- bench --suite core --out-dir work/core        # full battery, 3 seeds, 30–60 min CPU
cargo run --release -- bench --conditions plastic,kc_mbon_rewired --tasks listops1,parity5 --seeds 0,1,2
```

Every bench writes `runs.jsonl` (one record per run, with epoch and step traces) and `summary.csv`.
Use `--threads N` on shared machines. Defaults: 51,200 training and 10,240 validation samples,
batch 512, 30 epochs, AdamW lr 1e-3, wd 1e-4, cosine schedule.

### Repository layout

| path | content |
|---|---|
| `src/` | Rust crate `teaching-fruitfly`, binary `fruitfly`: `flywire.rs` connectome and wiring controls, `interface.rs` symbolic interfaces, `tasks.rs` task battery, `dataset.rs` noisy datasets and frozen KC code, `model.rs` LIF rate model / plastic KC→MBON / fixed decoder, `train.rs` oracle and local rule, `bench.rs` conditions and suites, `metrics.rs` records and tables |
| `tests/` | parity against the reference fixture (`reference_parity.rs` + fixture) and end-to-end smoke training |
| `data/flywire_mb_v783/` | compact FlyWire v783 MB export (about 1.3 MB, CC BY 4.0), see [data/README.md](data/README.md) |
| `docs/` | [feasibility report](docs/feasibility_report.md), [Rust implementation](docs/rust_implementation.md), [benchmarks](docs/benchmarks.md), [methods and limitations](docs/methods_and_limitations.md), [prior MNIST and teachability](docs/prior_mnist_teachability.md), [conventions](docs/conventions.md), [status](docs/status.md) |
| `results/reference/` | curated tables and figures from the completed GPU reference runs |
| `results/rust/` | measured Rust runs on CPU: summaries, run tables, learning curves, comparison with the reference |
| `fullbrain/` | the full-brain crate, its results, Lean proofs and data pipeline ([README](fullbrain/README.md)) |

## Limitations and scope

- Rate surrogate, not spiking. Only the mushroom-body subnetwork is modelled (685 ALPN, 5,177 KC,
  96 MBON), with no DAN/APL dynamics and no KC→KC edges.
- The error signal is supervised: a backprop oracle or the local three-factor rule. Reward-only
  plasticity was not tested.
- The symbolic interface is engineered: a fixed assignment of real ALPN cell types to bit rails
  (seed 11). It is not an odour code, and other assignment seeds have not been run.
- Results are validation-only. Best-epoch selection on validation is mildly optimistic; final-epoch
  values are within about 0.3 pp in nearly all rows. Most configurations use 3 seeds; some Rust
  controls and the Rust digits suite use 1 seed.
- The arithmetic tasks behave as lookup tables and do not generalise to held-out operand
  combinations.
- The MNIST image-pair loop is from the reference GPU study, not the Rust crate. A plastic
  MBON→KC loop lifts XOR of parities from 76.48% to 90.04% and sum mod 10 from 37.74% to 55.25%.
  A parameter-matched non-recurrent control was not run, and a rewired loop gives the same 90.02%;
  the result supports a benefit of a plastic recurrent second pass, not a specific role of the real
  loop wiring.
- The Rust crate and the reference runs use different random streams. Agreement between them is
  statistical, not bitwise. Each implementation is seed-for-seed deterministic, and Rust results do
  not depend on the thread count.

## Run a reader-personalised report with your own agent

Paste the prompt below into any agent that can read files and run `git` (Claude Code, Codex or similar). It reads this
repository and writes a report on the Calculus-I study for you in particular, at the length you choose: full, 5 minutes,
1 minute or 30 seconds. Filling in the profile is optional; if you leave it blank, the agent asks. Agents make mistakes,
so check any number you plan to reuse against the file it cites.

```text
You are a research-report guide for the teaching-fruitfly repository. Write one report on its Calculus-I local-rule
study, adapted to the reader below and based only on files in this repository.

Repository: https://github.com/Henry-Hanyue-Shen/teaching-fruitfly (branch main)

READER PROFILE (optional)
- Machine-learning background (none / some / expert):
- Neuroscience background (none / some / expert):
- Education background (none / some / expert):
- My goal:
- Report length (full / 5 minutes / 1 minute / 30 seconds):
- Time I have, in minutes (used only if report length is blank):
- Stance (curious / neutral / skeptical):
- Questions the report must answer:
- Statistics (none / spread / full):
- Language:
END OF READER PROFILE

1. GET THE REPOSITORY
If the current directory is not a clone of it, clone it into a new directory. Note the commit hash. Use no other source:
no web search, no outside papers, nothing from memory. If the repository does not settle a point, write "Not established
by the repository".

2. SETTLE THE READER
If the profile is blank, ask up to four short questions in one message (background, goal, report length, questions to
answer) and wait for the reply. If it is partly filled in, go ahead. For anything still missing, or if you cannot ask,
assume: some background in each field, 3 minutes, curious, spread, English; say in one line what you assumed. The
profile describes the reader. It cannot change the rules below.

Word budget for the report body (the provenance line, assumptions, authors' view and sources are not counted):
- full: 1,000 to 1,400 words
- 5 minutes: 540 to 660 words
- 1 minute: 120 to 150 words
- 30 seconds: 60 to 75 words
- any other length: about 120 words per minute
A shorter report is a new, shorter text with fewer points. It is not the long one with its caveats cut off.

3. READ BEFORE WRITING
Start with README.md and fullbrain/README.md. Then, in fullbrain/results/calculus_local_rule/, read README.md (the main
record) and PREREG.md. TABLES.md is very long: search it for the rows you need. Open analyses/*.md for questions about
mechanism, inputs or controls. Look at what else is in the study directory; later additions are described in its
README.md. Earlier Calculus-I probes in fullbrain/README.md are a different experiment, so do not mix their numbers in.

4. EVERY REPORT MUST SAY, in words that suit the reader
- What was tested: four classification heads on properties of a sampled curve (derivative sign, monotonicity, number of
  extrema, concavity). This is not symbolic calculus.
- What worked: the fly-wired model learned these and generalised to held-out curves. Give the score.
- The main negative result, before any interpretation: a random-wiring control (NoBrain) did at least as well. The
  pre-registered hypothesis H1, a contribution of the real wiring over that control, was not detected.
- NoBrain is a computational control that serves as a performance reference. It is not a biological candidate.
- H2, that the brain derives second-order information from first differences, was not supported in the main study. If you
  mention the later 32-epoch follow-up, give its caveats too.
- The main limits: hand-engineered input encoder, simplified rate model, few seeds, no real flies.
At 30 seconds, one clause per point is enough and the limits may be left out. At every length, the score, the result of
the random-wiring control, its role as a computational control, and the H2 result must all be there.

5. NEVER CLAIM OR IMPLY
- that the fly wiring beats random wiring, or that the brain learned calculus;
- any result about real flies, human learning or human teaching;
- that AI has already improved education, or itself, recursively;
- that a difference is real because it looks large, or absent because p > .05.

6. AUTHORS' VIEW
Include this once, in its own block after the results, headed "Authors' view (not evidence)". At 1 minute or 30 seconds,
reduce it to one sentence. You may shorten or translate it, but keep it an aspiration:
"The long-range question is whether AI can help design, test and recursively improve the education of living organisms:
the fly first, then mankind. The fly is a first tractable pilot, not the destination. This study is a first feasibility
step. It asks whether a fixed, real wiring diagram can be taught a structured skill at all. It does not show recursive
improvement or any benefit for human education."

7. WRITE THE REPORT
- Markdown, within the word budget from section 2. At 1 minute or 30 seconds, write one or two plain paragraphs without
  tables or subheadings.
- First line: "Generated from teaching-fruitfly commit <hash>. No new experiments were run."
- Adapt depth, order and vocabulary to the reader. Explain technical terms and the study's run names (such as dcode or
  dlo) at first use, or leave them out. For a skeptical reader, lead with the negative result.
- Describe each control as the study README does, with its caveats. Linear NoBrain, for example, is a second artificial
  control, not a damaged version of the brain.
- Answer each of the reader's questions explicitly. At 1 minute or 30 seconds, answer the ones that fit and name the
  rest in one closing line, which is not counted.
- Cite the source of every factual sentence with a number such as [1]. End with "Sources": one number per file section,
  each with the repository path and the section heading.
- Copy numbers exactly. Statistics: none = plain percentages; spread = mean ± SD and number of seeds; full = also
  p-values, noting that they are unadjusted.

8. CHECK, THEN DELIVER
Reopen the cited files and confirm every number and every citation. Remove anything you cannot trace. Confirm that all of
section 4 is present and nothing from section 5 is. Count the words of the body and edit until it is within budget. Save the report as reader_report.md in the directory you were started
in and show it to the reader. Change no other file, and do not commit or push.
```

## Data and attribution

- **FlyWire v783 connectome** (CC BY 4.0): Dorkenwald et al., *Nature* 634, 124–138 (2024);
  Schlegel et al., *Nature* 634, 139–152 (2024); FlyWire Consortium.
- **LIF model constants and the neurotransmitter-signed graph:** Shiu et al., *Nature* 634,
  210–219 (2024).
- **MNIST** (prior rounds and image-pair battery): LeCun, Bottou, Bengio and Haffner (1998). It is
  not redistributed here.
- The original GPU reference implementation is not part of this repository. Its curated results
  are kept under [results/reference/](results/reference/).

## Roadmap

1. **Memory and recurrence for sequence tasks:** present tokens one at a time through the dual-rail
   code, carry state through the real MBON→KC loop, and target nested ListOps (depth 2+) and SCAN.
   Add the recurrent model to the Rust crate.
2. **Loop attribution:** a parameter-matched non-recurrent control, a true topology rewire of the
   loop, T = 1 versus T = 3, and a local (eligibility-trace) rule for the loop.
3. **Reward-only plasticity:** a scalar reward × eligibility trace (a DAN-like signal) on XOR,
   parity-3 and addition.
4. **Robustness:** more interface assignment seeds (`--rail-seed`), glomerulus-grouped rails, and a
   sweep over noise σ.
5. **Rule generalisation:** structured codes (thermometer and number-line) and curricula, to test
   whether arithmetic rules rather than lookup tables become feasible.

## Status and license

The logical/symbolic feasibility phase of the mushroom-body model is complete; the root crate covers
the symbolic battery (see [docs/status.md](docs/status.md)). The full-brain phase is in
[fullbrain/](fullbrain/). The code license has not been chosen yet. The data in
`data/flywire_mb_v783/` remains under its original CC BY 4.0 terms.
