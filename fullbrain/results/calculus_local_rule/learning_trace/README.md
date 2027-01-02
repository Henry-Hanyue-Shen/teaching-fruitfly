# How the curriculum-trained brain learns: event-level traces

A descriptive follow-up (2027-01-02) to the `A_full_dlo` and `A_nobrain_dlo` arms of [the study](../README.md). The same
runs were repeated with an observer that records every training exposure, all plastic weights after every epoch, and
accuracy on fixed probe sets after every epoch. There are 3 full-brain seeds (0–2) and 5 NoBrain seeds (0–4), the same
seeds as the published arms. Seeds 0–1 (brain) and 0 (NoBrain) were a pilot. The measures below were fixed from that
pilot before the other seeds ran. Nothing here is a hypothesis test.

![Trajectories](trajectories.png)

## What differs

| measure | full brain (n = 3) | NoBrain (n = 5) |
|---|---:|---:|
| OOD accuracy after 1 / 2 / 3 / 4 / 8 epochs (%) | 71.5 / 75.2 / 76.6 / 84.2 / 91.5 | 78.8 / 87.7 / 90.3 / 93.3 / 94.0 |
| concavity: correct at one epoch, wrong at the next (events over 3,072 examples), mean (range) | 1,209 (1,107–1,345) | 389 (283–645) |
| the same for derivative sign | 1,076 (977–1,200) | 583 (520–677) |
| the same for number of extrema | 820 (589–1,090) | 224 (196–254) |
| the same for monotonicity | 493 (324–638) | 79 (68–87) |
| weight change ‖w − w0‖ / ‖w0‖ after 1 epoch, mean (range) | 7.8 (7.0–8.7) | 0.9 (0.90–0.96) |
| the same after 8 epochs | 9.7 (8.9–11.1) | 1.1 (1.0–1.1) |
| synapses at the upper limit after 1 epoch | 376–1,032 | 0 |

1. **The brain learns later and forgets more on the way.** On all four heads, every brain seed has more forgetting events
   than every NoBrain seed. NoBrain is within 1 pp of its final OOD accuracy after 4–5 epochs, the brain after 6.
2. **The brain's weights move about eight times as far**, relative to where they start. In both models most of that
   distance is covered in the first epoch (77–87% of the final value in the brain, 85–90% in NoBrain). In the brain,
   hundreds of synapses hit the upper limit in that epoch, and most leave it again as the step size decays.
3. **Concavity on held-out exp and softplus curves settles late in the brain.** It stays at 99% or more from epoch
   7, 4 and 6 on in brain seeds 0, 1 and 2, and from epoch 2 or earlier in all five NoBrain seeds.

## What the pilot got wrong

The first brain seed suggested that the brain's overall OOD accuracy oscillates: it lost 3.9 pp at epoch 3. The other two
brain seeds show no such drop (0.0 and 0.1 pp), and two NoBrain seeds lose 1.6 and 2.4 pp once. An oscillating overall
score is therefore **not** a consistent difference between the two.

## Limits

- **Step size is confounded with wiring.** The brain uses η = 32,000 and NoBrain η = 4,000, each chosen on selection splits.
  The weight change cannot be attributed to the connectome, and the extra forgetting may follow from it.
- The two also start from different activity levels (4% against 14% of KCs active).
- Few seeds, no tests, and sealed splits were probed every epoch for analysis only. Nothing was selected on them. The
  published final evaluations remain the results of record.
- GPU runs of the full brain are not bit-reproducible. Traced and untraced repeats of one seed differ by about 0.5–1 pp
  OOD, which is the size of two untraced repeats' difference. The NoBrain runs are bit-identical with and without tracing.
  Individual forgetting events in the brain therefore include some numerical noise.
- The curriculum is a fixed set of examples. It does not adapt to the learner.

## Files

| file | content |
|---|---|
| `epochs.csv` | one row per run and epoch: accuracy per split, held-out-family concavity, weight change, clamped synapses |
| `summary.json` | the across-seed numbers above |
| `trace_summary.py` | computes both from the raw traces |
| `teachtrace.py`, `run_t_trace.diff` | the observer and the lines it adds to [`../code/run_t.py`](../code/run_t.py) |
| `SCHEMA.md` | format of the raw traces (about 5 MB per run, not committed) |

Commands: the `A_full_dlo` and `A_nobrain_dlo` lines of [../code/COMMANDS.md](../code/COMMANDS.md) plus
`--trace --probe_sets all`.
