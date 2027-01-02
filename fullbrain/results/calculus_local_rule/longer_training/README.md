# Does four times longer training close the gap to random wiring?

**No, not detectably.** A pre-registered follow-up (2027-01-02) to the curriculum arms of [the study](../README.md). Training
ran for 32 epochs, where the published arms had 8, with the cosine schedule stretched to match and nothing else changed.
The rules in [PREREG.md](PREREG.md) were written before these runs. All 22 registered runs are reported.

| arm | epochs | n | valood | family | parameter | composition | **OOD** | concavity OOD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full brain, `dcode` | 8 | 3 | 89.4 | 93.3 | 96.1 | 84.4 | 91.2 ± 1.3 | 85.8 ± 1.4 |
| full brain, `dcode` | 32 | 3 | 91.5 | 93.9 | 96.7 | 86.3 | **92.3 ± 0.5** | 87.1 ± 1.0 |
| NoBrain, `dcode` | 8 | 5 | 92.4 | 94.1 | 98.9 | 89.1 | 94.0 ± 0.5 | 88.7 ± 0.4 |
| NoBrain, `dcode` | 32 | 5 | 93.2 | 94.7 | 99.0 | 91.7 | **95.1 ± 0.5** | 90.5 ± 0.8 |
| full brain, `d1code` | 8 | 4 | 89.6 | 89.2 | 93.4 | 84.7 | 89.1 ± 0.4 | 74.7 ± 2.8 |
| full brain, `d1code` | 32 | 4 | 90.6 | 91.0 | 95.5 | 86.9 | **91.1 ± 0.8** | 79.1 ± 2.8 |
| NoBrain, `d1code` | 8 | 5 | 92.9 | 92.8 | 98.4 | 89.4 | 93.5 ± 0.3 | 84.2 ± 0.7 |
| NoBrain, `d1code` | 32 | 5 | 93.2 | 93.5 | 99.0 | 91.2 | **94.6 ± 0.1** | 85.9 ± 0.2 |
| linear NoBrain, `d1code` | 8 | 3 | 79.0 | 71.0 | 80.0 | 70.6 | 73.9 ± 7.6 | 68.7 ± 8.7 |
| linear NoBrain, `d1code` | 32 | 5 | 77.9 | 71.9 | 79.2 | 70.9 | 74.0 ± 4.4 | 69.2 ± 5.7 |

Values are % of sealed-test items, mean ± SD over seeds, all arms with the `dlo` curriculum. The published tables round the
8-epoch NoBrain `dcode` mean (94.05) to 94.1.

## Registered decisions

| comparison (OOD unless stated) | difference (pp) | 95% CI | p |
|---|---:|---:|---:|
| `dcode`: brain − NoBrain, 8 epochs | −2.8 | [−5.8, +0.2] | .058 |
| `dcode`: brain − NoBrain, 32 epochs | −2.8 | [−3.8, −1.8] | .001 |
| `dcode`: change in the gap | 0.0 | [−2.7, +2.7] | .98 |
| `d1code`: brain − NoBrain, 8 epochs | −4.4 | [−5.0, −3.9] | 2e-6 |
| `d1code`: brain − NoBrain, 32 epochs | −3.5 | [−4.8, −2.1] | .003 |
| `d1code`: change in the gap | +1.0 | [−0.3, +2.2] | .10 |
| `d1code`: brain − linear NoBrain, concavity, 32 epochs | +9.9 | [+2.8, +17.0] | .014 |
| `d1code`: brain − NoBrain, concavity, 32 epochs | −6.8 | [−11.3, −2.4] | .017 |

- **Gap to NoBrain: "not shown to narrow" with either encoder.** The brain gains 1.1 pp (`dcode`, p = .30) and 2.0 pp
  (`d1code`, p = .011) from longer training, and NoBrain gains 1.1 and 1.0 pp. The intervals still allow the gap to have
  shrunk or grown by up to about 2–3 pp, so this is not proof that it is constant. At 32 epochs NoBrain is ahead with both
  encoders.
- **Concavity against the linear control: the registered condition is met, narrowly.** With first differences only, the brain
  reaches 79.1 ± 2.8 on concavity and the linear control 69.2 ± 5.7. This passes the rule registered here (p < .05) and the
  main study's stricter one (a difference above 2 pooled SD: 9.9 against 9.4). Read it with care:
  - NoBrain scores higher still (85.9 ± 0.2). A nonlinear expansion helps on this head, and nothing here makes that
    specific to the fly's wiring.
  - One linear seed (79.3) lies within the brain's range (75.0–81.0). With linear seeds 0–2 alone, the seeds of the
    8-epoch arm, the same test gives p = .19.
  - It is one of several unadjusted tests. The main study's 8-epoch verdict, "not supported", stands for that protocol.

## Limits

- One longer duration was run, with the learning rates chosen for 8 epochs. A longer schedule with a retuned or warmed-up
  learning rate could behave differently.
- 3–5 seeds per arm, and p-values are unadjusted.
- The sealed splits had already been scored once for the 8-epoch arms. No choice here used them.
- Every limit of the main study applies, including that NoBrain is not a wiring-only ablation.

## Files

`runs/` has one JSON per run. `analyze_long.py` recomputes both tables and [RESULTS.json](RESULTS.json):

```bash
python3 analyze_long.py --runs8 ../runs --runs32 runs
```

Commands are the `*_dlo` lines of [../code/COMMANDS.md](../code/COMMANDS.md) with `--epochs 32 --eval_every 4`, and seeds
0–4 for the linear control. Checkpoints are not committed.
