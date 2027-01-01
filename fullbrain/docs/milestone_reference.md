# Milestone results available only from the reference implementation

The first full-brain milestone also ran MNIST and first-pass calculus encoders on the frozen brain.
These runs used the earlier GPU implementation and were **not rerun in Rust**; the numbers below are
reference values. The frozen-brain symbolic battery of the same milestone *was* rerun in Rust; see
the main [README](../README.md).

## MNIST through the frozen full brain (trained linear readout, final-epoch validation %)

Same 54k/6k split as the mushroom-body study, one readout seed.

**Old wavelet ALPN interface** (identical cached drives):

| readout | full | shuffle_deg | mb_only |
|---|---:|---:|---:|
| input (no brain, 685) | **99.12** | 99.12 | 99.12 |
| central (31,694) | 98.45 | 98.33 | 98.70 |
| KC (5,177) | 97.32 | 95.43 | 98.72 |
| random 5,177 central | 98.27 | 97.07 | 98.13 |
| DN (1,299) | 91.18 | 95.32 | silent |
| MBON (96) | 73.43 | 84.53 | 73.55 |

Through this interface MNIST is solved by the input encoding, not by the brain: the no-brain input
readout is the best row.

**Retinotopic photoreceptor interface** (raw pixels → 10,582 photoreceptors, 20k training images):
input 90.93, optic-lobe random 5,177 neurons 85.00, visual projection neurons 15.45, central and DN
10.00 (silent). The spiking GPU LIF agrees (central and DN silent on all 3,000 test images). Likely
causes: photoreceptors are histaminergic, but the Shiu convention labels them excitatory; the lamina
is incomplete; and there is no temporal (motion) drive. Raising the gain tips the central brain into
input-independent runaway activity.

## First-pass calculus encoders (frozen brain, central readout, 3 seeds)

These runs used an unsettled 100 ms window and are provisional:
- in-distribution: derivative sign 91.6%, monotonicity 96.8%, number of extrema 94.3%, concavity 92.1%;
- held-out families: concavity 46.2% (random features 53.1%);
- held-out parameters: 40–66%; held-out compositions: 51–56%.

A width-matched random sparse expansion matched or beat the brain on nearly every cell. Integral and
finite-difference slope are linear functionals of the sampled input (exact linear decoders reach
100%). Continuity from finite samples has a provable encoding collision. The settled Phase-2
calculus probe, rerun in Rust, supersedes these numbers.

## No-brain P1 analog (calculus, 3 seeds)

A random sparse KC-like expansion feeding the same trainable non-negative 96 × 5,177 layer and the
same fixed-decoder protocol:

| control | val | iid | family | parameter | composition |
|---|---:|---:|---:|---:|---:|
| Adam | 45.7 | 45.9 | 39.4 | 45.4 | 36.6 |
| local rule | 75.3 | 72.1 | 56.3 | 61.7 | 55.7 |

Here too the local rule beats Adam, as it does inside the full brain.
