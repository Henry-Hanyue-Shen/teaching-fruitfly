# Status

The logical/symbolic feasibility study is complete, and its symbolic battery is implemented and
re-run in Rust on CPU. The circuit is the fixed FlyWire v783 ALPN→KC→MBON mushroom body: real
topology, Shiu f–I rate units, frozen ALPN→KC, the real 62,261-edge KC→MBON mask, non-negative
KC→MBON weights and a fixed Gaussian decoder. Training changes only those KC→MBON weights.

## Phases

| phase | status | where |
|---|---|---|
| MNIST encoding (frozen circuit, trained readout) | complete | [prior_mnist_teachability.md](prior_mnist_teachability.md) |
| Teachability rounds (only KC→MBON plastic, fixed decoder; digits, parity, addition, local rule, continual learning) | complete | same |
| Logical/symbolic feasibility (symbolic dual-rail interface, MNIST pairs, MBON→KC loop) | complete (2026-12-30) | [feasibility_report.md](feasibility_report.md) |
| Rust implementation of the symbolic battery, reference parity and measured reproduction | complete (v0.1.0) | [rust_implementation.md](rust_implementation.md) |
| Rust implementation of the MNIST pair battery and the recurrent loop | not started | roadmap |
| Full brain: Calculus-I with a local rule, fixed decoder and wiring controls (pre-registered, 2–5 seeds) | complete (2027-01-01) | [fullbrain/results/calculus_local_rule/](../fullbrain/results/calculus_local_rule/README.md) |

## Headline results (reference GPU runs, validation, 3 seeds)

- With the symbolic glomerular interface (8 bits on real ALPN cell types) and only the 62,261
  KC→MBON weights plastic, the circuit goes from initialisation to 100% on AND, OR, XOR, XNOR,
  parity-3, majority-5, MUX, a composed formula, a decoder, comparison, equality and small adders.
  It reaches 98.57% on addition mod 8, 90.37% on ListOps-style depth-1 (96.02% at 200 epochs) and
  98.71% on clean-digit (a+b) mod 10.
- Boundary: parity-5 reaches 79.59% at 30 epochs and 99.68% at 200. Parity-8 is not acquired
  (58.45% at 30 epochs, 70.96% at 200). Arithmetic is implemented as a lookup table and does not
  generalise to held-out operand combinations (15.40% on held-out digit pairs for (a+b) mod 10).
- Essential constraint: the KC f–I nonlinearity. The specific real ALPN→KC wiring is not essential.
- The reference "KC→MBON rewired" control was a weight shuffle. The Rust crate adds a true,
  degree-preserving topology rewire (`kc_mbon_rewired`), and every task the real circuit acquires is
  still acquired under it. At the underfit parity end the real topology is ahead by about 10 pp
  (parity-5 77.72% vs 67.55% rewired; 3 seeds; [rust_implementation.md](rust_implementation.md)).
- Rust reproduction (CPU, 313 runs): on all 31 plastic-condition tasks accuracy is within 1.87 pp of
  the reference runs; over the 169 shared groups the median |Δ| is 0.27 pp and 139/169 are within
  2 pp.
- The local three-factor rule matches or beats the oracle on every task tested. Its error signal is
  supervised.
- MNIST pairs: separable compositions reach the interface ceiling. XOR, same/different and sum mod
  10 reach 76.48% / 83.44% / 37.74%. A plastic pass through the real MBON→KC feedback loop gives
  90.04% / 90.10% / 55.25%.

## Open / next

The README roadmap lists the next steps: loop attribution (parameter-matched control, true topology
rewire, local rule), a sequence interface for ListOps/SCAN through the loop, reward-only plasticity,
assignment-seed robustness and rule generalisation.
