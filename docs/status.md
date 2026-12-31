# Status

**Framing.** The question is whether the fixed FlyWire v783 ALPN→KC→MBON circuit can *acquire* a
logical or symbolic mapping by changing only synaptic weights. The circuit has real topology, Shiu f–I
rate units, frozen ALPN→KC, non-negative KC→MBON and a fixed, non-trainable decoder. Gains over CNNs
or other baselines are not the criterion.

## Phases

| phase | status | where |
|---|---|---|
| Prior round 0: MNIST encoding (frozen circuit, trained readout) | complete | [prior_mnist_teachability.md](prior_mnist_teachability.md) |
| Prior rounds 1–2: teachability (only KC→MBON plastic, fixed decoder; digits, parity, addition, local rule, continual learning) | complete | same |
| **Logical/symbolic feasibility** (symbolic dual-rail interface, MNIST pairs, real MBON→KC loop) | **complete (2026-12-30)** | [feasibility_report.md](feasibility_report.md) |
| Rust port of the symbolic battery (CPU) + Python parity + measured reproduction | **complete (v0.1.0)** | [rust_port.md](rust_port.md) |
| Rust port of the MNIST pair battery and the recurrent loop | not started | roadmap |

## Headline feasibility results (Python reference, validation, 3 seeds)

- With the symbolic glomerular interface (8 bits on real ALPN cell types) and only the 62,261 KC→MBON
  weights plastic, the circuit goes from chance to 100% on AND, OR, XOR, XNOR, parity-3,
  majority-5, MUX, a composed formula, a decoder, comparison, equality and small adders. It reaches
  98.6% on addition mod 8 and 90.4% on ListOps-style depth-1 (adapted; 96.0% at 200 epochs).
  Clean-digit (a+b) mod 10 reaches 98.7%.
- Boundary: parity-5 is feasible with a longer schedule (99.7%); **parity-8 is not acquired**
  (≤ 71%, underfit). Arithmetic is implemented as a lookup table and **does not generalize** to
  held-out operand combinations (15–61%).
- Essential constraint: the KC f–I nonlinearity. The specific real ALPN→KC wiring is not essential.
  The KC→MBON control in the Python runs was a weight shuffle. The Rust port adds a true,
  degree-preserving topology rewire (`kc_mbon_rewired`), and every task the real circuit acquires
  is still acquired under it. The exception is the underfit parity-5/8 end, where the real topology
  is ahead by about 10 pp (3 seeds; [rust_port.md](rust_port.md)).
- Rust reproduction (CPU, 313 runs): plastic-circuit accuracy is within 1.9 pp of Python on all
  31 tasks, and every feasibility conclusion holds.
- The local three-factor rule (no autograd) matches or beats the oracle on every task tested.
- MNIST pairs: separable compositions reach the interface ceiling. XOR, same and sum are limited
  (76/83/38%). A plastic pass through the real MBON→KC feedback loop gives 90.0/90.1/55.3%.

## Open / next

See the README roadmap. The items are loop attribution (parameter-matched control, true topology
rewire, local rule), a sequence interface for real ListOps/SCAN through the loop, reward-only
plasticity, assignment-seed robustness and rule generalisation.
