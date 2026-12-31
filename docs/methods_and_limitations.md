# Methods and limitations

## Circuit

```
ALPN drive x ∈ [0,1]^685
  └─ frozen ALPN→KC: g_kc = 0.15 · W_pn·x          (27,848 real FlyWire v783 edges, signed synapse counts)
       └─ KC rate  h = f(g_kc)                     (5,177 KCs; Shiu LIF f–I, frozen)
            └─ PLASTIC KC→MBON: g_mbon = M·h       (62,261 real edges; mask fixed, M ≥ 0)
                 └─ MBON rate r = f(g_mbon)        (96 MBONs)
                      └─ z = (r − μ)/s             (frozen, from initial train-split rates)
                           └─ logits = z·R         (R: FIXED Gaussian 96×C, never trained)
```

- **f–I curve (Shiu et al. 2024 LIF, steady-state rate surrogate, not spiking):**
  `f(g) = 1000 / (t_rfc + τ_m · ln(g/(g−θ)))` Hz for `g > θ`, and 0 otherwise, with θ = 7 mV,
  τ_m = 20 ms and t_rfc = 2.2 ms. A numerical floor of `θ + 0.02` applies inside the log.
- **Initialisation:** `M0` = real synapse count × W_SYN·τ_syn/1000 = count × 0.001375.
- **Standardisation:** μ is the mean and `s = max(sd, max(median(sd), 1e-3))` (population sd, lower
  median). Both are computed once from the initial MBON rates on the training set. About 44 of the 96
  MBONs are silent at initialisation, and the floor keeps them finite.
- **Decoder calibration:** `R ← R / std(z·R)`, computed at init over the first 4,096 training samples.
  This is a fixed temperature and is never trained.
- **Only M is optimised.** After every step M is re-masked to the real edge set and clamped at ≥ 0.

## Plasticity rules

- **Oracle (`adamw`):** the exact gradient of the mean cross-entropy, then AdamW (lr 1e-3, wd 1e-4,
  β = 0.9/0.999, ε = 1e-8) with a per-step cosine schedule, batch 512, 30 epochs (200 epochs and
  lr 3e-3 for `long200`). With one plastic layer the gradient has a closed form:
  `∂L/∂M[m,k] = Σ_b (Σ_c (p_bc − y_bc)·R[m,c]) / s_m · f′(g_bm) · h_bk / B`. The Rust crate computes it
  directly, using an analytic gradient. A finite-difference unit test checks it, and the parity test
  compares it against the reference gradient.
- **Local three-factor rule (`local`):** `ΔM ∝ h_k (presynaptic KC rate) × f′(g_m) (local
  postsynaptic derivative) × e_m (class error broadcast through the frozen decoder)`. A per-synapse
  momentum + RMS normaliser is applied, with constant lr and no weight decay. With one
  plastic layer, this update direction is the gradient. It differs from the oracle only in the
  optimiser (no cosine, no decay) and in the f′ floor convention. It is local because every factor
  is available at the synapse; its error signal is supervised, not an identified dopamine circuit.

## Interface S: symbolic glomerular dual-rail code

- The 182 real ALPN cell types (for example `DA1_lPN`) are placed in a declared shuffled order
  (seed 11; `data/flywire_mb_v783/alpn_type_order_seed11.csv`). Each type is then assigned *whole*
  to the rail with the fewest ALPNs so far. With 16 rails (8 bits × {bit=1, bit=0}) this gives about
  43 ALPNs per rail.
- Drive: 0.9 on the active rail, 0.1 on the inactive rail, plus N(0, 0.15) noise, clamped to [0, 1].
  Every pattern has the same total drive, and about 24% of KCs are active.
- **Why dual-rail:** with the single-rail code, the all-zeros pattern silences every KC. The bias-free
  circuit then always emits one fixed default answer, which caps AND/OR/XOR at 254/256. This is the
  `single_rail` condition.
- Varying the assignment: `--rail-seed N` replaces the declared order with a ChaCha8 shuffle (seed N)
  of the sorted cell-type ids. This option exists for assignment-robustness runs, which have not been
  done yet.

## Controls

| condition | what changes | what it tests |
|---|---|---|
| `frozen` | no update | whether the initial circuit already solves the task (it does not; it sits at chance) |
| `shuffled_labels` | train labels permuted | memorisation versus structure |
| `linear_kc` | KC rate = 5·max(0, g) | whether the KC threshold nonlinearity is essential (it is) |
| `alpn_kc_rewired` | each KC keeps its in-degree and weights; presynaptic ALPNs redrawn | whether the real glomerulus→KC structure matters |
| `kc_mbon_shuffle_weights` | counts permuted **within each KC's real targets** (legacy "kcmbon_rewire") | initial weight assignment only; topology unchanged |
| `kc_mbon_rewired` | each KC keeps its out-degree and counts; targets redrawn from all 96 MBONs (**true topology rewire**) | whether the real KC→MBON topology matters |
| `holdout25` | 25% of *patterns* never seen in training | rule generalisation versus lookup |
| `kc_subset1000` | only 1,000 random KCs keep their activity (weights not rescaled) | KC population size (a lesion, not a smaller circuit) |

**Erratum.** The reference control reported as "KC→MBON rewired" is the weight shuffle, which leaves
the topology unchanged. The "rewired MBON→KC loop" in the image-pair loop study uses the same
operation. Details are in
[feasibility_report.md](feasibility_report.md#erratum-found-while-porting-2026-12-30).

## Rust crate versus reference runs: what is and is not identical

| item | status |
|---|---|
| connectome matrices | **bit-identical** to the matrices used by the reference runs (CSV export versus reference npz) |
| rail assignment, task labels, rand tables | **identical** (parity test) |
| forward pass, standardisation, calibration, loss, gradient, 3 AdamW and 3 local steps | **match to float32 tolerance** on a 16-pattern fixture (parity test) |
| random streams (noise, minibatch order, decoder draw, control permutations) | **different** (ChaCha8 in the Rust crate; the reference stream is not reproduced); runs are seed-for-seed reproducible *within* each implementation but not across them |
| cosine schedule | closed form (Rust) versus the reference recursive form; equal to about 1e-7 |
| hardware | Rust runs on the CPU (rayon, f32); the reference runs used CUDA GPUs |
| MNIST pairs and the recurrent MBON→KC / MBON→MBON loop | **outside the Rust crate** (curated results in `results/reference/`) |

So Rust-versus-reference agreement on the full battery is *statistical*: the same means within
seed-to-seed spread, not bitwise. Measured comparisons are in
[rust_implementation.md](rust_implementation.md).

## Limitations

- Rate surrogate, not spiking. Only the MB subnetwork is modelled (685 ALPN, 5,177 KC, 96 MBON). There
  are no DAN or APL dynamics, no KC→KC edges, and no MBON feedback in the Rust port.
- Supervised error signal only; reward-only learning has not been tested.
- The symbolic interface is engineered: an arbitrary but fixed assignment of real ALPN cell types to
  bit rails. It is not an odour code, and only assignment seed 11 has been run.
- Validation only. Selecting the best epoch on validation is mildly optimistic, but final-epoch values
  are within about 0.3 pp in nearly every row. Most configurations have 3 seeds; some controls have 1.
- Implementing a truth table is not the same as acquiring a rule. Held-out-pattern generalisation fails
  for the arithmetic tables.
- The image-pair loop results have no parameter-matched non-recurrent control and no true topology
  rewire.
