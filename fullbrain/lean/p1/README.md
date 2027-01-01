# P1 plasticity and heuristic-learning proofs

[P1HL.lean](P1HL.lean) contains 27 named theorems in namespace `P1HL`. The source
is preserved unchanged. The results concern explicit mathematical definitions
over exact reals:

- **Signed softplus:** positivity, strict monotonicity, strict sign preservation
  for a fixed sign in `{−1, 1}`, and exact recovery of a positive count using
  `log(exp(c) - 1)`.
- **Projected local updates:** projection into `[0, wmax]` preserves that interval
  for individual updates, trajectories, and finite folds. The initial weight
  must be in range for the trajectory and fold results. Projection permits zero,
  so its sign guarantee is weak.
- **Euler rate bounds:** `(1-a)r + af` stays in `[0, R]` when `a ∈ [0, 1]` and
  both inputs are in `[0, R]`. Trajectories and nonempty finite time means inherit
  these bounds, including time-dependent coefficients.
- **Finite-horizon scalar BPTT:** for the scalar recurrence
  `x(t+1) = (1-a)x(t) + a φ((c+p)x(t))` with parameter-independent `x(0)`, the
  tangent and constructed reverse adjoint compute the derivative of a fixed
  weighted linear sum of states `x(0), …, x(T)`. This includes `T = 0` and assumes
  the true derivative of `φ` at every visited input before `T`.
- **Fixed decoder identities:** equal features give equal outputs; changes under
  a fixed linear decoder depend on feature differences. Fixed centering cancels
  when the same linear scaling and decoder are used on both sides.

## Theorem list

Names below are prefixed by `P1HL.` in the audit, in source order:

```text
softplus_pos
softplus_strictMono
signed_softplus_positive
signed_softplus_negative
signed_softplus_same_sign
softplus_inverse_init
signed_softplus_inverse_init
projectedUpdate_mem_Icc
projectedTrajectory_mem_Icc
projected_fold_mem_Icc
projected_signed_nonnegative
rateStep_mem_Icc
rateTrajectory_mem_Icc
finite_time_mean_mem_Icc
rate_time_mean_mem_Icc
scalarState_hasDerivAt
scalarLoss_hasDerivAt_tangent
adjoint_telescope
adjoint_sum_identity
finiteAdjoint_terminal
finiteAdjoint_step
scalar_bptt_hasDerivAt
scalar_bptt_deriv
scalar_bptt_constructed_hasDerivAt
fixed_decoder_equal_features
fixed_linear_decoder_change
fixed_normalized_decoder_change
```

## Scope limits

These proofs do not verify the simulator or training implementation, sparse
indexing, connectome loading, floating-point arithmetic, rounding, overflow,
underflow, or NaN-freedom. The exact inverse identity does not certify numerical
approximations, branch thresholds, or bitwise recovery. Additional conductance
factors need their own sign assumptions.

The BPTT result is a scalar, single-parameter template with a linear state loss;
it does not certify a full vector/matrix adjoint, surrogate gradients, clipping,
softplus differentiation, input overwrites, regularization, cross-entropy, or
optimizer updates. A backward surrogate is not certified as a true derivative.
Bounded activation values and valid Euler coefficients are hypotheses, not
derived implementation properties. Projection may remove nonzero edges;
softplus has no uniform upper bound.

Biological fidelity, convergence, loss reduction, generalization, learning-rule
locality, and behavioral success are not proved. Fixed-decoder identities assume
the same decoder and calibration; they do not alone establish causal attribution
of an accuracy change to plasticity.

## Build and audit

Install Lean through elan and run these commands from this directory. The
`lean-toolchain` file selects **Lean 4.15.0**. Mathlib is pinned to
`9837ca9d65d9de6fad1ef4381750ca688774e608`; `lake-manifest.json` records the exact
Git revisions of all eight transitive dependencies. Keep the manifest unchanged;
`lake update` would resolve upstream branch and tag inputs again.

```sh
export LEAN_NUM_THREADS=4 RAYON_NUM_THREADS=8
lake exe cache get
sh build.sh
```

The first command using Lake retrieves pinned dependencies and cached artifacts
as needed. The build script uses POSIX sh and standard text utilities; `sha256sum`
is optional. Set `LAKE` to select another Lake executable if necessary.

[Audit.lean](Audit.lean) prints all 27 named theorems' axiom dependencies. The
script rejects `sorry`, `admit`, `axiom`, and `sorryAx` tokens in project Lean
files, including comments; checks complete, ordered theorem coverage; and
rejects `sorryAx`, unexpected output, and axiom dependencies other than
`propext`, `Classical.choice`, and `Quot.sound`. Build or audit failures produce
a nonzero exit status. `fixed_decoder_equal_features` uses no axioms.

The included [build.log](build.log) and [audit.log](audit.log) record a successful
fresh project build and complete audit with cached dependencies at the pinned
revisions, using a scratch configuration with local path dependencies. Local
paths have been scrubbed. The public Git configuration was syntax-checked, but
a fresh network-based dependency installation was not tested. Running the script
replaces both logs with results from the current environment.
