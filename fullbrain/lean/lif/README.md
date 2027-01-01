# LIF primitive proofs

[FullBrain.lean](FullBrain.lean) contains 24 named theorems in namespace
`FullBrain`. The source is preserved unchanged. These are mathematical results
about the definitions in this file, not a verified refinement of the simulator.

The four obligations are:

- **T1 — refractory bound:** excluding spikes for the next `k` steps bounds the
  spike count in any `T`-step window by `(T + k) / (k + 1)`, using natural division.
- **T2 — delay rings:** an initially empty ring delivers each write token exactly
  when due, including startup and wraparound. Writing before reading requires
  `d < L`; reading and clearing before writing permits `0 < d ≤ L`. Payload
  results hold for any additive commutative monoid. Specializations cover 18
  slots, an 18-step delay in 18 slots with reading first, and an 18-step delay
  in 19 slots with writing first.
- **T3 — free LIF evolution:** exponential current and membrane-voltage formulas
  have the prescribed initial values and solve the coupled linear differential
  equations for positive, distinct time constants. The flow also satisfies a
  restart identity.
- **T4 — scalar boundedness:** if `0 ≤ a < 1`, `0 ≤ U`, and
  `|x(t+1)| ≤ a |x(t)| + U`, then `|x(t)| ≤ max(|x(0)|, U/(1-a))` at every step.
  A bounded additive input supplies this hypothesis for an affine recurrence.

## Theorem list

Names below are prefixed by `FullBrain.` in the audit, in source order:

```text
ceiling_steps_le_iff
refractory_rate_bound
eq_of_mod_eq_of_close
ringState_invariant
delivered_iff_due
delivered_iff_write_time
readTokens_correct
readPayload_correct
ring18_correct
ringReadFirst_invariant
readFirst_delivered_iff_due
readFirstTokens_correct
readFirstPayload_correct
ring18_full_delay_correct
ring19_delay18_correct
decay_hasDerivAt
synapticCurrent_hasDerivAt
membraneVoltage_hasDerivAt
lif_initial_values
lif_closed_form_solves_ivp
decay_add
lif_flow_restart
bounded_recurrence
bounded_driven_recurrence
```

## Scope limits

The proofs do not establish whole-program correctness, floating-point accuracy,
absence of overflow or NaNs, connectome-loading correctness, or biological
fidelity. Ring delivery does not model subsequent refractory gating. The ODE
result excludes equal time constants, threshold/reset events, and the frozen
refractory branch; a separate uniqueness theorem is not proved. The scalar bound
assumes a uniform input bound and does not establish it for a recurrent network.
Learning, behavioral performance, and empirical results require separate evidence.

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

[Audit.lean](Audit.lean) prints the axiom dependencies of all 24 named theorems
and checks six boundary examples. The script rejects `sorry`, `admit`, `axiom`,
and `sorryAx` tokens in project Lean files, including comments; checks complete,
ordered theorem coverage; and rejects `sorryAx`, unexpected output, and axiom
dependencies other than `propext`, `Classical.choice`, and `Quot.sound`.
Build or audit failures produce a nonzero exit status.

The included [build.log](build.log) and [audit.log](audit.log) record a successful
fresh project build and complete audit with cached dependencies at the pinned
revisions, using a scratch configuration with local path dependencies. Local
paths have been scrubbed. The public Git configuration was syntax-checked, but
a fresh network-based dependency installation was not tested. Running the script
replaces both logs with results from the current environment.
