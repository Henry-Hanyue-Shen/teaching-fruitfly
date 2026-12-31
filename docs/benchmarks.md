# Benchmarks: tasks, conditions and suites

All tasks in this battery are **deterministic functions of 8 explicitly presented binary variables**
`b0..b7`, where `b0` is the least significant bit. They are delivered through the declared symbolic
dual-rail glomerular interface (see [methods_and_limitations.md](methods_and_limitations.md)). A task
is defined entirely by its truth table, and `src/tasks.rs` is the authoritative definition. The parity
test (`tests/python_parity.rs`) checks every label against the Python reference on all 256 patterns.

**Success criterion:** *acquisition*. Validation accuracy has to rise from the declared initialization
far above the frozen and shuffled-label controls. Being better than some other model is not the
criterion.

**Data per run:** 51,200 noisy training samples and 10,240 independent noisy validation samples. Every
pattern in the task's pattern set appears equally often. Input noise is N(0, 0.15) per ALPN per sample.
All reported numbers are validation accuracy, and both the best and the final epoch are recorded.

## Task battery

Canonical names are snake_case. The legacy name is the one used in the Python reference and in
`results/python_reference/*` (the CSVs there already use the canonical names). Both forms are
accepted on the command line. `C` = number of classes.

```text
task                 legacy name    family         C  patterns description
copy_b0              copy_b0        boolean        2  All      b0
and2                 and2           boolean        2  All      b0 AND b1
or2                  or2            boolean        2  All      b0 OR b1
xor2                 xor2           boolean        2  All      b0 XOR b1
xnor2                xnor2          boolean        2  All      NOT (b0 XOR b1)
parity3              parity3        parity         2  All      parity of b0..b2
parity4              parity4        parity         2  All      parity of b0..b3
parity5              parity5        parity         2  All      parity of b0..b4
parity8              parity8        parity         2  All      parity of b0..b7
majority5            maj5           boolean        2  All      at least 3 of b0..b4
formula              formula        composition    2  All      (b0 AND b1) OR (b2 XOR b3)
mux2to1              mux            composition    2  All      b0 ? b2 : b1 (2:1 multiplexer)
random_table4        rand4          lookup         2  All      declared random 4-input truth table
random_table8        rand8          lookup         2  All      declared random 8-input truth table
decode3              decode3        symbol         8  All      binary b0..b2 -> one-of-8 symbol
add2x2               add2x2         arithmetic     7  All      (b0+2b1) + (b2+2b3), 0..6
add3x3_mod8          add3x3mod8     arithmetic     8  All      (a + b) mod 8, a = b0..b2, b = b3..b5
greater3             cmp3           relation       2  All      a > b, a = b0..b2, b = b3..b5
equal3               eq3            relation       2  All      a == b, a = b0..b2, b = b3..b5
listops1             listops1       listops        8  All      op(b0..b1) in {MAX,MIN,SUM mod 8,ABSDIFF} of a=b2..b4, b=b5..b7
listops1_max         listops1_op0   listops        8  All      MAX(a, b) only
listops1_min         listops1_op1   listops        8  All      MIN(a, b) only
listops1_sum_mod8    listops1_op2   listops        8  All      (a + b) mod 8 only
listops1_absdiff     listops1_op3   listops        8  All      |a - b| only
digits_left          d_left_digit   digits        10  Digits   identity of digit a (bits0-3)
digits_xor_parity    d_xor_parity   digits         2  Digits   odd(a) XOR odd(b)
digits_and_odd       d_and_odd      digits         2  Digits   odd(a) AND odd(b)
digits_greater       d_greater      digits         2  Digits   a > b
digits_same          d_same         digits         2  Digits   a == b
digits_sum_mod10     d_sum_mod10    digits        10  Digits   (a + b) mod 10
digits_sum           d_sum19        digits        19  Digits   a + b (19 classes)
```

Notes:
- **ListOps-style depth-1** (`listops1`) is an *adapted*, fixed-length, two-operand operator task. It
  uses the MAX, MIN and SUM-mod-8 operators from ListOps, with ABSDIFF replacing MED, and values 0–7.
  It is **not** the ListOps benchmark (nested, variable length). It is the largest piece of ListOps
  that fits one feed-forward pass over 8 binary variables.
- `random_table4` and `random_table8` are declared random truth tables: `torch.randint(0, 2, (n,))`
  with generator seed 99, embedded in `src/tasks.rs`. The 4-input table equals the first 16 entries
  of the 8-input table.
- The `digits_*` tasks use only the 100 patterns whose two nibbles are both ≤ 9. In those tasks
  a = bits 0–3 and b = bits 4–7.
- Task groups on the command line: `core` (24 tasks over all patterns), `digits` (7 tasks), `controls`
  (an 11-task subset: copy_b0, and2, xor2, parity3, parity5, parity8, majority5, random_table8,
  add3x3_mod8, equal3, listops1), and `all`.

## Conditions

Each condition changes exactly one thing relative to `plastic`:

```text
  plastic                  main condition: only KC->MBON numeric weights plastic (legacy group: main)
  frozen                   no plasticity; pre-training accuracy (frozen)
  shuffled_labels          train labels permuted, seed 777 (shuffle)
  local_rule               local three-factor rule instead of the backprop oracle (local_rule)
  linear_kc                KC f-I nonlinearity removed (linear_kc)
  alpn_kc_rewired          ALPN->KC presynaptic partners redrawn, degrees kept (pnkc_rewire)
  kc_mbon_shuffle_weights  KC->MBON counts permuted within real targets (legacy kcmbon_rewire)
  kc_mbon_rewired          KC->MBON targets redrawn, degrees + counts kept (new true topology control)
  holdout25                25% of bit patterns never seen in training (holdout25)
  single_rail              single-rail code instead of dual-rail (single_rail)
  kc_subset1000            only 1,000 random KCs keep their activity (kcsub1000)
  long200                  extended effort: 200 epochs, lr 3e-3 (long200)
```

Fixed control seeds (as in the reference): label shuffle 777, ALPN→KC rewire 4321, KC→MBON controls
1234, KC subset 77, held-out pattern split 500 + run seed, noise stream 1000 + run seed, decoder
20270000 + run seed.

## Suites (`fruitfly bench --suite NAME`)

```text
  smoke      seconds-scale end-to-end check (3 epochs, 4,096 train / 1,024 val samples) (default seeds [0])
  core       main symbolic battery, plastic + frozen, all 24 core tasks (30 epochs) (default seeds [0, 1, 2])
  controls   11-task control subset under every control condition (default seeds [0, 1, 2])
  digits     two clean symbolic digits (100 patterns) under main and control conditions (default seeds [0, 1, 2])
  long       extended-effort check for the hard tasks (200 epochs, lr 3e-3) (default seeds [0, 1, 2])
  interface  interface findings: single-rail code, KC-subset lesion (default seeds [0])
```

`--conditions a,b --tasks LIST` runs any combination of conditions and tasks. The size overrides
`--epochs --lr --n-train --n-val --sigma --seeds --batch-size --rail-seed` apply to every suite.

## Not in this battery (needs a different interface)

Real ListOps (nested, variable length), SCAN/gSCAN (sequence→sequence), and relational text reasoning
(CLUTRR, bAbI, RuleTaker) all need a token-sequence input that unfolds over time and a memory or
recurrence that carries intermediate results. RAVEN and SVRT need visual encoders. See the roadmap in
the README.

The MNIST image-pair battery and the recurrent MBON→KC loop experiments exist only in the Python
reference (`python/reference/mnist_pairs_*.py`). Their results are in `results/python_reference/`.
