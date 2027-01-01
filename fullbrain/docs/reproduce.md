# Reproducing the full-brain results

All commands run from `fullbrain/`. `ffb` is `target/release/ffb`. `--threads N` caps the CPU
threads (default 12 or `RAYON_NUM_THREADS`).

## Build and test

```bash
cargo build --release                      # CPU engine + converter
cargo build --release --features cuda      # adds the CUDA engine (NVIDIA driver + libnvrtc at run time)
RUST_TEST_THREADS=1 cargo test --release   # unit/integration tests without external data
cargo fmt --check && cargo clippy --all-targets --features cuda -- -D warnings
```

Tests that need the full connectome or a GPU are skipped unless `FFB_DATA` points at
`data/derived/v783`:

```bash
FFB_DATA=data/derived/v783 FFB_MB=../data/flywire_mb_v783 \
  RUST_TEST_THREADS=1 cargo test --release --features cuda --test gpu -- --ignored --nocapture
```

## Data

```bash
sh scripts/fetch_data.sh --converter-only           # pinned public files, MD5-checked
ffb convert --raw data/raw --out data/derived/v783  # byte-identical neurons.tsv / edges.bin
```

See [DATA.md](../DATA.md) for sources, licences and checksums.

## Phase 1: structure and spiking

```bash
sh scripts/phase1.sh data/derived/v783 results/phase1 12
```

Writes structural statistics (`stats.json`), sensory → descending/motor reachability, and the
sugar-GRN → MN9 response (21 sugar GRNs at 200 Hz, 1 s, 30 trials, seed 20261231). About 35 s on 12
threads.

## Phase 1: frozen-brain symbolic battery

```bash
for v in full shuffle_deg mb_only sign_shuffle; do
  ffb battery --variant $v --backend cuda --data data/derived/v783 --mb ../data/flywire_mb_v783 --out results/battery
done
```

About 5–40 min per variant on a shared A6000; the central readout features take 4.5 GB of RAM.

## Phase 2: P1 plasticity, rule search, calculus probe

Common arguments: `A="--data data/derived/v783 --mb ../data/flywire_mb_v783 --backend cuda --out-dir runs"`
(use `--backend cpu` without a GPU; about 15× slower).

```bash
# frozen floor + trained-readout reservoir controls
ffb p1 $A --task symbolic --arm frozen --ro-epochs 100 --name symbolic_frozen_v2
ffb p1 $A --task calculus --arm frozen --ro-epochs 100 --name calculus_frozen_v2
# BPTT through the full brain (256 updates)
ffb p1 $A --task symbolic --arm bptt --init counts  --epochs 8 --lr 0.7 --bs 128
ffb p1 $A --task symbolic --arm bptt --init randmag --epochs 8 --lr 0.7 --bs 128
ffb p1 $A --task symbolic --arm bptt --init rewire  --epochs 8 --lr 0.7 --bs 128
ffb p1 $A --task calculus --arm bptt --init counts  --epochs 8 --lr 0.7 --bs 128
# equal-budget rule search, validation only (HL calls `codex exec`; --proposer-cmd replaces it)
ffb search $A --mode hl  --budget 10 --tag v1
ffb search $A --mode cma --budget 10 --tag v1
# selected rules, frozen, re-run on 4,096 stimuli x 2 epochs; sealed test; unchanged on calculus
for t in symbolic calculus; do
  ffb p1 $A --task $t --arm rule --epochs 2 --bs 128 --expr 'pre*da' --eta 1000 --name final_${t}_rule_hw_s0
  ffb p1 $A --task $t --arm rule --epochs 2 --bs 128 --expr 'pre*da' --eta 8000 --decay 0.02 --sched cos --name final_${t}_rule_hl_s0
done
# evaluate stored checkpoints (learned weights + their stored decoder) on the identical splits
ffb p1-eval $A --task symbolic --out runs/eval.json runs/ckpt/*.npz
# tables
ffb tables --runs runs > runs/TABLES.md
```

The CMA-ES-selected rule of the reference run (`--eta 523.0050781264588 --decay 3.1176790998701975e-06`):

```text
(+1.0000)*(pre*da) + (-0.0528)*(pre*us) + (+0.2562)*(pre*post*da) + (+0.0420)*(pre*post*us) + (-0.2143)*(pre*post) + (+0.1446)*(pre) + (+0.5216)*(pre*da*w/(w0+1)) + (+0.3788)*(pre*(us-post))
```

Each run writes `runs/<name>.json` (arguments, initial and final evaluation per split with
activity health, per-epoch history, weight statistics, wall time), `runs/ckpt/<name>.npz` (learned
`w`, `w0`, edge indices, fixed decoder) and `runs/logs/<name>.log`.

Wall times on a shared RTX A6000 (other jobs running): BPTT ≈ 4.5–6 min per epoch of 4,096
stimuli; a rule run ≈ 2–3 min; a search evaluation ≈ 45 s; frozen controls ≈ 5 min.
