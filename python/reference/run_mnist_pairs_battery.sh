#!/bin/bash
set -x
cd "$(dirname "$0")/../.." && mkdir -p work/python_reference/results
PY="python python/reference/mnist_pairs_battery.py"
export OMP_NUM_THREADS=8
$PY --group main --pairs U --seeds 0,1,2
$PY --group main --pairs B --tasks same,left_digit --seeds 0,1,2
$PY --group frozen --pairs U --seeds 0 --frozen
$PY --group frozen --pairs B --tasks same --seeds 0 --frozen
$PY --group shuffle --pairs U --tasks xor_parity,and_odd,greater,sum_mod10 --seeds 0,1,2 --labels shuffle
$PY --group shuffle --pairs B --tasks same --seeds 0,1,2 --labels shuffle
$PY --group kcmbon_rewire --pairs U --tasks left_digit,xor_parity,and_odd,greater,sum_mod10 --seeds 0,1,2 --rewire
$PY --group kcmbon_rewire --pairs B --tasks same --seeds 0,1,2 --rewire
$PY --group local_rule --pairs U --tasks left_digit,xor_parity,and_odd,greater,sum_mod10 --seeds 0,1,2 --rule local
$PY --group long200 --pairs U --tasks xor_parity,sum_mod10 --seeds 0,1,2 --epochs 200 --lr 3e-3
$PY --group long200 --pairs B --tasks same --seeds 0,1,2 --epochs 200 --lr 3e-3
