#!/bin/bash
# Legacy job runner used for the Python reference batteries.
# usage (from the repo root): python/reference/run_job_queue.sh JOBFILE GPU CONCURRENCY LOGPREFIX
# Each line of JOBFILE is one command; per-line logs go to work/python_reference/logs/.
set -e
cd "$(dirname "$0")/../.."
mkdir -p work/python_reference/logs work/python_reference/results
export OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$2
nl -ba "$1" | xargs -P "$3" -L 1 bash -c 'n=$0; "$@" > work/python_reference/logs/'"$4"'_$n.log 2>&1'
echo ALLDONE
