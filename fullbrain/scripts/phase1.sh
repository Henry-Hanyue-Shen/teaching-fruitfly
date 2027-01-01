#!/bin/sh
# Phase 1 structural and spiking checks on the full FlyWire v783 brain.
# Usage: sh scripts/phase1.sh <derived-data-dir> [out-dir] [threads]
set -eu
data=${1:?derived data dir (neurons.tsv, edges.bin, manifest.json)}
out=${2:-results/phase1}
threads=${3:-12}
ffb=${FFB:-target/release/ffb}
mkdir -p "$out"
"$ffb" --threads "$threads" stats --data "$data" > "$out/stats.json"
"$ffb" --threads "$threads" reach --data "$data" \
    --from super_class:sensory,super_class:sensory_ascending \
    --to super_class:descending,super_class:motor > "$out/reach_sensory_to_descending_motor.json"
# Sugar GRN -> MN9 (Shiu et al. 2024): 21 notebook sugar roots at 200 Hz, 1 s, 30 trials.
"$ffb" --threads "$threads" sim --data "$data" \
    --stim-root-ids data/sets/sugar_grn_shiu21_v783.txt --rate 200 --t-ms 1000 --trials 30 \
    --seed 20261231 --out "$out/sugar_rates_all.tsv" \
    --raster-root-ids data/sets/mn9_v783.txt --raster-out "$out/sugar_mn9_raster.tsv"
# Keep only neurons that spiked (the full table has one row per neuron).
awk -F'\t' 'NR == 1 || $4 > 0' "$out/sugar_rates_all.tsv" > "$out/sugar_active_rates.tsv"
rm -f "$out/sugar_rates_all.tsv"
mv "$out/sugar_rates_all.metadata.json" "$out/sugar_rates.metadata.json"
awk -F'\t' '
    NR > 1 && $2 == "720575940660219265" { printf "MN9 CB0701 720575940660219265: %.3f +- %.3f Hz (mean +- trial SD, 30 trials)\n", $6, $7 }
    NR > 1 && $2 == "720575940618238523" { printf "MN9 CB0701 720575940618238523: %.3f +- %.3f Hz (mean +- trial SD, 30 trials)\n", $6, $7 }
' "$out/sugar_active_rates.tsv" | tee "$out/sugar_mn9_summary.txt"
