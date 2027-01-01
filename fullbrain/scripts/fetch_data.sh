#!/bin/sh
# Fetch pinned public inputs; existing files with matching MD5s are reused.
set -eu

raw_dir=data/raw
converter_only=false
verify_only=false
head_only=false

usage() {
    printf '%s\n' 'Usage: sh scripts/fetch_data.sh [--raw DIR] [--converter-only] [--verify-only | --head-only]'
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --raw)
            [ "$#" -ge 2 ] || { usage >&2; exit 2; }
            raw_dir=$2
            shift 2
            ;;
        --converter-only) converter_only=true; shift ;;
        --verify-only) verify_only=true; shift ;;
        --head-only) head_only=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done

if [ "$verify_only" = true ] && [ "$head_only" = true ]; then
    usage >&2
    exit 2
fi

command -v md5sum >/dev/null 2>&1 || { printf '%s\n' 'md5sum is required' >&2; exit 1; }
if [ "$verify_only" = false ]; then
    command -v curl >/dev/null 2>&1 || { printf '%s\n' 'curl is required' >&2; exit 1; }
fi

shiu=https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960
annotations=https://raw.githubusercontent.com/flyconnectome/flywire_annotations/a83b2776d60d5764cef36b927f5f9679c16c47a2
zenodo=https://zenodo.org/records/10676866/files
temporary=
cleanup() {
    if [ -n "$temporary" ]; then rm -f "$temporary"; fi
}
trap cleanup 0
trap 'exit 1' 1 2 3 15

valid_md5() {
    [ -f "$2" ] && printf '%s  %s\n' "$1" "$2" | md5sum --check --status
}

fetch() {
    relative=$1
    expected=$2
    url=$3
    destination=$raw_dir/$relative
    if [ "$head_only" = true ]; then
        printf '%s\n' "$url"
        curl -fsSI -L --retry 5 --retry-delay 20 --connect-timeout 30 --max-time 120 \
            --user-agent 'Mozilla/5.0 fruitfly-fullbrain-data' "$url"
        return
    fi
    if valid_md5 "$expected" "$destination"; then
        printf 'OK %s\n' "$relative"
        return
    fi
    if [ "$verify_only" = true ]; then
        printf 'Missing file or MD5 mismatch: %s\n' "$destination" >&2
        exit 1
    fi
    mkdir -p "$(dirname "$destination")"
    candidate=$destination.part.$$
    # Refuse an existing temporary path, including a dangling symlink.
    (umask 077; set -C; : > "$candidate") || exit 1
    temporary=$candidate
    printf 'Downloading %s\n' "$relative"
    curl -fSL --retry 5 --retry-delay 20 --connect-timeout 30 \
        --user-agent 'Mozilla/5.0 fruitfly-fullbrain-data' --output "$temporary" "$url"
    if ! valid_md5 "$expected" "$temporary"; then
        printf 'MD5 mismatch after download: %s\n' "$relative" >&2
        exit 1
    fi
    mv -f "$temporary" "$destination"
    temporary=
    printf 'OK %s\n' "$relative"
}

fetch shiu_model/Completeness_783.csv 031a4b6eac490bda17c75b65ccaa7906 "$shiu/Completeness_783.csv"
fetch shiu_model/Connectivity_783.parquet 3d802fd542b5d18570ba1ba0bb0abed9 "$shiu/Connectivity_783.parquet"
fetch flywire_annotations/Supplemental_file1_neuron_annotations.tsv fd4fcb205256ca2f80a2eca3a0cc5d87 "$annotations/supplemental_files/Supplemental_file1_neuron_annotations.tsv"

# Preserve the source descriptions and the actual Shiu code license.
# The annotation repository has no LICENSE file at this pinned revision.
fetch shiu_model/Readme.md b76339c51a2e8304697f1a5ba8230916 "$shiu/Readme.md"
fetch shiu_model/LICENSE 959aa3913893f52ba054a529f43081b4 "$shiu/LICENSE"
fetch flywire_annotations/README.md 8e553c7b745c249610ffa1f519e34789 "$annotations/supplemental_files/README.md"
fetch flywire_annotations/repository_README.md 40c339a28eb101ffa6b4dede36d2295a "$annotations/README.md"

if [ "$converter_only" = false ]; then
    fetch zenodo_10676866/proofread_root_ids_783.npy e0e6c19732fd8c7a4e39a2d170105421 "$zenodo/proofread_root_ids_783.npy"
    fetch zenodo_10676866/per_neuron_neuropil_count_pre_783.feather 90fcdb42c1ba05ed92820840fa1e6ba0 "$zenodo/per_neuron_neuropil_count_pre_783.feather"
    fetch zenodo_10676866/proofread_connections_783.feather f48f972d262323a102aed49af1396b8a "$zenodo/proofread_connections_783.feather"
fi
