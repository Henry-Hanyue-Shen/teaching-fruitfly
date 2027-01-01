# Full-brain FlyWire v783 data

The Rust converter rebuilds `data/derived/v783/neurons.tsv`, `edges.bin`, and `manifest.json` from three pinned public inputs. The released graph contains 138,639 neurons, 15,091,983 directed pairs, and 54,492,922 synaptic contacts. Raw downloads and generated binary data are not committed (`data/raw/` and `data/derived/` are git-ignored).

## Sources and versions

- **FlyWire connectivity:** [Zenodo record 10676866, version 783.0](https://zenodo.org/records/10676866), DOI [10.5281/zenodo.10676866](https://doi.org/10.5281/zenodo.10676866). The record supplies the independent proofread connectivity, proofread root IDs, and presynaptic neuropil totals used for provenance and structural audits. Its data license is **CC BY 4.0**.
- **Shiu indexed connectivity:** [philshiu/Drosophila_brain_model, commit `91bdd1e7dcf193f3e7ca5a8933497fcef63b7960`](https://github.com/philshiu/Drosophila_brain_model/tree/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960). `Completeness_783.csv` defines the neuron index order; `Connectivity_783.parquet` supplies indices, root IDs, synapse counts, and signs. The repository's [code license is MIT](https://github.com/philshiu/Drosophila_brain_model/blob/91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/LICENSE); this does not replace the upstream FlyWire data license. The 100,804,642-byte Parquet file is a normal Git blob at this revision, not a Git LFS pointer, and the pinned `raw.githubusercontent.com` URL serves the full file.
- **Annotations:** [flyconnectome/flywire_annotations, commit `a83b2776d60d5764cef36b927f5f9679c16c47a2`](https://github.com/flyconnectome/flywire_annotations/tree/a83b2776d60d5764cef36b927f5f9679c16c47a2), specifically `supplemental_files/Supplemental_file1_neuron_annotations.tsv`. The pinned [repository README](https://github.com/flyconnectome/flywire_annotations/blob/a83b2776d60d5764cef36b927f5f9679c16c47a2/README.md) describes updates through **v3.2.0 (2026)**; it identifies **v2.1.0** as the annotation version used in the 2024 Schlegel and Dorkenwald papers. The pinned TSV is therefore not an unchanged 2024 annotation snapshot. **The pinned annotation repository has no LICENSE, LICENCE, or COPYING file.** No repository-level license grant for these annotations is asserted here. The source papers' licenses are separate. The fetch script preserves both the supplemental README and repository README, and does not download a nonexistent annotation LICENSE.

The download script uses full commit hashes for GitHub inputs and immutable Zenodo record-file paths. All ten URLs returned HTTP 200 to HEAD requests during validation. Direct Zenodo file paths are used without `?download=1`; requests with that query returned HTTP 429 during validation.

## Rebuild

Run from the `fullbrain/` directory with stable Rust, POSIX `sh`, `curl`, and `md5sum` available:

```sh
sh scripts/fetch_data.sh
cargo run --release -- convert --raw data/raw --out data/derived/v783
```

The default fetch includes the independent Zenodo audit inputs, including the 852 MB proofread connectivity table. To fetch only the converter inputs and their source documentation:

```sh
sh scripts/fetch_data.sh --converter-only
```

An alternate raw directory can be supplied with `--raw DIR`. Existing files with matching MD5s are reused. Downloads are checked before replacing their destination files. To check existing downloads without changing them, or to check URL availability without downloading file bodies:

```sh
sh scripts/fetch_data.sh --verify-only
sh scripts/fetch_data.sh --head-only
```

Add `--converter-only` to either check to omit the Zenodo audit files. The `convert` Cargo feature is enabled by default; `--no-default-features` excludes Parquet, CSV conversion, and the `convert` subcommand. Conversion runs on one CPU thread.

Verify the rebuilt artifacts:

```sh
printf '%s\n' \
  'c7f130767a7458ad21b6a4998fce6c8a  data/derived/v783/neurons.tsv' \
  '50b4d87f66576c02f6c929c5d75c8ca5  data/derived/v783/edges.bin' | md5sum -c -
```

## Input checksums

Paths below are relative to `data/raw/`. These MD5s are fixed download-integrity checks.

| File | Bytes | MD5 |
| --- | ---: | --- |
| `shiu_model/Completeness_783.csv` | 3,327,347 | `031a4b6eac490bda17c75b65ccaa7906` |
| `shiu_model/Connectivity_783.parquet` | 100,804,642 | `3d802fd542b5d18570ba1ba0bb0abed9` |
| `flywire_annotations/Supplemental_file1_neuron_annotations.tsv` | 31,720,298 | `fd4fcb205256ca2f80a2eca3a0cc5d87` |
| `shiu_model/Readme.md` | 3,617 | `b76339c51a2e8304697f1a5ba8230916` |
| `shiu_model/LICENSE` | 1,085 | `959aa3913893f52ba054a529f43081b4` |
| `flywire_annotations/README.md` (upstream supplemental README) | 7,525 | `8e553c7b745c249610ffa1f519e34789` |
| `flywire_annotations/repository_README.md` (upstream root README) | 18,770 | `40c339a28eb101ffa6b4dede36d2295a` |
| `zenodo_10676866/proofread_root_ids_783.npy` | 1,114,168 | `e0e6c19732fd8c7a4e39a2d170105421` |
| `zenodo_10676866/per_neuron_neuropil_count_pre_783.feather` | 16,853,770 | `90fcdb42c1ba05ed92820840fa1e6ba0` |
| `zenodo_10676866/proofread_connections_783.feather` | 852,022,274 | `f48f972d262323a102aed49af1396b8a` |

## Conversion contract

Indices follow completeness-file row order, even when root IDs are unsorted. Each edge's indices are checked against its root IDs, its sign must be +1 or −1, and all edges from a presynaptic neuron must have the same sign. Signs come directly from the Shiu table; annotations do not override them. Edges are stably sorted by `(pre, post)` without merging duplicate pairs or imposing a synapse threshold. Neurons with no outgoing edges have no inferred sign.

Annotations are joined by root ID, retaining the first occurrence of each annotation root and preserving the completeness row order. Missing annotations and recognized missing values become empty TSV fields. The columns are exactly:

```text
idx root_id super_class cell_class cell_sub_class cell_type side flow nerve top_nt top_nt_conf pos_x pos_y pos_z in_shiu
```

The actual delimiter is a tab; rows end in LF. Fields are quoted when needed. Numeric annotation columns use shortest round-trip float formatting, including decimal ties rounded to even and `.0` on integer-valued floats. `in_shiu` is 1 for every row. The byte-identical TSV contains 138,625 neurons with a nonmissing `super_class` and 14 without one.

`edges.bin` starts with the eight ASCII bytes `FFEDGE01`, followed by the neuron count and edge count as little-endian `u64`. Each 16-byte record contains little-endian `pre: u32`, `post: u32`, `count: u32`, and `sign: i32`. Its total size is 241,471,752 bytes. The manifest records the source strings, graph counts, class counts, inhibitory statistics, output MD5s, and elapsed seconds. No `edges.npz` is generated or listed in its checksums. Timing is measured anew on each conversion.

## References

- Schlegel et al. (2024), “Whole-brain annotation and multi-connectome cell typing of Drosophila,” *Nature*. [doi:10.1038/s41586-024-07686-5](https://doi.org/10.1038/s41586-024-07686-5).
- Dorkenwald et al. (2024), “Neuronal wiring diagram of an adult brain,” *Nature*. [doi:10.1038/s41586-024-07558-y](https://doi.org/10.1038/s41586-024-07558-y).
- Shiu et al. (2024), “A Drosophila computational brain model reveals sensorimotor processing,” *Nature*. [doi:10.1038/s41586-024-07763-9](https://doi.org/10.1038/s41586-024-07763-9).

The pinned annotation README additionally requests citations to Matsliah et al. (2024), [“Neuronal parts list and wiring diagram for a visual system”](https://doi.org/10.1038/s41586-024-07981-1); Berg et al. (2026), [“Sexual dimorphism in the complete Drosophila male central nervous system connectome”](https://doi.org/10.1016/j.cell.2026.08.015); and Tastekin et al. (2026), [“The complete gustatory connectome of adult Drosophila reveals how taste guides feeding, foraging, and social behavior”](https://doi.org/10.1016/j.cell.2026.08.016).

## Other inputs

- `../data/flywire_mb_v783/` (repository root): the old mushroom-body export. Its `neurons.csv` gives the
  685 ALPN, 5,177 KC and 96 MBON root ids used as the input and plastic sets, and
  `alpn_type_order_seed11.csv` the ALPN cell-type order of the dual-rail symbolic interface.
- `data/sets/`: root-id lists for the sugar-GRN → MN9 check (Shiu et al. 2024 notebook list of 21
  sugar GRNs mapped to v783, and the two MN9 = `CB0701` neurons).
