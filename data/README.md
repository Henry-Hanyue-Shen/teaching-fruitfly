# Data

## Committed: `flywire_mb_v783/` (about 1.3 MB)

A compact export of the FlyWire v783 *Drosophila* mushroom-body subgraph used by every experiment:

| file | rows | content |
|---|---:|---|
| `neurons.csv` | 5,958 | `class,index,flywire_root_id,cell_type_id,cell_type` for 685 ALPN, 5,177 KC and 96 MBON |
| `alpn_to_kc.csv` | 27,848 | `pre,post,synapses` (signed synapse counts; 273 inhibitory edges) |
| `kc_to_mbon.csv` | 62,261 | the plastic synapses (all excitatory) |
| `mbon_to_kc.csv` | 10,474 | real feedback edges (used by the recurrent-loop reference study) |
| `mbon_to_mbon.csv` | 1,343 | real MBON recurrence (recurrent-loop reference study) |
| `alpn_type_order_seed11.csv` | 182 | declared shuffled ALPN cell-type order of the symbolic interface |
| `MANIFEST.json` | | source hash, counts and SHA-256 of every file |

Indices are 0-based and local within each class. Edges are aggregated per (pre, post) pair, and the
sign comes from the predicted neurotransmitter, as in Shiu et al. (2024). The export matches the
matrices used by the reference runs bit for bit.

**Provenance.**
1. Source: the FlyWire v783 whole-brain connectome, as packaged for the Shiu et al. (2024) LIF
   brain model (`flywire783.fbg.gz`, with MB cell groups `mb783.json`).
2. The MB subgraph `mb_graph.npz` (not committed; SHA-256
   `38158227a9d6d8abfe2b62672c6dca77feb198ad4a08010d3f17a1e4488cccfc`, recorded in
   `MANIFEST.json`) was extracted from that package.
3. The CSV files in this directory were exported from that graph.

**License and attribution.** FlyWire connectome data and annotations are released under
**CC BY 4.0**. When using these files, please cite:
- Dorkenwald, S. et al. *Neuronal wiring diagram of an adult brain.* Nature 634, 124–138 (2024).
- Schlegel, P. et al. *Whole-brain annotation and multi-connectome cell typing of Drosophila.*
  Nature 634, 139–152 (2024).
- Shiu, P. K. et al. *A Drosophila computational brain model reveals sensorimotor processing.*
  Nature 634, 210–219 (2024). This is the LIF model and its constants, and the neurotransmitter-
  signed graph.
- The FlyWire Consortium (https://flywire.ai).

## Inputs

The Rust crate needs only `flywire_mb_v783/`. The symbolic battery's noisy training and validation
datasets are generated deterministically from it at run time. For data-free unit tests,
`Connectome::synthetic` builds a small random circuit with the same structure; it is not FlyWire
data.

Point `FRUITFLY_DATA_DIR` (or the `fruitfly` command's `--data` flag) at another connectome export
directory if needed; local inputs can go in `data/local/` (gitignored).
