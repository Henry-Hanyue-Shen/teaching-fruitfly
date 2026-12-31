# Data

## Committed: `flywire_mb_v783/` (about 1.3 MB)

A compact export of the FlyWire v783 *Drosophila* mushroom-body subgraph used by every experiment:

| file | rows | content |
|---|---:|---|
| `neurons.csv` | 5,958 | `class,index,flywire_root_id,cell_type_id,cell_type` for 685 ALPN, 5,177 KC and 96 MBON |
| `alpn_to_kc.csv` | 27,848 | `pre,post,synapses` (signed synapse counts; 273 inhibitory edges) |
| `kc_to_mbon.csv` | 62,261 | the plastic synapses (all excitatory) |
| `mbon_to_kc.csv` | 10,474 | real feedback edges (used by the Python loop study) |
| `mbon_to_mbon.csv` | 1,343 | real MBON recurrence (Python loop study) |
| `alpn_type_order_seed11.csv` | 182 | declared shuffled ALPN cell-type order of the symbolic interface |
| `MANIFEST.json` | | source hash, counts and SHA-256 of every file |

Indices are 0-based and local within each class. Edges are aggregated per (pre, post) pair, and the
sign comes from the predicted neurotransmitter, as in Shiu et al. (2024). The export matches the
matrices used by the Python reference bit for bit.

**Provenance.**
1. Source: the FlyWire v783 whole-brain connectome, as packaged for the Shiu et al. (2024) LIF
   brain model (`flywire783.fbg.gz`, with MB cell groups `mb783.json`).
2. `python/prior_rounds/extract_mb_graph.py` produced `mb_graph.npz` from that package. The npz is
   not committed; its SHA-256 is recorded in `MANIFEST.json`.
3. `python/tools/export_flywire_mb.py --npz mb_graph.npz --out data/flywire_mb_v783` produced the
   files in this directory.

**License and attribution.** FlyWire connectome data and annotations are released under
**CC BY 4.0**. When using these files, please cite:
- Dorkenwald, S. et al. *Neuronal wiring diagram of an adult brain.* Nature 634, 124–138 (2024).
- Schlegel, P. et al. *Whole-brain annotation and multi-connectome cell typing of Drosophila.*
  Nature 634, 139–152 (2024).
- Shiu, P. K. et al. *A Drosophila computational brain model reveals sensorimotor processing.*
  Nature 634, 210–219 (2024). This is the LIF model and its constants, and the neurotransmitter-signed
  graph.
- The FlyWire Consortium (https://flywire.ai).

## Not committed (regenerable)

| item | size | how to obtain |
|---|---:|---|
| `mb_graph.npz` | 1.2 MB | `python/prior_rounds/extract_mb_graph.py` on the Shiu-model FlyWire package. Optional: the Python reference falls back to the CSVs above. |
| MNIST (`mnist.npz`) | 11 MB | `python/prior_rounds/prep_mnist.py` (standard MNIST, LeCun et al. 1998). Needed only for the image-pair batteries. |
| fixed split (`split.npz`) | 0.5 MB | `python/prior_rounds/make_split.py` (stratified 54k/6k, seed 0). |
| MNIST→ALPN→KC cache (`cache_inputs.pt`) | ~700 MB | `python/reference/prep_mnist_cache.py` (scattering features + fixed projection). |
| prior-round checkpoints (`ckpt_*.pt`) | 2–20 MB each | not redistributed; only used to verify the cache rebuild (96.98% vs 97.00%). |

Put local inputs in `data/local/` (gitignored), or point `FRUITFLY_DATA` at them. Official MNIST
test images were not used in the current phase.

Source hashes recorded for provenance (SHA-256): `mb_graph.npz` `38158227a9d6d8abfe2b62672c6dca77feb198ad4a08010d3f17a1e4488cccfc`,
`mnist.npz` `2d76e9118549b71fc4e0b3166431520149753401496e0eefc8349fb7c2bf689a`,
`split.npz` `8273b6fcbea98b2e06c19124ed1c523aaa363a0a0a6fa8130a7b94dd7bd4d945`.

The Rust crate needs only `flywire_mb_v783/`. For data-free unit tests, `Connectome::synthetic` builds
a small random circuit with the same structure; it is not FlyWire data.
