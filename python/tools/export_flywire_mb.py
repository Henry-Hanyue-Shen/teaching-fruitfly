"""Export the compact FlyWire v783 mushroom-body subgraph used by the Rust crate.

Input : ``mb_graph.npz`` produced by ``python/prior_rounds/extract_mb_graph.py`` from the
        FlyWire v783 connectome as packaged for the Shiu et al. (2024) LIF model.
Output: plain CSV edge lists in ``data/flywire_mb_v783/`` (local, 0-based indices within each
        cell class), a neuron table with FlyWire root IDs and cell types, the declared seed-11
        ALPN cell-type order used by the symbolic interface, and a MANIFEST.json with hashes.

Edges are aggregated exactly like the Python reference (``W[post, pre] += w``): one row per
(pre, post) pair, value = signed synapse count (sign from the predicted neurotransmitter).

    python python/tools/export_flywire_mb.py --npz path/to/mb_graph.npz --out data/flywire_mb_v783
"""
import argparse
import hashlib
import json
import os
from collections import defaultdict

import numpy as np

KINDS = {"alpn": 1, "kc": 2, "mbon": 3}
PROJECTIONS = [("alpn", "kc"), ("kc", "mbon"), ("mbon", "kc"), ("mbon", "mbon")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", default="data/flywire_mb_v783")
    ap.add_argument("--rail-seed", type=int, default=11)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = np.load(a.npz, allow_pickle=True)
    kind = d["sub_kind"]
    names = d["group_names"]
    local = {}
    with open(f"{a.out}/neurons.csv", "w") as f:
        f.write("class,index,flywire_root_id,cell_type_id,cell_type\n")
        for cls, v in KINDS.items():
            idx = np.where(kind == v)[0]
            local[cls] = {int(g): i for i, g in enumerate(idx)}
            for i, g in enumerate(idx):
                gid = int(d["sub_group"][g])
                f.write(f"{cls},{i},{int(d['sub_ids'][g])},{gid},{str(names[gid]).split(':', 1)[1]}\n")
    counts = {}
    for pre_cls, post_cls in PROJECTIONS:
        agg = defaultdict(int)
        pm, qm = local[pre_cls], local[post_cls]
        for p, q, w in zip(d[f"{pre_cls}_{post_cls}_pre"], d[f"{pre_cls}_{post_cls}_post"], d[f"{pre_cls}_{post_cls}_w"]):
            agg[(pm[int(p)], qm[int(q)])] += int(w)
        rows = sorted((k for k, v in agg.items() if v != 0), key=lambda k: (k[1], k[0]))
        fn = f"{a.out}/{pre_cls}_to_{post_cls}.csv"
        with open(fn, "w") as f:
            f.write("pre,post,synapses\n")  # pre/post = local indices in the classes named by the file
            for p, q in rows:
                f.write(f"{p},{q},{agg[(p, q)]}\n")
        counts[f"{pre_cls}_to_{post_cls}"] = dict(edges=len(rows), signed_synapse_sum=int(sum(agg[k] for k in rows)),
                                                  inhibitory_edges=int(sum(agg[k] < 0 for k in rows)))
    # Declared interface: ALPN cell types (np.unique order) shuffled with numpy default_rng(seed).
    grp = d["sub_group"][kind == 1]
    types = np.unique(grp)
    rng = np.random.default_rng(a.rail_seed)
    rng.shuffle(types)
    with open(f"{a.out}/alpn_type_order_seed{a.rail_seed}.csv", "w") as f:
        f.write("position,cell_type_id,cell_type,n_alpn\n")
        for i, t in enumerate(types):
            f.write(f"{i},{int(t)},{str(names[int(t)]).split(':', 1)[1]},{int((grp == t).sum())}\n")
    files = sorted(x for x in os.listdir(a.out) if x.endswith(".csv"))
    manifest = dict(
        source="FlyWire v783 connectome (Dorkenwald et al. 2024; Schlegel et al. 2024), as packaged for the "
               "Shiu et al. 2024 LIF model; mushroom-body subgraph extracted by python/prior_rounds/extract_mb_graph.py",
        license="CC BY 4.0 (FlyWire data and annotations); attribution required, see data/README.md",
        source_npz_sha256=sha256(a.npz),
        n_neurons={k: int((kind == v).sum()) for k, v in KINDS.items()},
        projections=counts,
        files={x: sha256(f"{a.out}/{x}") for x in files},
    )
    with open(f"{a.out}/MANIFEST.json", "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
