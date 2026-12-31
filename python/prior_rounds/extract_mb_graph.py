"""Parse the FlyWire v783 flybrain graph (Shiu et al. 2024; packaged by kagerw/hae)
and extract the mushroom-body subcircuit connectivity matrices.

Outputs mb_graph.npz in the same directory (or --out).
"""
import gzip, json, struct, sys, time
from collections import defaultdict
import numpy as np
import scipy.sparse as sp

HAE = "work/repos/hae"
OUT = "work/data/mb_graph.npz"

def load_fbg(path):
    raw = gzip.open(path, "rb").read()
    assert raw[:4] == b"FLYB", raw[:4]
    version, n, nnz = struct.unpack_from("<III", raw, 4)
    off = 16
    ids = np.frombuffer(raw, dtype="<u8", count=n, offset=off).copy(); off += 8 * n
    deg = np.frombuffer(raw, dtype="<u4", count=n, offset=off).astype(np.int64); off += 4 * n
    p0 = np.frombuffer(raw, dtype=np.uint8, count=nnz, offset=off); off += nnz
    p1 = np.frombuffer(raw, dtype=np.uint8, count=nnz, offset=off); off += nnz
    p2 = np.frombuffer(raw, dtype=np.uint8, count=nnz, offset=off); off += nnz
    lo = np.frombuffer(raw, dtype=np.uint8, count=nnz, offset=off); off += nnz
    hi = np.frombuffer(raw, dtype=np.uint8, count=nnz, offset=off); off += nnz
    assert off == len(raw), (off, len(raw))
    indptr = np.concatenate([[0], np.cumsum(deg)]).astype(np.int64)
    d = p0.astype(np.uint32) | (p1.astype(np.uint32) << 8) | (p2.astype(np.uint32) << 16)
    csum = np.concatenate([[0], np.cumsum(d, dtype=np.int64)])
    rowstart = np.repeat(indptr[:-1], deg)
    post = (csum[1:] - csum[rowstart]).astype(np.int32)
    w16 = (lo.astype(np.uint16) | (hi.astype(np.uint16) << 8)).view(np.int16).astype(np.int32)
    return ids, indptr, post, w16

def main():
    t0 = time.time()
    mb = json.load(open(f"{HAE}/flybrain/data/mb783.json"))
    G = mb["groups"]
    ids, indptr, post, w = load_fbg(f"{HAE}/flybrain/data/flywire783.fbg.gz")
    print(f"graph: n={len(ids)} nnz={len(post)} synapses={int(np.abs(w).sum()):,} ({time.time()-t0:.1f}s)")
    # group membership (model indices)
    kind = np.zeros(len(ids), dtype=np.int8)  # 0 other, 1 alpn, 2 kc, 3 mbon, 4 dan, 5 mbin
    names = []
    node_group = np.full(len(ids), -1, dtype=np.int32)
    for k, g in G.items():
        p = k.split(":")[0]
        ki = {"alpn": 1, "kc": 2, "mbon": 3, "dan": 4, "mbin": 5}[p]
        names.append(k)
        for i in g["idx"]:
            kind[i] = ki
            node_group[i] = len(names) - 1
    print("kinds:", {k: int((kind == v).sum()) for k, v in
                     [("alpn", 1), ("kc", 2), ("mbon", 3), ("dan", 4), ("mbin", 5)]})
    # iterate all rows of the sub-population, accumulate cross-kind edges
    sel = np.where(kind > 0)[0]
    sel_set = sel
    # build local index map for subgraph nodes
    sub_nodes = sel  # sorted
    loc = np.full(len(ids), -1, dtype=np.int32)
    loc[sub_nodes] = np.arange(len(sub_nodes), dtype=np.int32)
    # edge lists by kind pair
    recs = defaultdict(lambda: [[], [], []])  # (prekind,postkind) -> lists
    # loop rows: for each selected pre node, take its out edges, keep those whose post is selected
    for i in sub_nodes:
        a, b = indptr[i], indptr[i + 1]
        if a == b:
            continue
        ps = post[a:b]
        ws = w[a:b]
        m = kind[ps] > 0
        if not m.any():
            continue
        kp = int(kind[i])
        for kq in (1, 2, 3, 4, 5):
            mm = m & (kind[ps] == kq)
            if mm.any():
                r = recs[(kp, kq)]
                r[0].append(np.full(int(mm.sum()), loc[i], dtype=np.int32))
                r[1].append(loc[ps[mm]])
                r[2].append(ws[mm].astype(np.int16))
    kn = {1: "alpn", 2: "kc", 3: "mbon", 4: "dan", 5: "mbin"}
    out_arrays = {}
    print("\nkind-pair  edges  |synapses|  signed-sum")
    for (kp, kq), (la, lb, lc) in sorted(recs.items()):
        pre = np.concatenate(la); pst = np.concatenate(lb); ww = np.concatenate(lc)
        name = f"{kn[kp]}_{kn[kq]}"
        out_arrays[name + "_pre"] = pre
        out_arrays[name + "_post"] = pst
        out_arrays[name + "_w"] = ww
        print(f"{name:12s} {len(ww):9d}  {int(np.abs(ww).sum()):11,d}  {int(ww.sum()):+10,d}")
    # local ids (root ids) and kinds for subgraph
    out_arrays["sub_ids"] = ids[sub_nodes]
    out_arrays["sub_kind"] = kind[sub_nodes]
    out_arrays["sub_group"] = node_group[sub_nodes]
    out_arrays["group_names"] = np.array(names, dtype=object)
    np.savez_compressed(OUT, **out_arrays)
    print(f"\nsaved {OUT} ({len(sub_nodes)} subgraph nodes) in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()

