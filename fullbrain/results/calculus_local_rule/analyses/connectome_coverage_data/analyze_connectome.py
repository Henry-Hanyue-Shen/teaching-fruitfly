#!/usr/bin/env python3
"""Connectome input-coverage, KC non-ALPN drive, and KC->MBON structural analysis (numpy only).

Analyzes why the full FlyWire v783 rate brain underperforms the wiring-free NoBrain analog
on Calculus-I with the dcode (and d1code) sensory front ends.

Outputs (written to the directory containing this script):
  - dcode_channels.csv : per-channel (0..125) coverage, KC subtype mix, and 5 ALPN identities
  - mbon_summary.csv   : per-MBON (0..95) KC inputs, KC subtype mix, and non-KC frozen inputs
  - summary.json       : all structured metrics for Tasks 1, 2, 3 and mechanistic comparisons
"""
import csv
import json
import os
import sys
import numpy as np

sys.path.insert(0, "/tmp/hshen14_fruitfly_fullbrain_20261231/pyexp")
import fb_core  # noqa: E402

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
CALC_JSON = "/tmp/hshen14_fruitfly_fullbrain_20261231/phase2_p1_hl/out/calc_dataset/dataset.json"


def gini(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or np.all(x == 0):
        return 0.0
    xs = np.sort(x)
    n = xs.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * xs)) / (n * np.sum(xs)) - (n + 1.0) / n)


def dist_stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {
        "n": int(x.size),
        "sum": float(np.sum(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x)),
        "cv": float(np.std(x) / np.mean(x)) if np.mean(x) > 0 else float("nan"),
        "gini": gini(x),
        "min": float(np.min(x)),
        "p5": float(np.percentile(x, 5)),
        "p10": float(np.percentile(x, 10)),
        "p25": float(np.percentile(x, 25)),
        "median": float(np.median(x)),
        "p75": float(np.percentile(x, 75)),
        "p90": float(np.percentile(x, 90)),
        "max": float(np.max(x)),
        "n_zero": int(np.sum(x == 0)),
    }


def kc_subtype_group(ct):
    if ct == "KCg-m":
        return "KCg-m"
    if ct == "KCab":
        return "KCab"
    if ct.startswith("KCapbp") or ct.startswith("KCa'b'"):
        return "KCapbp"
    if ct == "KCg-d":
        return "KCg-d"
    if ct == "KCab-p":
        return "KCab-p"
    return "KCg-other"


KC_GROUPS = ["KCg-m", "KCab", "KCapbp", "KCg-d", "KCab-p", "KCg-other"]


def channel_info_dcode(x_grid):
    """Return metadata list for the 126 dcode channels."""
    info = []
    # d1 ON: 0..31, d1 OFF: 32..63
    for pol, base in [("d1_ON", 0), ("d1_OFF", 32)]:
        for j in range(32):
            xm = 0.5 * (x_grid[j] + x_grid[j + 1])
            info.append({
                "ch": base + j, "group": pol, "idx": j,
                "x_desc": f"[{x_grid[j]:+.4f},{x_grid[j+1]:+.4f}]",
                "x_mid": round(float(xm), 5),
                "near_x0": bool(j in (15, 16)),
            })
    # d2 ON: 64..94, d2 OFF: 95..125
    for pol, base in [("d2_ON", 64), ("d2_OFF", 95)]:
        for j in range(31):
            xc = x_grid[j + 1]
            info.append({
                "ch": base + j, "group": pol, "idx": j,
                "x_desc": f"{xc:+.4f}",
                "x_mid": round(float(xc), 5),
                "near_x0": bool(j in (14, 15, 16)),
                "exact_x0": bool(j == 15),
            })
    for row in info:
        row.setdefault("exact_x0", False)
    return info


def eval_channel_mapping(W_pos, W_neg, kc_grp_idx, kc_is_left, alpn_is_left, chan_alpn_lists):
    """Compute per-channel coverage metrics given a list of ALPN indices per channel.

    W_pos, W_neg: [A, K] excitatory and inhibitory (positive magnitude) ALPN->KC synapse count matrices.
    """
    C = len(chan_alpn_lists)
    W_tot = W_pos + W_neg
    tot_syn = np.zeros(C, dtype=np.float64)
    exc_syn = np.zeros(C, dtype=np.float64)
    inh_syn = np.zeros(C, dtype=np.float64)
    dist_kc_tot = np.zeros(C, dtype=np.int64)
    dist_kc_exc = np.zeros(C, dtype=np.int64)
    dist_kc_left = np.zeros(C, dtype=np.int64)
    dist_kc_right = np.zeros(C, dtype=np.int64)
    n_alpn_kc = np.zeros(C, dtype=np.int64)
    n_alpn_exc = np.zeros(C, dtype=np.int64)
    n_alpn_left_exc = np.zeros(C, dtype=np.int64)
    n_alpn_right_exc = np.zeros(C, dtype=np.int64)
    kc_grp_syn = np.zeros((C, len(KC_GROUPS)), dtype=np.float64)
    kc_grp_cnt = np.zeros((C, len(KC_GROUPS)), dtype=np.int64)
    # Channel -> KC binary reachability (excitatory) for pairwise co-sampling
    ch_kc_exc = np.zeros((C, W_pos.shape[1]), dtype=bool)

    alpn_tot = W_tot.sum(axis=1)
    alpn_exc = W_pos.sum(axis=1)

    for c, ais in enumerate(chan_alpn_lists):
        ais = np.asarray(ais, dtype=np.int64)
        wp = W_pos[ais].sum(axis=0)
        wn = W_neg[ais].sum(axis=0)
        wt = wp + wn
        exc_syn[c] = wp.sum()
        inh_syn[c] = wn.sum()
        tot_syn[c] = wt.sum()
        m_tot = wt > 0
        m_exc = wp > 0
        ch_kc_exc[c] = m_exc
        dist_kc_tot[c] = int(m_tot.sum())
        dist_kc_exc[c] = int(m_exc.sum())
        dist_kc_left[c] = int((m_exc & kc_is_left).sum())
        dist_kc_right[c] = int((m_exc & (~kc_is_left)).sum())
        n_alpn_kc[c] = int((alpn_tot[ais] > 0).sum())
        n_alpn_exc[c] = int((alpn_exc[ais] > 0).sum())
        n_alpn_left_exc[c] = int(((alpn_exc[ais] > 0) & alpn_is_left[ais]).sum())
        n_alpn_right_exc[c] = int(((alpn_exc[ais] > 0) & (~alpn_is_left[ais])).sum())
        for gi in range(len(KC_GROUPS)):
            gm = kc_grp_idx == gi
            kc_grp_syn[c, gi] = wt[gm].sum()
            kc_grp_cnt[c, gi] = int((m_tot & gm).sum())

    # Single-hemisphere exc channels: >0 exc KC syn, but all exc KCs (or all exc ALPNs) on one side
    one_hemi_alpn = int(np.sum((n_alpn_exc > 0) & ((n_alpn_left_exc == 0) | (n_alpn_right_exc == 0))))
    both_hemi_alpn = int(np.sum((n_alpn_left_exc > 0) & (n_alpn_right_exc > 0)))

    # Pairwise co-sampling across channels (excitatory KCs receiving both c1 and c2)
    co_mat = ch_kc_exc.astype(np.int32) @ ch_kc_exc.astype(np.int32).T
    iu = np.triu_indices(C, k=1)
    pair_counts = co_mat[iu]
    # Adjacent d1 pairs (for concavity/extrema): (0,1)..(30,31) for d1_ON and (32,33)..(62,63) for d1_OFF
    adj_d1_pairs = []
    if C == 126:
        for base in (0, 32):
            for j in range(31):
                adj_d1_pairs.append(int(co_mat[base + j, base + j + 1]))
        x0_d1_pair_on = int(co_mat[15, 16])
        x0_d1_pair_off = int(co_mat[47, 48])
        x0_d1_on_off_15 = int(co_mat[15, 47])
        x0_d1_on_off_16 = int(co_mat[16, 48])
    else:
        x0_d1_pair_on = x0_d1_pair_off = x0_d1_on_off_15 = x0_d1_on_off_16 = -1

    return {
        "tot_syn": tot_syn,
        "exc_syn": exc_syn,
        "inh_syn": inh_syn,
        "dist_kc_tot": dist_kc_tot,
        "dist_kc_exc": dist_kc_exc,
        "dist_kc_left": dist_kc_left,
        "dist_kc_right": dist_kc_right,
        "n_alpn_kc": n_alpn_kc,
        "n_alpn_exc": n_alpn_exc,
        "n_alpn_left_exc": n_alpn_left_exc,
        "n_alpn_right_exc": n_alpn_right_exc,
        "kc_grp_syn": kc_grp_syn,
        "kc_grp_cnt": kc_grp_cnt,
        "ch_kc_exc": ch_kc_exc,
        "one_hemi_alpn": one_hemi_alpn,
        "both_hemi_alpn": both_hemi_alpn,
        "pair_co_stats": dist_stats(pair_counts),
        "adj_d1_co_stats": dist_stats(adj_d1_pairs) if adj_d1_pairs else None,
        "x0_pairs": {
            "d1_ON_15_16": x0_d1_pair_on,
            "d1_OFF_47_48": x0_d1_pair_off,
            "d1_15_ON_OFF": x0_d1_on_off_15,
            "d1_16_ON_OFF": x0_d1_on_off_16,
        },
    }


def effective_rank_stats(M):
    """Participation ratio and exp(Shannon entropy) of squared singular values (variance spectrum)."""
    s = np.linalg.svd(M.astype(np.float64), compute_uv=False)
    s2 = s ** 2
    tot = s2.sum()
    if tot <= 0:
        return {"pr": 0.0, "erank_var": 0.0, "erank_sv": 0.0, "top1_var_frac": 0.0, "top5_var_frac": 0.0, "top10_var_frac": 0.0}
    p = s2 / tot
    p_nz = p[p > 1e-15]
    ps = s / s.sum()
    ps_nz = ps[ps > 1e-15]
    return {
        "pr": float((tot ** 2) / np.sum(s2 ** 2)),
        "erank_var": float(np.exp(-np.sum(p_nz * np.log(p_nz)))),
        "erank_sv": float(np.exp(-np.sum(ps_nz * np.log(ps_nz)))),
        "top1_var_frac": float(p[0]),
        "top5_var_frac": float(p[:5].sum()),
        "top10_var_frac": float(p[:10].sum()),
        "s_min_over_max": float(s[-1] / s[0]) if s[0] > 0 else 0.0,
    }


def classify_kc_presyn(meta, cls, u):
    """Assign each presynaptic neuron targeting KCs to a clean biological category."""
    if cls[u] == 1:
        return "ALPN"
    if cls[u] == 2:
        return "KC_recurrent"
    if cls[u] == 3:
        return "MBON_feedback"
    ct = meta["cell_type"][u]
    cc = meta["cell_class"][u]
    sc = meta["super_class"][u]
    if ct == "APL":
        return "APL"
    if ct == "DPM":
        return "DPM"
    if cc == "DAN":
        return "DAN"
    if sc in ("visual_projection", "visual_centrifugal", "optic"):
        return "Visual_PN_optic"
    if ct == "MB-C1":
        return "MB-C1"
    if cc in ("LHCENT", "LHLN") or ct.startswith("LH"):
        return "Lateral_Horn"
    return f"Other_{sc or 'unclassified'}"


def main():
    meta = fb_core.load_meta()
    mb, alpn_type_ids, alpn_order = fb_core.old_mb_sets(meta)
    e = np.load(f"{fb_core.DER}/edges.npz")
    pre = e["pre"].astype(np.int64)
    post = e["post"].astype(np.int64)
    cnt = e["cnt"].astype(np.float64)
    sgn = e["sgn"].astype(np.int8)

    calc_info = json.load(open(CALC_JSON))
    x_grid = calc_info["x"]

    N = len(meta["root_id"])
    alpn = mb["alpn"]
    kc = mb["kc"]
    mbon = mb["mbon"]
    A, K, M = len(alpn), len(kc), len(mbon)
    assert (N, len(pre), A, K, M) == (138639, 15091983, 685, 5177, 96)

    cls = np.zeros(N, np.int8)
    cls[alpn] = 1
    cls[kc] = 2
    cls[mbon] = 3

    apos = -np.ones(N, np.int64); apos[alpn] = np.arange(A)
    kpos = -np.ones(N, np.int64); kpos[kc] = np.arange(K)
    mpos = -np.ones(N, np.int64); mpos[mbon] = np.arange(M)

    kc_grps = np.array([kc_subtype_group(ct) for ct in meta["cell_type"][kc]], dtype=object)
    kc_grp_idx = np.array([KC_GROUPS.index(g) for g in kc_grps], dtype=np.int64)
    kc_is_left = meta["side"][kc] == "left"
    alpn_is_left = meta["side"][alpn] == "left"
    mbon_is_left = meta["side"][mbon] == "left"

    # Build ALPN -> KC matrices (pos and neg)
    pk_mask = (cls[pre] == 1) & (cls[post] == 2)
    pk_a = apos[pre[pk_mask]]
    pk_k = kpos[post[pk_mask]]
    pk_c = cnt[pk_mask]
    pk_s = sgn[pk_mask]

    W_pos = np.zeros((A, K), dtype=np.float64)
    W_neg = np.zeros((A, K), dtype=np.float64)
    m_pos = pk_s > 0
    m_neg = pk_s < 0
    np.add.at(W_pos, (pk_a[m_pos], pk_k[m_pos]), pk_c[m_pos])
    np.add.at(W_neg, (pk_a[m_neg], pk_k[m_neg]), pk_c[m_neg])
    W_tot = W_pos + W_neg

    # Build KC -> MBON matrix
    km_mask = (cls[pre] == 2) & (cls[post] == 3)
    km_k = kpos[pre[km_mask]]
    km_m = mpos[post[km_mask]]
    km_c = cnt[km_mask]
    assert np.all(sgn[km_mask] > 0) and km_mask.sum() == 62261
    P_real = np.zeros((M, K), dtype=np.float64)
    np.add.at(P_real, (km_m, km_k), km_c)

    # =========================================================================
    # TASK 1: ALPN properties + dcode / dcodeP / NoBrain / d1code coverage
    # =========================================================================
    alpn_tot_syn = W_tot.sum(axis=1)
    alpn_exc_syn = W_pos.sum(axis=1)
    alpn_inh_syn = W_neg.sum(axis=1)
    alpn_kc_deg = (W_tot > 0).sum(axis=1)
    alpn_kc_exc_deg = (W_pos > 0).sum(axis=1)

    # Breakdown by cell_sub_class & top_nt
    alpn_breakdown = {}
    for sub in ["uniglomerular", "multiglomerular", ""]:
        for nt in ["acetylcholine", "gaba", "glutamate"]:
            mm = (meta["cell_sub_class"][alpn] == sub) & (meta["top_nt"][alpn] == nt)
            if mm.sum() == 0:
                continue
            key = f"{sub or 'unspecified'}:{nt}"
            alpn_breakdown[key] = {
                "n_alpn": int(mm.sum()),
                "n_with_kc": int((alpn_tot_syn[mm] > 0).sum()),
                "n_with_exc_kc": int((alpn_exc_syn[mm] > 0).sum()),
                "tot_syn": float(alpn_tot_syn[mm].sum()),
                "mean_syn": float(alpn_tot_syn[mm].mean()),
                "mean_kcs": float(alpn_kc_deg[mm].mean()),
            }

    # Check ALPN hemisphere -> KC hemisphere purity
    same_hemi_pk = (alpn_is_left[pk_a] == kc_is_left[pk_k])
    alpn_kc_ipsi_edge_frac = float(same_hemi_pk.mean())
    alpn_kc_ipsi_syn_frac = float(pk_c[same_hemi_pk].sum() / pk_c.sum())

    # Check KC ALPN claw distribution (real brain)
    kc_claw_tot = (W_tot > 0).sum(axis=0)
    kc_claw_exc = (W_pos > 0).sum(axis=0)
    kc_alpn_syn = W_tot.sum(axis=0)
    kc_olf_mask = np.isin(kc_grps, ["KCg-m", "KCab", "KCapbp"])

    # Check ALPN ordering autocorrelation (is root_id order clustered vs random?)
    rids = meta["root_id"][alpn]
    lag1_syn = float(np.corrcoef(alpn_tot_syn[:-1], alpn_tot_syn[1:])[0, 1])
    lag1_side = float(np.corrcoef(alpn_is_left[:-1].astype(float), alpn_is_left[1:].astype(float))[0, 1])
    # Check runs / within-block-of-5 variance of alpn_tot_syn vs 1000 random perms
    dcode_lists = [list(range(5 * c, 5 * c + 5)) for c in range(126)]
    dcode_res = eval_channel_mapping(W_pos, W_neg, kc_grp_idx, kc_is_left, alpn_is_left, dcode_lists)

    # dcodeP: exact enc.permute_alpn(rates, seed) -> channel c goes to inv_p[5c : 5c+5]
    dcodeP_seed_summaries = []
    dcodeP_specific = {}
    for seed in range(100):
        p = np.random.default_rng(31337 + seed).permutation(685)
        inv_p = np.argsort(p)
        lists_p = [inv_p[5 * c : 5 * c + 5].tolist() for c in range(126)]
        rp = eval_channel_mapping(W_pos, W_neg, kc_grp_idx, kc_is_left, alpn_is_left, lists_p)
        st_syn = dist_stats(rp["tot_syn"])
        st_exc = dist_stats(rp["exc_syn"])
        st_kc = dist_stats(rp["dist_kc_tot"])
        st_kce = dist_stats(rp["dist_kc_exc"])
        rec = {
            "seed": seed,
            "tot_syn_gini": st_syn["gini"], "tot_syn_min": st_syn["min"], "tot_syn_max": st_syn["max"],
            "tot_syn_n_zero": st_syn["n_zero"], "tot_syn_cv": st_syn["cv"],
            "exc_syn_gini": st_exc["gini"], "exc_syn_n_zero": st_exc["n_zero"],
            "dist_kc_gini": st_kc["gini"], "dist_kc_min": st_kc["min"], "dist_kc_max": st_kc["max"],
            "dist_kc_mean": st_kc["mean"], "dist_kc_exc_mean": st_kce["mean"],
            "one_hemi_alpn": rp["one_hemi_alpn"], "both_hemi_alpn": rp["both_hemi_alpn"],
            "adj_d1_co_mean": rp["adj_d1_co_stats"]["mean"],
            "adj_d1_co_zero": rp["adj_d1_co_stats"]["n_zero"],
            "pair_co_mean": rp["pair_co_stats"]["mean"],
            "pair_co_zero": rp["pair_co_stats"]["n_zero"],
        }
        dcodeP_seed_summaries.append(rec)
        if seed in (0, 1):
            dcodeP_specific[f"seed{seed}"] = {
                "tot_syn": st_syn, "exc_syn": st_exc, "dist_kc_tot": st_kc, "dist_kc_exc": st_kce,
                "one_hemi_alpn": rp["one_hemi_alpn"], "both_hemi_alpn": rp["both_hemi_alpn"],
                "adj_d1_co": rp["adj_d1_co_stats"], "pair_co": rp["pair_co_stats"],
                "x0_exc_syn": {str(c): float(rp["exc_syn"][c]) for c in [15, 16, 47, 48, 78, 79, 80, 109, 110, 111]},
                "x0_dist_kc_exc": {str(c): int(rp["dist_kc_exc"][c]) for c in [15, 16, 47, 48, 78, 79, 80, 109, 110, 111]},
            }

    # NoBrain analog (exact tcore2.NoBrain seed 0..4 + 20 seeds)
    nobrain_seed_summaries = []
    nobrain_s0_P = None
    nobrain_s0_Wpk = None
    for seed in range(20):
        rng = np.random.default_rng(9000 + seed)
        claws = 7
        ix = np.stack([rng.choice(A, claws, replace=False) for _ in range(K)])
        ww = rng.choice(pk_c, (K, claws)).astype(np.float64)
        Wpk = np.zeros((A, K), dtype=np.float64)
        np.add.at(Wpk, (ix.ravel(), np.repeat(np.arange(K), claws)), ww.ravel())
        Wzero = np.zeros_like(Wpk)
        rnb = eval_channel_mapping(Wpk, Wzero, kc_grp_idx, kc_is_left, alpn_is_left, dcode_lists)
        st_syn = dist_stats(rnb["tot_syn"])
        st_kc = dist_stats(rnb["dist_kc_tot"])
        # Also sample KC->MBON as in NoBrain
        pos_nb = rng.choice(M * K, len(km_c), replace=False)
        em_nb = pos_nb // K
        ek_nb = pos_nb % K
        w0_nb = rng.choice(km_c, len(km_c)).astype(np.float64)
        P_nb = np.zeros((M, K), dtype=np.float64)
        np.add.at(P_nb, (em_nb, ek_nb), w0_nb)
        if seed == 0:
            nobrain_s0_P = P_nb
            nobrain_s0_Wpk = Wpk
        m_deg_nb = (P_nb > 0).sum(axis=1)
        m_syn_nb = P_nb.sum(axis=1)
        nobrain_seed_summaries.append({
            "seed": seed,
            "tot_syn_gini": st_syn["gini"], "tot_syn_min": st_syn["min"], "tot_syn_max": st_syn["max"],
            "tot_syn_mean": st_syn["mean"], "tot_syn_n_zero": st_syn["n_zero"], "tot_syn_cv": st_syn["cv"],
            "dist_kc_gini": st_kc["gini"], "dist_kc_min": st_kc["min"], "dist_kc_max": st_kc["max"],
            "dist_kc_mean": st_kc["mean"],
            "adj_d1_co_mean": rnb["adj_d1_co_stats"]["mean"],
            "adj_d1_co_zero": rnb["adj_d1_co_stats"]["n_zero"],
            "pair_co_mean": rnb["pair_co_stats"]["mean"],
            "pair_co_zero": rnb["pair_co_stats"]["n_zero"],
            "mbon_deg_gini": gini(m_deg_nb), "mbon_deg_min": float(m_deg_nb.min()), "mbon_deg_max": float(m_deg_nb.max()),
            "mbon_syn_gini": gini(m_syn_nb), "mbon_syn_min": float(m_syn_nb.min()), "mbon_syn_max": float(m_syn_nb.max()),
        })

    # Also evaluate d1code (64 channels x 10 contiguous ALPNs) for completeness (H2 context)
    d1_lists = [list(range(10 * c, 10 * c + 10)) for c in range(64)]
    d1_res = eval_channel_mapping(W_pos, W_neg, kc_grp_idx, kc_is_left, alpn_is_left, d1_lists)

    # Save dcode_channels.csv
    ch_meta = channel_info_dcode(x_grid)
    ch_rows = []
    for c in range(126):
        ais = list(range(5 * c, 5 * c + 5))
        alpn_desc = []
        for a in ais:
            u = alpn[a]
            ct = meta["cell_type"][u] or "untyped"
            sd = "L" if meta["side"][u] == "left" else "R"
            nt = {"acetylcholine": "ACh", "gaba": "GABA", "glutamate": "Glu"}.get(meta["top_nt"][u], meta["top_nt"][u])
            alpn_desc.append(f"{ct}[{sd},{nt},{int(alpn_tot_syn[a])}]")
        row = {
            **ch_meta[c],
            "alpn_start": 5 * c,
            "alpn_end": 5 * c + 4,
            "tot_syn": int(dcode_res["tot_syn"][c]),
            "exc_syn": int(dcode_res["exc_syn"][c]),
            "inh_syn": int(dcode_res["inh_syn"][c]),
            "dist_kc_tot": int(dcode_res["dist_kc_tot"][c]),
            "dist_kc_exc": int(dcode_res["dist_kc_exc"][c]),
            "dist_kc_left": int(dcode_res["dist_kc_left"][c]),
            "dist_kc_right": int(dcode_res["dist_kc_right"][c]),
            "n_alpn_kc": int(dcode_res["n_alpn_kc"][c]),
            "n_alpn_exc": int(dcode_res["n_alpn_exc"][c]),
            "n_alpn_left_exc": int(dcode_res["n_alpn_left_exc"][c]),
            "n_alpn_right_exc": int(dcode_res["n_alpn_right_exc"][c]),
        }
        for gi, gname in enumerate(KC_GROUPS):
            row[f"kc_{gname}_syn"] = int(dcode_res["kc_grp_syn"][c, gi])
            row[f"kc_{gname}_n"] = int(dcode_res["kc_grp_cnt"][c, gi])
        row["alpns"] = "; ".join(alpn_desc)
        ch_rows.append(row)

    with open(os.path.join(OUT_DIR, "dcode_channels.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ch_rows[0].keys()))
        w.writeheader()
        w.writerows(ch_rows)

    # =========================================================================
    # TASK 2: Non-ALPN inputs to KCs (overall + by KC subtype) & ALPN off-target
    # =========================================================================
    to_kc_mask = cls[post] == 2
    to_kc_pre = pre[to_kc_mask]
    to_kc_post = post[to_kc_mask]
    to_kc_cnt = cnt[to_kc_mask]
    to_kc_sgn = sgn[to_kc_mask]

    # Map unique presynaptic neurons to categories
    uniq_pre = np.unique(to_kc_pre)
    cat_map = {int(u): classify_kc_presyn(meta, cls, int(u)) for u in uniq_pre}

    kc_in_cats = {}
    kc_sub_in = {g: {"n_kc": int(np.sum(kc_grps == g)), "exc": {}, "inh": {}} for g in KC_GROUPS}

    # Vectorize category index
    all_cats = sorted(set(cat_map.values()))
    cat_to_id = {c: i for i, c in enumerate(all_cats)}
    node_cat_id = -np.ones(N, dtype=np.int64)
    for u, c in cat_map.items():
        node_cat_id[u] = cat_to_id[c]

    e_cat = node_cat_id[to_kc_pre]
    e_kgrp = kc_grp_idx[kpos[to_kc_post]]
    tot_kc_exc = float(to_kc_cnt[to_kc_sgn > 0].sum())
    tot_kc_inh = float(to_kc_cnt[to_kc_sgn < 0].sum())
    tot_kc_all = tot_kc_exc + tot_kc_inh

    for ci, cname in enumerate(all_cats):
        m = e_cat == ci
        me = m & (to_kc_sgn > 0)
        mi = m & (to_kc_sgn < 0)
        se = float(to_kc_cnt[me].sum())
        si = float(to_kc_cnt[mi].sum())
        n_src = int(len(np.unique(to_kc_pre[m])))
        n_tgt = int(len(np.unique(to_kc_post[m])))
        kc_in_cats[cname] = {
            "n_pre_neurons": n_src,
            "n_post_kcs": n_tgt,
            "edges": int(m.sum()),
            "exc_syn": se,
            "inh_syn": si,
            "tot_syn": se + si,
            "frac_of_exc": se / tot_kc_exc,
            "frac_of_inh": si / tot_kc_inh,
            "frac_of_all": (se + si) / tot_kc_all,
        }
        for gi, gname in enumerate(KC_GROUPS):
            se_g = float(to_kc_cnt[me & (e_kgrp == gi)].sum())
            si_g = float(to_kc_cnt[mi & (e_kgrp == gi)].sum())
            if se_g > 0:
                kc_sub_in[gname]["exc"][cname] = se_g
            if si_g > 0:
                kc_sub_in[gname]["inh"][cname] = si_g

    # Per-KC subtype summary of ALPN coverage & input fractions
    kc_subtype_summary = {}
    for gi, gname in enumerate(KC_GROUPS):
        gm = kc_grp_idx == gi
        exc_d = kc_sub_in[gname]["exc"]
        inh_d = kc_sub_in[gname]["inh"]
        etot = sum(exc_d.values())
        itot = sum(inh_d.values())
        kc_subtype_summary[gname] = {
            "n_kc": int(gm.sum()),
            "frac_with_alpn_exc": float((kc_claw_exc[gm] > 0).mean()),
            "mean_alpn_claws_exc": float(kc_claw_exc[gm].mean()),
            "median_alpn_claws_exc": float(np.median(kc_claw_exc[gm])),
            "exc_syn_per_kc": etot / gm.sum(),
            "inh_syn_per_kc": itot / gm.sum(),
            "alpn_frac_of_exc": exc_d.get("ALPN", 0.0) / etot if etot > 0 else 0.0,
            "kc_rec_frac_of_exc": exc_d.get("KC_recurrent", 0.0) / etot if etot > 0 else 0.0,
            "vpn_frac_of_exc": exc_d.get("Visual_PN_optic", 0.0) / etot if etot > 0 else 0.0,
            "dan_frac_of_exc": exc_d.get("DAN", 0.0) / etot if etot > 0 else 0.0,
            "apl_frac_of_inh": inh_d.get("APL", 0.0) / itot if itot > 0 else 0.0,
        }

    # Where do ALPN outputs go overall? (especially the 366 KC-blind ALPNs!)
    from_alpn = cls[pre] == 1
    fa_a = apos[pre[from_alpn]]
    fa_post = post[from_alpn]
    fa_cnt = cnt[from_alpn]
    fa_sgn = sgn[from_alpn]
    has_kc = alpn_tot_syn > 0

    alpn_out_targets = {"all_alpn": {}, "kc_connected_319": {}, "kc_blind_366": {}}
    for label, amask in [
        ("all_alpn", np.ones(A, dtype=bool)),
        ("kc_connected_319", has_kc),
        ("kc_blind_366", ~has_kc),
    ]:
        em = amask[fa_a]
        tot_s = float(fa_cnt[em].sum())
        buckets = {}
        for q, c_, s_ in zip(fa_post[em], fa_cnt[em], fa_sgn[em]):
            if cls[q] == 2:
                b = "KC"
            elif cls[q] == 3:
                b = "MBON"
            elif cls[q] == 1:
                b = "ALPN"
            else:
                cc_ = meta["cell_class"][q]
                ct_ = meta["cell_type"][q]
                if ct_ in ("APL", "DPM"):
                    b = ct_
                elif cc_ in ("LHLN", "LHCENT", "LHON") or ct_.startswith("LH"):
                    b = "Lateral_Horn"
                elif cc_ == "DAN":
                    b = "DAN"
                elif cc_ == "ALLN":
                    b = "ALLN"
                else:
                    b = f"Other_{meta['super_class'][q]}"
            buckets[b] = buckets.get(b, 0.0) + c_
        alpn_out_targets[label] = {
            "total_out_syn": tot_s,
            "exc_out_syn": float(fa_cnt[em & (fa_sgn > 0)].sum()),
            "inh_out_syn": float(fa_cnt[em & (fa_sgn < 0)].sum()),
            "targets": {k: {"syn": v, "frac": v / tot_s if tot_s > 0 else 0.0} for k, v in sorted(buckets.items(), key=lambda x: -x[1])},
        }

    # Check 2-hop ALPN -> intermediate -> KC (non-KC intermediates) to see if blind ALPNs reach KCs indirectly!
    # Intermediates = neurons that receive from ALPN and project to KC (excluding ALPN and KC themselves)
    alpn_to_x_syn = np.bincount(fa_post, weights=fa_cnt, minlength=N)
    alpn_blind_to_x_syn = np.bincount(fa_post[~has_kc[fa_a]], weights=fa_cnt[~has_kc[fa_a]], minlength=N)
    x_to_kc_exc = np.bincount(to_kc_pre[to_kc_sgn > 0], weights=to_kc_cnt[to_kc_sgn > 0], minlength=N)
    x_to_kc_inh = np.bincount(to_kc_pre[to_kc_sgn < 0], weights=to_kc_cnt[to_kc_sgn < 0], minlength=N)
    inter_mask = (cls == 0) & (alpn_to_x_syn > 0) & ((x_to_kc_exc + x_to_kc_inh) > 0)
    inter_ids = np.nonzero(inter_mask)[0]
    top_2hop_kc = []
    # Rank by min(alpn->x, x->kc) or product
    for u in inter_ids[np.argsort(-(alpn_to_x_syn[inter_ids] * (x_to_kc_exc[inter_ids] + x_to_kc_inh[inter_ids])))[:15]]:
        top_2hop_kc.append({
            "cell_type": str(meta["cell_type"][u]),
            "cell_class": str(meta["cell_class"][u]),
            "side": str(meta["side"][u]),
            "top_nt": str(meta["top_nt"][u]),
            "alpn_to_x_syn": float(alpn_to_x_syn[u]),
            "blind_alpn_to_x_syn": float(alpn_blind_to_x_syn[u]),
            "x_to_kc_exc": float(x_to_kc_exc[u]),
            "x_to_kc_inh": float(x_to_kc_inh[u]),
        })

    # =========================================================================
    # TASK 3: KC -> MBON block, MBON non-KC inputs, compartmentalization, rank
    # =========================================================================
    mbon_kc_deg = (P_real > 0).sum(axis=1)
    mbon_kc_syn = P_real.sum(axis=1)
    mbon_kc_mean_w = np.where(mbon_kc_deg > 0, mbon_kc_syn / mbon_kc_deg, 0.0)

    # Hemisphere purity of KC -> MBON
    same_hemi_km = (kc_is_left[km_k] == mbon_is_left[km_m])
    kc_mbon_ipsi_edge_frac = float(same_hemi_km.mean())
    kc_mbon_ipsi_syn_frac = float(km_c[same_hemi_km].sum() / km_c.sum())

    # Per-MBON KC subtype breakdown & non-KC inputs
    to_mb_mask = cls[post] == 3
    to_mb_pre = pre[to_mb_mask]
    to_mb_m = mpos[post[to_mb_mask]]
    to_mb_cnt = cnt[to_mb_mask]
    to_mb_sgn = sgn[to_mb_mask]

    # Global breakdown of all MBON inputs
    mb_in_cats = {}
    tot_mb_exc = float(to_mb_cnt[to_mb_sgn > 0].sum())
    tot_mb_inh = float(to_mb_cnt[to_mb_sgn < 0].sum())
    for u, c_, s_ in zip(to_mb_pre, to_mb_cnt, to_mb_sgn):
        if cls[u] == 2:
            cat = "KC_plastic"
        elif cls[u] == 3:
            cat = "MBON_recurrent"
        elif cls[u] == 1:
            cat = "ALPN_direct"
        elif meta["cell_type"][u] == "APL":
            cat = "APL"
        elif meta["cell_type"][u] == "DPM":
            cat = "DPM"
        elif meta["cell_class"][u] == "DAN":
            cat = "DAN"
        elif meta["cell_class"][u] in ("LHLN", "LHCENT", "LHON") or meta["cell_type"][u].startswith("LH"):
            cat = "Lateral_Horn"
        else:
            cat = f"Other_{meta['super_class'][u] or 'unclassified'}"
        d = mb_in_cats.setdefault(cat, {"exc": 0.0, "inh": 0.0})
        if s_ > 0:
            d["exc"] += c_
        else:
            d["inh"] += c_

    mbon_rows = []
    # Also compute per-MBON 2-hop ALPN->KC->MBON channel coverage (how many dcode channels reach MBON m via exc KC!)
    ch_to_kc_exc = dcode_res["ch_kc_exc"]  # [126, K]
    mbon_rows_by_type = {}
    for m in range(M):
        u = mbon[m]
        k_in = P_real[m] > 0
        k_syn_vec = P_real[m]
        # Hemisphere purity of this MBON's KC inputs
        ipsi_syn = float(k_syn_vec[kc_is_left == mbon_is_left[m]].sum())
        ipsi_frac = ipsi_syn / mbon_kc_syn[m] if mbon_kc_syn[m] > 0 else 0.0
        # KC subtype synapse shares
        sub_syn = {g: float(k_syn_vec[kc_grp_idx == gi].sum()) for gi, g in enumerate(KC_GROUPS)}
        dom_sub = max(sub_syn.items(), key=lambda kv: kv[1])[0]
        dom_frac = sub_syn[dom_sub] / mbon_kc_syn[m] if mbon_kc_syn[m] > 0 else 0.0
        vis_kc_frac = (sub_syn["KCg-d"] + sub_syn["KCab-p"]) / mbon_kc_syn[m] if mbon_kc_syn[m] > 0 else 0.0
        # Non-KC inputs to MBON m
        mm = to_mb_m == m
        nonkc = mm & (cls[to_mb_pre] != 2)
        nonkc_exc = float(to_mb_cnt[nonkc & (to_mb_sgn > 0)].sum())
        nonkc_inh = float(to_mb_cnt[nonkc & (to_mb_sgn < 0)].sum())
        mbon_rec_inh = float(to_mb_cnt[mm & (cls[to_mb_pre] == 3) & (to_mb_sgn < 0)].sum())
        mbon_rec_exc = float(to_mb_cnt[mm & (cls[to_mb_pre] == 3) & (to_mb_sgn > 0)].sum())
        dan_in = float(to_mb_cnt[mm & (meta["cell_class"][to_mb_pre] == "DAN")].sum())
        tot_in = mbon_kc_syn[m] + nonkc_exc + nonkc_inh
        nonkc_frac = (nonkc_exc + nonkc_inh) / tot_in if tot_in > 0 else 0.0
        # Distinct dcode channels with a 2-hop exc path (ch -> exc KC -> MBON m)
        n_ch_reach = int(np.sum((ch_to_kc_exc[:, k_in]).any(axis=1)))
        # How many of the MBON's KCs actually receive >=1 excitatory ALPN input?
        k_with_alpn = int(np.sum(k_in & (kc_claw_exc > 0)))
        k_alpn_syn_share = float(k_syn_vec[kc_claw_exc > 0].sum() / mbon_kc_syn[m]) if mbon_kc_syn[m] > 0 else 0.0

        row = {
            "mbon_idx": m,
            "root_id": int(meta["root_id"][u]),
            "cell_type": str(meta["cell_type"][u]),
            "side": str(meta["side"][u]),
            "top_nt": str(meta["top_nt"][u]),
            "kc_deg": int(mbon_kc_deg[m]),
            "kc_syn": int(mbon_kc_syn[m]),
            "kc_mean_w": round(float(mbon_kc_mean_w[m]), 2),
            "kc_with_alpn_exc": k_with_alpn,
            "kc_syn_from_alpn_kcs_frac": round(k_alpn_syn_share, 4),
            "ipsi_kc_syn_frac": round(ipsi_frac, 4),
            "dom_kc_subtype": dom_sub,
            "dom_kc_frac": round(dom_frac, 4),
            "vis_kc_syn_frac": round(vis_kc_frac, 4),
            "nonkc_exc": int(nonkc_exc),
            "nonkc_inh": int(nonkc_inh),
            "mbon_rec_exc": int(mbon_rec_exc),
            "mbon_rec_inh": int(mbon_rec_inh),
            "dan_in": int(dan_in),
            "nonkc_tot_frac": round(nonkc_frac, 4),
            "n_dcode_ch_2hop": n_ch_reach,
            **{f"syn_{g}": int(sub_syn[g]) for g in KC_GROUPS},
        }
        mbon_rows.append(row)
        mbon_rows_by_type.setdefault(row["cell_type"], []).append(row)

    with open(os.path.join(OUT_DIR, "mbon_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mbon_rows[0].keys()))
        w.writeheader()
        w.writerows(mbon_rows)

    # Effective rank / compartment clustering of KC->MBON (Real vs NoBrain s0)
    # Normalize rows to unit norm as well to separate degree inequality from subspace overlap!
    P_real_bin = (P_real > 0).astype(np.float64)
    P_nb_bin = (nobrain_s0_P > 0).astype(np.float64)
    P_real_rownorm = P_real / np.maximum(np.linalg.norm(P_real, axis=1, keepdims=True), 1e-12)
    P_nb_rownorm = nobrain_s0_P / np.maximum(np.linalg.norm(nobrain_s0_P, axis=1, keepdims=True), 1e-12)

    # Pairwise cosine similarity between MBONs' KC input vectors
    cos_real = P_real_rownorm @ P_real_rownorm.T
    cos_nb = P_nb_rownorm @ P_nb_rownorm.T
    iu_m = np.triu_indices(M, k=1)
    # Same-side vs opposite-side MBON cosine similarity
    same_side_m = mbon_is_left[iu_m[0]] == mbon_is_left[iu_m[1]]

    # 2-hop linear effective matrix: channel (126) -> KC (5177) -> MBON (96)
    C_mat = np.zeros((126, A), dtype=np.float64)
    for c in range(126):
        C_mat[c, 5 * c : 5 * c + 5] = 1.0
    M2_real = P_real @ (W_pos.T @ C_mat.T)  # [96, 126]
    M2_nb = nobrain_s0_P @ (nobrain_s0_Wpk.T @ C_mat.T)  # [96, 126]

    # KC out-degree to MBONs (how many MBONs does each KC connect to?)
    kc_to_mbon_deg = (P_real > 0).sum(axis=0)
    kc_to_mbon_deg_nb = (nobrain_s0_P > 0).sum(axis=0)

    # Aggregate dcodeP and NoBrain summary distributions across seeds
    def agg_seeds(recs, keys):
        out = {}
        for k in keys:
            vals = np.array([r[k] for r in recs], dtype=np.float64)
            out[k] = {"mean": float(vals.mean()), "sd": float(vals.std()), "min": float(vals.min()), "max": float(vals.max())}
        return out

    summary = {
        "counts": {
            "N_neurons": N, "N_edges": int(len(pre)),
            "N_alpn": A, "N_kc": K, "N_mbon": M,
            "alpn_kc_edges": int(pk_mask.sum()), "alpn_kc_syn_tot": float(pk_c.sum()),
            "alpn_kc_syn_exc": float(pk_c[m_pos].sum()), "alpn_kc_syn_inh": float(pk_c[m_neg].sum()),
            "kc_mbon_edges": int(km_mask.sum()), "kc_mbon_syn": float(km_c.sum()),
        },
        "task1_alpn": {
            "n_alpn_zero_kc": int((alpn_tot_syn == 0).sum()),
            "n_alpn_zero_exc_kc": int((alpn_exc_syn == 0).sum()),
            "n_alpn_with_inh_kc": int((alpn_inh_syn > 0).sum()),
            "alpn_tot_syn_all685": dist_stats(alpn_tot_syn),
            "alpn_exc_syn_active302": dist_stats(alpn_exc_syn[alpn_exc_syn > 0]),
            "silent_630_684_syn_frac": float(alpn_tot_syn[630:].sum() / alpn_tot_syn.sum()),
            "silent_630_684_n_with_kc": int((alpn_tot_syn[630:] > 0).sum()),
            "alpn_kc_ipsi_edge_frac": alpn_kc_ipsi_edge_frac,
            "alpn_kc_ipsi_syn_frac": alpn_kc_ipsi_syn_frac,
            "root_id_monotonic": bool(np.all(np.diff(rids) > 0)),
            "lag1_corr_syn": lag1_syn,
            "lag1_corr_side": lag1_side,
            "breakdown_subclass_nt": alpn_breakdown,
            "kc_claw_exc_all": dist_stats(kc_claw_exc),
            "kc_claw_exc_olfactory_only": dist_stats(kc_claw_exc[kc_olf_mask]),
        },
        "task1_dcode": {
            "tot_syn": dist_stats(dcode_res["tot_syn"]),
            "exc_syn": dist_stats(dcode_res["exc_syn"]),
            "inh_syn": dist_stats(dcode_res["inh_syn"]),
            "dist_kc_tot": dist_stats(dcode_res["dist_kc_tot"]),
            "dist_kc_exc": dist_stats(dcode_res["dist_kc_exc"]),
            "one_hemi_alpn": dcode_res["one_hemi_alpn"],
            "both_hemi_alpn": dcode_res["both_hemi_alpn"],
            "pair_co": dcode_res["pair_co_stats"],
            "adj_d1_co": dcode_res["adj_d1_co_stats"],
            "x0_pairs": dcode_res["x0_pairs"],
            "by_group": {
                grp: {
                    "exc_syn": dist_stats([r["exc_syn"] for r in ch_rows if r["group"] == grp]),
                    "dist_kc_exc": dist_stats([r["dist_kc_exc"] for r in ch_rows if r["group"] == grp]),
                }
                for grp in ["d1_ON", "d1_OFF", "d2_ON", "d2_OFF"]
            },
            "zero_exc_channels": [r for r in ch_rows if r["exc_syn"] == 0],
            "worst_15_channels": sorted(ch_rows, key=lambda r: (r["exc_syn"], r["dist_kc_exc"]))[:15],
            "best_5_channels": sorted(ch_rows, key=lambda r: (-r["exc_syn"], -r["dist_kc_exc"]))[:5],
            "x0_channels": [r for r in ch_rows if r["near_x0"]],
        },
        "task1_dcodeP_100seeds": agg_seeds(dcodeP_seed_summaries, [
            "tot_syn_gini", "tot_syn_min", "tot_syn_max", "tot_syn_n_zero", "tot_syn_cv",
            "exc_syn_gini", "exc_syn_n_zero", "dist_kc_gini", "dist_kc_min", "dist_kc_max",
            "dist_kc_mean", "dist_kc_exc_mean", "one_hemi_alpn", "both_hemi_alpn",
            "adj_d1_co_mean", "adj_d1_co_zero", "pair_co_mean", "pair_co_zero",
        ]),
        "task1_dcodeP_specific": dcodeP_specific,
        "task1_nobrain_20seeds": agg_seeds(nobrain_seed_summaries, [
            "tot_syn_gini", "tot_syn_min", "tot_syn_max", "tot_syn_mean", "tot_syn_n_zero", "tot_syn_cv",
            "dist_kc_gini", "dist_kc_min", "dist_kc_max", "dist_kc_mean",
            "adj_d1_co_mean", "adj_d1_co_zero", "pair_co_mean", "pair_co_zero",
            "mbon_deg_gini", "mbon_deg_min", "mbon_deg_max",
            "mbon_syn_gini", "mbon_syn_min", "mbon_syn_max",
        ]),
        "task1_d1code_64ch": {
            "exc_syn": dist_stats(d1_res["exc_syn"]),
            "dist_kc_exc": dist_stats(d1_res["dist_kc_exc"]),
            "one_hemi_alpn": d1_res["one_hemi_alpn"],
            "both_hemi_alpn": d1_res["both_hemi_alpn"],
            "x0_ch": {
                "d1_ON_15": {"exc_syn": float(d1_res["exc_syn"][15]), "dist_kc_exc": int(d1_res["dist_kc_exc"][15])},
                "d1_ON_16": {"exc_syn": float(d1_res["exc_syn"][16]), "dist_kc_exc": int(d1_res["dist_kc_exc"][16])},
                "d1_OFF_47": {"exc_syn": float(d1_res["exc_syn"][47]), "dist_kc_exc": int(d1_res["dist_kc_exc"][47])},
                "d1_OFF_48": {"exc_syn": float(d1_res["exc_syn"][48]), "dist_kc_exc": int(d1_res["dist_kc_exc"][48])},
            },
        },
        "task2_kc_inputs": {
            "total_edges": int(to_kc_mask.sum()),
            "total_syn": tot_kc_all,
            "total_exc_syn": tot_kc_exc,
            "total_inh_syn": tot_kc_inh,
            "non_alpn_exc_frac": 1.0 - kc_in_cats["ALPN"]["frac_of_exc"],
            "non_alpn_non_kc_exc_frac": 1.0 - kc_in_cats["ALPN"]["frac_of_exc"] - kc_in_cats["KC_recurrent"]["frac_of_exc"],
            "non_alpn_inh_frac": 1.0 - kc_in_cats["ALPN"]["frac_of_inh"],
            "non_alpn_all_frac": 1.0 - kc_in_cats["ALPN"]["frac_of_all"],
            "by_category": kc_in_cats,
            "by_kc_subtype": kc_subtype_summary,
            "alpn_out_targets": alpn_out_targets,
            "top_2hop_alpn_x_kc": top_2hop_kc,
        },
        "task3_kc_mbon": {
            "mbon_kc_deg": dist_stats(mbon_kc_deg),
            "mbon_kc_syn": dist_stats(mbon_kc_syn),
            "kc_to_mbon_deg_real": dist_stats(kc_to_mbon_deg),
            "kc_to_mbon_deg_nobrain": dist_stats(kc_to_mbon_deg_nb),
            "kc_mbon_ipsi_edge_frac": kc_mbon_ipsi_edge_frac,
            "kc_mbon_ipsi_syn_frac": kc_mbon_ipsi_syn_frac,
            "mbon_inputs_all_categories": {
                k: {
                    "exc": v["exc"], "inh": v["inh"],
                    "frac_exc": v["exc"] / tot_mb_exc,
                    "frac_inh": v["inh"] / tot_mb_inh,
                    "frac_all": (v["exc"] + v["inh"]) / (tot_mb_exc + tot_mb_inh),
                }
                for k, v in sorted(mb_in_cats.items(), key=lambda x: -(x[1]["exc"] + x[1]["inh"]))
            },
            "nonkc_mbon_exc_frac": 1.0 - mb_in_cats["KC_plastic"]["exc"] / tot_mb_exc,
            "nonkc_mbon_inh_frac": 1.0,
            "nonkc_mbon_all_frac": 1.0 - mb_in_cats["KC_plastic"]["exc"] / (tot_mb_exc + tot_mb_inh),
            "rank_P_real_weighted": effective_rank_stats(P_real),
            "rank_P_nobrain_weighted": effective_rank_stats(nobrain_s0_P),
            "rank_P_real_binary": effective_rank_stats(P_real_bin),
            "rank_P_nobrain_binary": effective_rank_stats(P_nb_bin),
            "rank_P_real_rownorm": effective_rank_stats(P_real_rownorm),
            "rank_P_nobrain_rownorm": effective_rank_stats(P_nb_rownorm),
            "rank_2hop_ch_mbon_real": effective_rank_stats(M2_real),
            "rank_2hop_ch_mbon_nobrain": effective_rank_stats(M2_nb),
            "mbon_cosine_real_all": float(cos_real[iu_m].mean()),
            "mbon_cosine_real_same_hemi": float(cos_real[iu_m][same_side_m].mean()),
            "mbon_cosine_real_opp_hemi": float(cos_real[iu_m][~same_side_m].mean()),
            "mbon_cosine_nobrain_all": float(cos_nb[iu_m].mean()),
            "n_mbon_deg_lt_100": int((mbon_kc_deg < 100).sum()),
            "n_mbon_deg_lt_150": int((mbon_kc_deg < 150).sum()),
            "n_mbon_syn_lt_200": int((mbon_kc_syn < 200).sum()),
            "n_mbon_vis_kc_gt_50pct": int(sum(1 for r in mbon_rows if r["vis_kc_syn_frac"] > 0.5)),
            "n_mbon_nonkc_gt_50pct": int(sum(1 for r in mbon_rows if r["nonkc_tot_frac"] > 0.5)),
            "lowest_15_mbons": sorted(mbon_rows, key=lambda r: r["kc_deg"])[:15],
            "highest_10_mbons": sorted(mbon_rows, key=lambda r: -r["kc_deg"])[:10],
            "visual_dominated_mbons": sorted([r for r in mbon_rows if r["vis_kc_syn_frac"] > 0.2], key=lambda r: -r["vis_kc_syn_frac"]),
            "by_dom_kc_subtype": {},
        },
    }

    for g in KC_GROUPS:
        rs = [r for r in mbon_rows if r["dom_kc_subtype"] == g]
        if not rs:
            continue
        summary["task3_kc_mbon"]["by_dom_kc_subtype"][g] = {
            "n_mbon": len(rs),
            "types": sorted(set(r["cell_type"] for r in rs)),
            "tot_kc_syn": int(sum(r["kc_syn"] for r in rs)),
            "mean_kc_deg": float(np.mean([r["kc_deg"] for r in rs])),
            "mean_kc_syn": float(np.mean([r["kc_syn"] for r in rs])),
            "mean_dom_frac": float(np.mean([r["dom_kc_frac"] for r in rs])),
            "mean_nonkc_frac": float(np.mean([r["nonkc_tot_frac"] for r in rs])),
            "mean_dcode_ch_2hop": float(np.mean([r["n_dcode_ch_2hop"] for r in rs])),
        }

    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # =========================================================================
    # Print concise, comprehensive stdout report
    # =========================================================================
    print("=== TASK 1: ALPN->KC & dcode vs dcodeP vs NoBrain ===")
    t1a = summary["task1_alpn"]
    print(f"ALPNs total=685 | 0 KC syn: {t1a['n_alpn_zero_kc']} ({100*t1a['n_alpn_zero_kc']/685:.1f}%) | "
          f"0 exc KC syn: {t1a['n_alpn_zero_exc_kc']} ({100*t1a['n_alpn_zero_exc_kc']/685:.1f}%) | "
          f">0 inh KC syn: {t1a['n_alpn_with_inh_kc']}")
    print(f"ALPN->KC ipsi-hemisphere: {100*t1a['alpn_kc_ipsi_edge_frac']:.2f}% edges, {100*t1a['alpn_kc_ipsi_syn_frac']:.2f}% syn")
    print(f"ALPN root_id monotonic: {t1a['root_id_monotonic']} | lag-1 corr syn={t1a['lag1_corr_syn']:.3f}, side={t1a['lag1_corr_side']:.3f}")
    print(f"Silent tail ALPNs 630..684 (55 cells): {t1a['silent_630_684_n_with_kc']} have KC syn, "
          f"{100*t1a['silent_630_684_syn_frac']:.2f}% of all ALPN->KC synapses")
    print("\nALPN breakdown by (cell_sub_class : top_nt):")
    for k, v in t1a["breakdown_subclass_nt"].items():
        print(f"  {k:32s}: n={v['n_alpn']:3d}, with_kc={v['n_with_kc']:3d}, syn={v['tot_syn']:8.0f}, mean_syn={v['mean_syn']:6.1f}, mean_kcs={v['mean_kcs']:5.1f}")

    print("\nKC ALPN-claw counts (exc):")
    print("  All 5177 KCs:", {k: round(v, 2) for k, v in t1a["kc_claw_exc_all"].items() if k in ("mean", "sd", "gini", "min", "p10", "median", "p90", "max", "n_zero")})
    print("  Olfactory 4749 KCs:", {k: round(v, 2) for k, v in t1a["kc_claw_exc_olfactory_only"].items() if k in ("mean", "sd", "gini", "min", "p10", "median", "p90", "max", "n_zero")})

    d_syn = summary["task1_dcode"]["exc_syn"]
    d_kc = summary["task1_dcode"]["dist_kc_exc"]
    dp = summary["task1_dcodeP_100seeds"]
    nb = summary["task1_nobrain_20seeds"]
    print("\n126-channel coverage comparison (excitatory ALPN->KC):")
    print(f"  dcode (real)   : syn mean={d_syn['mean']:6.1f} sd={d_syn['sd']:6.1f} Gini={d_syn['gini']:.3f} [min={d_syn['min']:.0f}, med={d_syn['median']:.0f}, max={d_syn['max']:.0f}] n_zero={d_syn['n_zero']} | "
          f"KCs mean={d_kc['mean']:5.1f} Gini={d_kc['gini']:.3f} [min={d_kc['min']:.0f}, max={d_kc['max']:.0f}] | 1-hemi={summary['task1_dcode']['one_hemi_alpn']} 2-hemi={summary['task1_dcode']['both_hemi_alpn']}")
    print(f"  dcodeP (100sd) : syn Gini={dp['exc_syn_gini']['mean']:.3f}±{dp['exc_syn_gini']['sd']:.3f} n_zero={dp['exc_syn_n_zero']['mean']:.2f}±{dp['exc_syn_n_zero']['sd']:.2f} | "
          f"KCs mean={dp['dist_kc_exc_mean']['mean']:5.1f} Gini={dp['dist_kc_gini']['mean']:.3f}±{dp['dist_kc_gini']['sd']:.3f} | 1-hemi={dp['one_hemi_alpn']['mean']:.1f} 2-hemi={dp['both_hemi_alpn']['mean']:.1f}")
    print(f"  NoBrain (20sd) : syn mean={nb['tot_syn_mean']['mean']:6.1f} Gini={nb['tot_syn_gini']['mean']:.3f}±{nb['tot_syn_gini']['sd']:.3f} [min={nb['tot_syn_min']['mean']:.0f}, max={nb['tot_syn_max']['mean']:.0f}] n_zero=0 | "
          f"KCs mean={nb['dist_kc_mean']['mean']:5.1f} Gini={nb['dist_kc_gini']['mean']:.3f} [min={nb['dist_kc_min']['mean']:.0f}, max={nb['dist_kc_max']['mean']:.0f}]")

    print("\nPairwise channel co-sampling (KCs receiving exc inputs from BOTH channels):")
    print(f"  dcode   all pairs: mean={summary['task1_dcode']['pair_co']['mean']:.2f}, med={summary['task1_dcode']['pair_co']['median']:.1f}, n_zero={summary['task1_dcode']['pair_co']['n_zero']}/7875 ({100*summary['task1_dcode']['pair_co']['n_zero']/7875:.1f}%)")
    print(f"  dcode   adj d1   : mean={summary['task1_dcode']['adj_d1_co']['mean']:.2f}, med={summary['task1_dcode']['adj_d1_co']['median']:.1f}, n_zero={summary['task1_dcode']['adj_d1_co']['n_zero']}/62")
    print(f"  dcodeP  all pairs: mean={dp['pair_co_mean']['mean']:.2f}, n_zero={dp['pair_co_zero']['mean']:.1f}/7875 ({100*dp['pair_co_zero']['mean']/7875:.1f}%) | adj d1 mean={dp['adj_d1_co_mean']['mean']:.2f}, n_zero={dp['adj_d1_co_zero']['mean']:.1f}/62")
    print(f"  NoBrain all pairs: mean={nb['pair_co_mean']['mean']:.2f}, n_zero={nb['pair_co_zero']['mean']:.1f}/7875 | adj d1 mean={nb['adj_d1_co_mean']['mean']:.2f}, n_zero={nb['adj_d1_co_zero']['mean']:.1f}/62")
    print("  dcode x0 pair co-sampling:", summary["task1_dcode"]["x0_pairs"])

    print("\nWorst 15 dcode channels (sorted by exc_syn):")
    for r in summary["task1_dcode"]["worst_15_channels"]:
        print(f"  ch={r['ch']:3d} {r['group']:6s} x={r['x_desc']:17s} exc_syn={r['exc_syn']:5d} inh={r['inh_syn']:3d} KCs={r['dist_kc_exc']:3d} (L={r['dist_kc_left']:3d},R={r['dist_kc_right']:3d}) | {r['alpns']}")

    print("\nChannels near x=0 in dcode:")
    for r in summary["task1_dcode"]["x0_channels"]:
        print(f"  ch={r['ch']:3d} {r['group']:6s} x={r['x_desc']:17s} exc_syn={r['exc_syn']:5d} inh={r['inh_syn']:3d} KCs={r['dist_kc_exc']:3d} (L={r['dist_kc_left']:3d},R={r['dist_kc_right']:3d}) | {r['alpns']}")

    print("\nd1code (64ch x 10 ALPNs) summary:")
    d1s = summary["task1_d1code_64ch"]["exc_syn"]
    d1k = summary["task1_d1code_64ch"]["dist_kc_exc"]
    print(f"  exc_syn mean={d1s['mean']:.1f} Gini={d1s['gini']:.3f} [min={d1s['min']:.0f}, max={d1s['max']:.0f}] n_zero={d1s['n_zero']} | KCs mean={d1k['mean']:.1f} Gini={d1k['gini']:.3f} [min={d1k['min']:.0f}, max={d1k['max']:.0f}] | 1-hemi={summary['task1_d1code_64ch']['one_hemi_alpn']}")
    print("  d1code x=0 channels:", summary["task1_d1code_64ch"]["x0_ch"])

    print("\n=== TASK 2: Inputs to KCs ===")
    t2 = summary["task2_kc_inputs"]
    print(f"Total KC input syn={t2['total_syn']:.0f} (Exc={t2['total_exc_syn']:.0f}, Inh={t2['total_inh_syn']:.0f})")
    print(f"Non-ALPN fraction: Exc={100*t2['non_alpn_exc_frac']:.2f}% (non-ALPN & non-KC: {100*t2['non_alpn_non_kc_exc_frac']:.2f}%), "
          f"Inh={100*t2['non_alpn_inh_frac']:.2f}%, All={100*t2['non_alpn_all_frac']:.2f}%")
    for cname, v in sorted(t2["by_category"].items(), key=lambda x: -x[1]["tot_syn"]):
        print(f"  {cname:22s}: pre={v['n_pre_neurons']:5d} tgtKC={v['n_post_kcs']:4d} | exc={v['exc_syn']:8.0f} ({100*v['frac_of_exc']:5.2f}%) | inh={v['inh_syn']:7.0f} ({100*v['frac_of_inh']:5.2f}%) | all={100*v['frac_of_all']:5.2f}%")

    print("\nBy KC subtype:")
    for g, v in t2["by_kc_subtype"].items():
        print(f"  {g:10s} (n={v['n_kc']:4d}): w/ALPN={100*v['frac_with_alpn_exc']:5.1f}% claws={v['mean_alpn_claws_exc']:4.2f} | "
              f"ALPN={100*v['alpn_frac_of_exc']:5.1f}% KCrec={100*v['kc_rec_frac_of_exc']:5.1f}% VPN={100*v['vpn_frac_of_exc']:5.1f}% DAN={100*v['dan_frac_of_exc']:4.1f}% (of exc) | APL={100*v['apl_frac_of_inh']:5.1f}% (of inh)")

    print("\nWhere ALPN outputs go (KC-connected 319 vs KC-blind 366):")
    for lbl in ["all_alpn", "kc_connected_319", "kc_blind_366"]:
        d = t2["alpn_out_targets"][lbl]
        top3 = ", ".join(f"{k}:{100*v['frac']:.1f}%" for k, v in list(d["targets"].items())[:5])
        print(f"  {lbl:18s}: tot_out={d['total_out_syn']:9.0f} (exc={d['exc_out_syn']:8.0f}, inh={d['inh_out_syn']:7.0f}) | {top3}")

    print("\n=== TASK 3: KC -> MBON block & MBON non-KC inputs ===")
    t3 = summary["task3_kc_mbon"]
    print(f"KC->MBON ipsi-hemisphere: {100*t3['kc_mbon_ipsi_edge_frac']:.2f}% edges, {100*t3['kc_mbon_ipsi_syn_frac']:.2f}% syn")
    print(f"MBON KC in-degree: mean={t3['mbon_kc_deg']['mean']:.1f} sd={t3['mbon_kc_deg']['sd']:.1f} Gini={t3['mbon_kc_deg']['gini']:.3f} [min={t3['mbon_kc_deg']['min']:.0f}, med={t3['mbon_kc_deg']['median']:.0f}, max={t3['mbon_kc_deg']['max']:.0f}]")
    print(f"MBON KC synapses : mean={t3['mbon_kc_syn']['mean']:.1f} sd={t3['mbon_kc_syn']['sd']:.1f} Gini={t3['mbon_kc_syn']['gini']:.3f} [min={t3['mbon_kc_syn']['min']:.0f}, med={t3['mbon_kc_syn']['median']:.0f}, max={t3['mbon_kc_syn']['max']:.0f}]")
    print(f"NoBrain MBON deg : Gini={nb['mbon_deg_gini']['mean']:.3f} [min={nb['mbon_deg_min']['mean']:.0f}, max={nb['mbon_deg_max']['mean']:.0f}] | syn Gini={nb['mbon_syn_gini']['mean']:.3f} [min={nb['mbon_syn_min']['mean']:.0f}, max={nb['mbon_syn_max']['mean']:.0f}]")
    print(f"MBONs with deg<100: {t3['n_mbon_deg_lt_100']}, deg<150: {t3['n_mbon_deg_lt_150']}, syn<200: {t3['n_mbon_syn_lt_200']}, visKC>50%: {t3['n_mbon_vis_kc_gt_50pct']}, nonKC>50%: {t3['n_mbon_nonkc_gt_50pct']}")
    print(f"Effective rank (PR / eRank_var) of P (96x5177):")
    print(f"  Real weighted : PR={t3['rank_P_real_weighted']['pr']:.1f}, eRank_var={t3['rank_P_real_weighted']['erank_var']:.1f}, top5={100*t3['rank_P_real_weighted']['top5_var_frac']:.1f}%")
    print(f"  NoBrain wtd   : PR={t3['rank_P_nobrain_weighted']['pr']:.1f}, eRank_var={t3['rank_P_nobrain_weighted']['erank_var']:.1f}, top5={100*t3['rank_P_nobrain_weighted']['top5_var_frac']:.1f}%")
    print(f"  Real rownorm  : PR={t3['rank_P_real_rownorm']['pr']:.1f}, eRank_var={t3['rank_P_real_rownorm']['erank_var']:.1f} (vs NoBrain PR={t3['rank_P_nobrain_rownorm']['pr']:.1f})")
    print(f"  2-hop ch->MBON: Real PR={t3['rank_2hop_ch_mbon_real']['pr']:.1f} (top5={100*t3['rank_2hop_ch_mbon_real']['top5_var_frac']:.1f}%) vs NoBrain PR={t3['rank_2hop_ch_mbon_nobrain']['pr']:.1f} (top5={100*t3['rank_2hop_ch_mbon_nobrain']['top5_var_frac']:.1f}%)")
    print(f"  MBON KC-input cosine: Real same-hemi={t3['mbon_cosine_real_same_hemi']:.3f}, opp-hemi={t3['mbon_cosine_real_opp_hemi']:.3f} vs NoBrain={t3['mbon_cosine_nobrain_all']:.3f}")

    print("\nMBON inputs (all 96 MBONs combined):")
    for k, v in t3["mbon_inputs_all_categories"].items():
        print(f"  {k:22s}: exc={v['exc']:8.0f} ({100*v['frac_exc']:5.2f}%) | inh={v['inh']:7.0f} ({100*v['frac_inh']:5.2f}%) | all={100*v['frac_all']:5.2f}%")

    print("\nMBONs grouped by dominant KC subtype:")
    for g, v in t3["by_dom_kc_subtype"].items():
        print(f"  {g:8s}: n={v['n_mbon']:2d}, mean_deg={v['mean_kc_deg']:6.1f}, mean_syn={v['mean_kc_syn']:6.1f}, dom_share={100*v['mean_dom_frac']:5.1f}%, nonKC={100*v['mean_nonkc_frac']:5.1f}%, 2hop_ch={v['mean_dcode_ch_2hop']:5.1f}/126")

    print("\nLowest 15 MBONs by KC in-degree:")
    for r in t3["lowest_15_mbons"]:
        print(f"  m={r['mbon_idx']:2d} {r['side']:5s} {r['cell_type']:14s} deg={r['kc_deg']:4d} syn={r['kc_syn']:5d} dom={r['dom_kc_subtype']:6s}({100*r['dom_kc_frac']:4.0f}%) vis={100*r['vis_kc_syn_frac']:4.0f}% nonKC={100*r['nonkc_tot_frac']:4.0f}% (e={r['nonkc_exc']:4d},i={r['nonkc_inh']:4d}) 2hop_ch={r['n_dcode_ch_2hop']:3d}")

    print("\nVisual-KC dominated MBONs (>20% KCg-d / KCab-p):")
    for r in t3["visual_dominated_mbons"]:
        print(f"  m={r['mbon_idx']:2d} {r['side']:5s} {r['cell_type']:14s} deg={r['kc_deg']:4d} syn={r['kc_syn']:5d} vis={100*r['vis_kc_syn_frac']:5.1f}% (g-d={r['syn_KCg-d']}, ab-p={r['syn_KCab-p']}) kcs_w_alpn={r['kc_with_alpn_exc']:3d} 2hop_ch={r['n_dcode_ch_2hop']:3d}")


if __name__ == "__main__":
    main()
