#!/usr/bin/env python3
"""Deep-dive connectome diagnostics (numpy only):
  1. KC subtype mix per dcode channel + thermo/hygro VP PN skew + x=0 channel details
  2. Exact simulation of pnkc_shuf (XBrain control) & balanced 1L+1R exc-ALPN mapping vs dcode/dcodeP/NoBrain
  3. Detailed KC->KC subtype/hemisphere recurrence + APL / MB-C1 / DAN / LH inputs (Task 2)
  4. Full 35-type MBON table + centered effective rank of P and 2-hop ch->KC->MBON (Task 3)
  5. Detailed breakdown of Other_central inputs to KCs and MBONs + 2-hop ALPN->X->KC/MBON
"""
import csv
import json
import os
import sys
import numpy as np

sys.path.insert(0, "/tmp/hshen14_fruitfly_fullbrain_20261231/pyexp")
import fb_core  # noqa: E402
from analyze_connectome import (  # noqa: E402
    KC_GROUPS, kc_subtype_group, gini, dist_stats, eval_channel_mapping,
    effective_rank_stats, channel_info_dcode, CALC_JSON
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def centered_rank_stats(M):
    """Effective rank of row- and column-centered (and column-centered) matrix M."""
    Mc = M - M.mean(axis=1, keepdims=True)
    Mdc = Mc - Mc.mean(axis=0, keepdims=True)
    return {
        "row_centered": effective_rank_stats(Mc),
        "double_centered": effective_rank_stats(Mdc),
    }


def main():
    meta = fb_core.load_meta()
    mb, _, _ = fb_core.old_mb_sets(meta)
    e = np.load(f"{fb_core.DER}/edges.npz")
    pre = e["pre"].astype(np.int64)
    post = e["post"].astype(np.int64)
    cnt = e["cnt"].astype(np.float64)
    sgn = e["sgn"].astype(np.int8)
    x_grid = json.load(open(CALC_JSON))["x"]

    N = len(meta["root_id"])
    alpn, kc, mbon = mb["alpn"], mb["kc"], mb["mbon"]
    A, K, M = len(alpn), len(kc), len(mbon)
    cls = np.zeros(N, np.int8); cls[alpn] = 1; cls[kc] = 2; cls[mbon] = 3
    apos = -np.ones(N, np.int64); apos[alpn] = np.arange(A)
    kpos = -np.ones(N, np.int64); kpos[kc] = np.arange(K)
    mpos = -np.ones(N, np.int64); mpos[mbon] = np.arange(M)

    kc_grps = np.array([kc_subtype_group(ct) for ct in meta["cell_type"][kc]], dtype=object)
    kc_grp_idx = np.array([KC_GROUPS.index(g) for g in kc_grps], dtype=np.int64)
    kc_is_left = meta["side"][kc] == "left"
    alpn_is_left = meta["side"][alpn] == "left"
    mbon_is_left = meta["side"][mbon] == "left"

    pk_mask = (cls[pre] == 1) & (cls[post] == 2)
    pk_a, pk_k, pk_c, pk_s = apos[pre[pk_mask]], kpos[post[pk_mask]], cnt[pk_mask], sgn[pk_mask]
    W_pos = np.zeros((A, K)); W_neg = np.zeros((A, K))
    np.add.at(W_pos, (pk_a[pk_s > 0], pk_k[pk_s > 0]), pk_c[pk_s > 0])
    np.add.at(W_neg, (pk_a[pk_s < 0], pk_k[pk_s < 0]), pk_c[pk_s < 0])
    W_tot = W_pos + W_neg

    km_mask = (cls[pre] == 2) & (cls[post] == 3)
    km_k, km_m, km_c = kpos[pre[km_mask]], mpos[post[km_mask]], cnt[km_mask]
    P_real = np.zeros((M, K))
    np.add.at(P_real, (km_m, km_k), km_c)

    # -------------------------------------------------------------------------
    # 1. KC subtype mix per dcode channel (from dcode_channels.csv logic)
    # -------------------------------------------------------------------------
    dcode_lists = [list(range(5 * c, 5 * c + 5)) for c in range(126)]
    dres = eval_channel_mapping(W_pos, W_neg, kc_grp_idx, kc_is_left, alpn_is_left, dcode_lists)
    ch_meta = channel_info_dcode(x_grid)

    # Global KC subtype mix of all ALPN->KC synapses
    tot_by_grp = np.array([W_pos[:, kc_grp_idx == gi].sum() for gi in range(len(KC_GROUPS))])
    print("=== 1. KC subtype mix across ALPN->KC and per dcode channel ===")
    print("Global ALPN->KC exc synapse share by KC subtype:")
    for gi, g in enumerate(KC_GROUPS):
        print(f"  {g:10s}: {tot_by_grp[gi]:9.0f} ({100*tot_by_grp[gi]/tot_by_grp.sum():5.2f}%)")

    # Per-channel subtype fractions (among channels with >= 100 exc syn)
    grp_syn = dres["kc_grp_syn"]  # [126, 6]
    tot_syn_c = grp_syn.sum(axis=1)
    nz_c = tot_syn_c > 0
    fracs = np.zeros_like(grp_syn)
    fracs[nz_c] = grp_syn[nz_c] / tot_syn_c[nz_c, None]
    print("\nPer-channel KC subtype synapse share (across 123 channels with >0 syn):")
    for gi, g in enumerate(KC_GROUPS):
        f = fracs[nz_c, gi]
        print(f"  {g:10s}: mean={100*f.mean():5.1f}% sd={100*f.std():5.1f}% [min={100*f.min():5.1f}%, med={100*np.median(f):5.1f}%, max={100*f.max():5.1f}%]")

    print("\nChannels with >15% non-canonical (KCg-d / KCab-p / KCg-other) or >50% KCapbp:")
    for c in range(126):
        if tot_syn_c[c] == 0:
            continue
        vis_f = fracs[c, 3] + fracs[c, 4] + fracs[c, 5]
        apbp_f = fracs[c, 2]
        if vis_f > 0.10 or apbp_f > 0.50 or ch_meta[c]["near_x0"]:
            tag = " [x~0]" if ch_meta[c]["near_x0"] else ""
            print(f"  ch={c:3d} {ch_meta[c]['group']:6s} x={ch_meta[c]['x_desc']:17s} syn={tot_syn_c[c]:5.0f} | "
                  f"g-m={100*fracs[c,0]:4.1f}% ab={100*fracs[c,1]:4.1f}% apbp={100*fracs[c,2]:4.1f}% "
                  f"g-d={100*fracs[c,3]:4.1f}% ab-p={100*fracs[c,4]:4.1f}%{tag}")

    # Check dcode x=0 channel percentile ranks
    exc_syn = dres["exc_syn"]
    dist_kc = dres["dist_kc_exc"]
    print("\ndcode x~0 channels percentile rank (among 126 channels) & exact (79,110) co-sampling:")
    ch_kc = dres["ch_kc_exc"]
    print(f"  co-sampling (d2_ON_79, d2_OFF_110) at x=0: {int((ch_kc[79] & ch_kc[110]).sum())} KCs")
    print(f"  co-sampling (d2_ON_78, d2_ON_79): {int((ch_kc[78] & ch_kc[79]).sum())}, (d2_ON_79, d2_ON_80): {int((ch_kc[79] & ch_kc[80]).sum())}")
    for c in [15, 16, 47, 48, 78, 79, 80, 109, 110, 111]:
        pct_s = 100.0 * np.mean(exc_syn <= exc_syn[c])
        pct_k = 100.0 * np.mean(dist_kc <= dist_kc[c])
        print(f"  ch={c:3d} {ch_meta[c]['group']:6s} x={ch_meta[c]['x_desc']:17s} syn={exc_syn[c]:5.0f} (p{pct_s:4.1f}) KCs={dist_kc[c]:3d} (p{pct_k:4.1f}) L={dres['dist_kc_left'][c]:3d} R={dres['dist_kc_right'][c]:3d}")

    # Count channels below thresholds
    print("\ndcode channel thresholds (out of 126):")
    for thr in [0, 50, 200, 500]:
        print(f"  exc_syn <= {thr:3d}: {int((exc_syn <= thr).sum()):3d} channels")
    for thr in [0, 5, 20, 50]:
        print(f"  dist_kc_exc <= {thr:2d}: {int((dist_kc <= thr).sum()):3d} channels")

    # -------------------------------------------------------------------------
    # 2. Simulate pnkc_shuf (exact XBrain('pnkc_shuf')) & balanced 1L+1R exc-ALPN
    # -------------------------------------------------------------------------
    print("\n=== 2. Comparing dcode vs dcodeP vs pnkc_shuf vs balanced-ALPN vs NoBrain ===")
    pnkc_stats = []
    for seed in range(20):
        rng = np.random.default_rng(5000 + seed)
        pre_shuf = pk_a[rng.permutation(len(pk_a))]
        # Note: in XBrain('pnkc_shuf'), pre[pk] is permuted, while sgn[pk] stays attached to the edge!
        # WAIT: check tcore2.py! `pre[pk] = pre[pk][rng.permutation(len(pk))]` — sgn is NOT permuted (so the 273 inh edges keep sgn=-1, tiny 0.2%).
        Wp_s = np.zeros((A, K)); Wn_s = np.zeros((A, K))
        np.add.at(Wp_s, (pre_shuf[pk_s > 0], pk_k[pk_s > 0]), pk_c[pk_s > 0])
        np.add.at(Wn_s, (pre_shuf[pk_s < 0], pk_k[pk_s < 0]), pk_c[pk_s < 0])
        rs = eval_channel_mapping(Wp_s, Wn_s, kc_grp_idx, kc_is_left, alpn_is_left, dcode_lists)
        # Note: in pnkc_shuf, an ALPN now reaches BOTH hemispheres of KCs! So compute 1-hemi by dist_kc_left/right!
        kc_1hemi = int(np.sum((rs["dist_kc_exc"] > 0) & ((rs["dist_kc_left"] == 0) | (rs["dist_kc_right"] == 0))))
        pnkc_stats.append({
            "syn_gini": gini(rs["exc_syn"]), "syn_zero": int((rs["exc_syn"] == 0).sum()),
            "kc_gini": gini(rs["dist_kc_exc"]), "kc_mean": float(rs["dist_kc_exc"].mean()),
            "kc_1hemi": kc_1hemi,
            "pair_zero_frac": rs["pair_co_stats"]["n_zero"] / 7875.0,
            "pair_mean": rs["pair_co_stats"]["mean"],
            "adj_d1_zero": rs["adj_d1_co_stats"]["n_zero"],
            "adj_d1_mean": rs["adj_d1_co_stats"]["mean"],
        })
    print(f"pnkc_shuf (20 seeds): syn Gini={np.mean([r['syn_gini'] for r in pnkc_stats]):.3f}, n_zero={np.mean([r['syn_zero'] for r in pnkc_stats]):.1f}, "
          f"KC mean={np.mean([r['kc_mean'] for r in pnkc_stats]):.1f} Gini={np.mean([r['kc_gini'] for r in pnkc_stats]):.3f}, "
          f"KC 1-hemi={np.mean([r['kc_1hemi'] for r in pnkc_stats]):.1f}, "
          f"pair_zero={100*np.mean([r['pair_zero_frac'] for r in pnkc_stats]):.1f}%, pair_mean={np.mean([r['pair_mean'] for r in pnkc_stats]):.2f}, "
          f"adj_d1_zero={np.mean([r['adj_d1_zero'] for r in pnkc_stats]):.1f}/62")

    # Compute kc-level 1-hemi for dcode and dcodeP too (since 98% ipsi, nearly identical to alpn-level)
    dcode_kc_1hemi = int(np.sum((dres["dist_kc_exc"] > 0) & ((dres["dist_kc_left"] == 0) | (dres["dist_kc_right"] == 0))))
    dcode_kc_dom90 = int(np.sum((dres["dist_kc_exc"] > 0) & (np.maximum(dres["dist_kc_left"], dres["dist_kc_right"]) / np.maximum(dres["dist_kc_exc"], 1) >= 0.9)))
    print(f"dcode KC-level hemisphere skew: 100% single-hemi={dcode_kc_1hemi}/126, >=90% single-hemi={dcode_kc_dom90}/126")

    # Proposed connectome-aware balanced 1L+1R mapping (using ONLY exc KC-connected ALPNs!)
    alpn_exc = W_pos.sum(axis=1)
    left_exc = np.nonzero((alpn_exc > 0) & alpn_is_left)[0]
    right_exc = np.nonzero((alpn_exc > 0) & (~alpn_is_left))[0]
    print(f"\nExc KC-connected ALPNs: total={len(left_exc)+len(right_exc)} (Left={len(left_exc)}, Right={len(right_exc)})")
    print(f"  Exc ALPNs with >=200 KC syn: Left={int((alpn_exc[left_exc]>=200).sum())}, Right={int((alpn_exc[right_exc]>=200).sum())}")
    # Greedy load-balanced assignment: sort left and right descending by exc_syn; assign 1L+1R (or all 302 greedy balanced) across 126 channels
    L_sorted = left_exc[np.argsort(-alpn_exc[left_exc])]
    R_sorted = right_exc[np.argsort(-alpn_exc[right_exc])]
    # Option A: top 126 L + top 126 R paired high-with-low (2 ALPNs/ch, 1L+1R)
    bal_lists = [[int(L_sorted[i]), int(R_sorted[125 - i])] for i in range(126)]
    # Add remaining exc ALPNs (50 left) greedily to channels with smallest current exc_syn
    rem = list(L_sorted[126:]) + list(R_sorted[126:])
    rem.sort(key=lambda a: -alpn_exc[a])
    cur_syn = np.array([sum(alpn_exc[a] for a in ls) for ls in bal_lists])
    for a in rem:
        cmin = int(np.argmin(cur_syn))
        bal_lists[cmin].append(int(a))
        cur_syn[cmin] += alpn_exc[a]
    rbal = eval_channel_mapping(W_pos, W_neg, kc_grp_idx, kc_is_left, alpn_is_left, bal_lists)
    print(f"Balanced 1L+1R (all 302 exc ALPNs, 2-3/ch): syn mean={rbal['exc_syn'].mean():.1f} Gini={gini(rbal['exc_syn']):.3f} "
          f"[min={rbal['exc_syn'].min():.0f}, max={rbal['exc_syn'].max():.0f}] n_zero={int((rbal['exc_syn']==0).sum())} | "
          f"KCs mean={rbal['dist_kc_exc'].mean():.1f} Gini={gini(rbal['dist_kc_exc']):.3f} [min={rbal['dist_kc_exc'].min()}, max={rbal['dist_kc_exc'].max()}] | "
          f"1-hemi={rbal['one_hemi_alpn']}, 2-hemi={rbal['both_hemi_alpn']} | "
          f"pair_zero={rbal['pair_co_stats']['n_zero']}/7875 ({100*rbal['pair_co_stats']['n_zero']/7875:.1f}%), pair_mean={rbal['pair_co_stats']['mean']:.2f}, adj_d1_zero={rbal['adj_d1_co_stats']['n_zero']}/62")

    # Export reproducible balanced 1L+1R channel->ALPN-position mapping (zero topology change)
    with open(os.path.join(OUT_DIR, "balanced_1L1R_map.json"), "w") as f:
        json.dump({
            "description": "126-channel balanced 1L+1R assignment over all 302 exc KC-connected ALPN positions (0..684 in fb_core.old_mb_sets order); pure connectome, no data used.",
            "chan_to_alpn_pos": bal_lists,
            "stats": {
                "exc_syn_gini": gini(rbal["exc_syn"]),
                "exc_syn_min": float(rbal["exc_syn"].min()),
                "exc_syn_median": float(np.median(rbal["exc_syn"])),
                "exc_syn_max": float(rbal["exc_syn"].max()),
                "dist_kc_exc_gini": gini(rbal["dist_kc_exc"]),
                "dist_kc_exc_min": int(rbal["dist_kc_exc"].min()),
                "dist_kc_exc_max": int(rbal["dist_kc_exc"].max()),
                "n_zero": 0,
                "one_hemi_alpn": int(rbal["one_hemi_alpn"]),
                "pair_co_zero": int(rbal["pair_co_stats"]["n_zero"]),
                "adj_d1_co_zero": int(rbal["adj_d1_co_stats"]["n_zero"]),
            },
        }, f, indent=2)

    # -------------------------------------------------------------------------
    # 3. Task 2 deep dive: KC->KC subtype/hemisphere + APL / MB-C1 / DAN inputs
    # -------------------------------------------------------------------------
    print("\n=== 3. Task 2 deep dive: KC->KC, APL, MB-C1, DANs, Other_central ===")
    kk = (cls[pre] == 2) & (cls[post] == 2)
    kk_pre = kpos[pre[kk]]; kk_post = kpos[post[kk]]; kk_c = cnt[kk]
    same_sub_kk = kc_grp_idx[kk_pre] == kc_grp_idx[kk_post]
    same_hemi_kk = kc_is_left[kk_pre] == kc_is_left[kk_post]
    print(f"KC->KC: edges={kk.sum()}, syn={kk_c.sum():.0f} | same-subtype={100*kk_c[same_sub_kk].sum()/kk_c.sum():.2f}% syn | same-hemi={100*kk_c[same_hemi_kk].sum()/kk_c.sum():.2f}% syn")

    # Inputs to APL, DPM, MB-C1
    for name in ["APL", "DPM", "MB-C1"]:
        uids = np.nonzero(meta["cell_type"] == name)[0]
        m_in = np.isin(post, uids)
        tot = cnt[m_in].sum()
        by_src = {}
        for u, c_, s_ in zip(pre[m_in], cnt[m_in], sgn[m_in]):
            if cls[u] == 1: k = f"ALPN({'+' if s_>0 else '-'})"
            elif cls[u] == 2: k = "KC(+)"
            elif cls[u] == 3: k = f"MBON({'+' if s_>0 else '-'})"
            elif meta["cell_class"][u] == "DAN": k = "DAN(+)"
            elif meta["cell_type"][u] in ("APL", "DPM", "MB-C1"): k = meta["cell_type"][u]
            else: k = f"{meta['super_class'][u]}:{meta['cell_class'][u]}({'+' if s_>0 else '-'})"
            by_src[k] = by_src.get(k, 0.0) + c_
        top5 = ", ".join(f"{k}:{100*v/tot:.1f}%" for k, v in sorted(by_src.items(), key=lambda x: -x[1])[:6])
        print(f"  Inputs to {name:5s} (n={len(uids)}, tot_in={tot:8.0f}): {top5}")

    # Top 2-hop ALPN -> X -> KC (where X is neither ALPN nor KC)
    fa = cls[pre] == 1
    to_kc = cls[post] == 2
    alpn_to_x_exc = np.bincount(post[fa & (sgn > 0)], weights=cnt[fa & (sgn > 0)], minlength=N)
    alpn_to_x_inh = np.bincount(post[fa & (sgn < 0)], weights=cnt[fa & (sgn < 0)], minlength=N)
    x_to_kc_exc = np.bincount(pre[to_kc & (sgn > 0)], weights=cnt[to_kc & (sgn > 0)], minlength=N)
    x_to_kc_inh = np.bincount(pre[to_kc & (sgn < 0)], weights=cnt[to_kc & (sgn < 0)], minlength=N)
    inter = np.nonzero((cls == 0) & ((alpn_to_x_exc + alpn_to_x_inh) > 0) & ((x_to_kc_exc + x_to_kc_inh) > 0))[0]
    print(f"\nNon-KC/ALPN/MBON 2-hop intermediates (ALPN -> X -> KC): n={len(inter)} neurons, total X->KC syn={float((x_to_kc_exc[inter]+x_to_kc_inh[inter]).sum()):.0f}")
    # Group by cell_type
    by_ct = {}
    for u in inter:
        ct = meta["cell_type"][u] or meta["cell_class"][u] or "untyped"
        d = by_ct.setdefault(ct, [0, 0.0, 0.0, 0.0, 0.0])
        d[0] += 1; d[1] += alpn_to_x_exc[u]; d[2] += alpn_to_x_inh[u]; d[3] += x_to_kc_exc[u]; d[4] += x_to_kc_inh[u]
    for ct, v in sorted(by_ct.items(), key=lambda kv: -(kv[1][3] + kv[1][4]))[:12]:
        print(f"  {ct:16s} (n={v[0]:2d}): ALPN->X=(+{v[1]:6.0f}, -{v[2]:5.0f}) | X->KC=(+{v[3]:6.0f}, -{v[4]:6.0f})")

    # -------------------------------------------------------------------------
    # 4. Task 3 deep dive: All 35 MBON types + centered effective rank + MBON->MBON
    # -------------------------------------------------------------------------
    print("\n=== 4. Task 3 deep dive: MBON types, compartments, centered rank, non-KC inputs ===")
    with open(os.path.join(OUT_DIR, "mbon_summary.csv")) as f:
        mrows = list(csv.DictReader(f))
    by_type = {}
    for r in mrows:
        by_type.setdefault(r["cell_type"], []).append(r)
    print(f"Total MBON cell_types: {len(by_type)}")
    print(f"  {'cell_type':15s} {'n(L/R)':7s} {'NT':4s} {'dom_KC':7s} {'dom%':5s} {'deg_mean':8s} {'syn_mean':8s} {'nonKC%':6s} {'recInh':6s} {'2hopCh':6s}")
    for ct, rs in sorted(by_type.items(), key=lambda kv: np.mean([int(r["kc_deg"]) for r in kv[1]])):
        nL = sum(1 for r in rs if r["side"] == "left")
        nR = sum(1 for r in rs if r["side"] == "right")
        nts = sorted(set({"acetylcholine": "ACh", "gaba": "GABA", "glutamate": "Glu"}.get(r["top_nt"], r["top_nt"]) for r in rs))
        dom = rs[0]["dom_kc_subtype"]
        domf = 100 * np.mean([float(r["dom_kc_frac"]) for r in rs])
        degm = np.mean([int(r["kc_deg"]) for r in rs])
        synm = np.mean([int(r["kc_syn"]) for r in rs])
        nkf = 100 * np.mean([float(r["nonkc_tot_frac"]) for r in rs])
        rinh = np.mean([int(r["mbon_rec_inh"]) for r in rs])
        ch2 = np.mean([int(r["n_dcode_ch_2hop"]) for r in rs])
        print(f"  {ct:15s} {len(rs):2d}({nL}/{nR}) {'/'.join(nts):8s} {dom:7s} {domf:5.1f} {degm:8.1f} {synm:8.1f} {nkf:6.1f} {rinh:6.1f} {ch2:6.1f}")

    # Centered effective rank of P and 2-hop M2 (Real vs NoBrain)
    rng = np.random.default_rng(9000)
    ix = np.stack([rng.choice(A, 7, replace=False) for _ in range(K)])
    ww = rng.choice(pk_c, (K, 7)).astype(np.float64)
    Wpk_nb = np.zeros((A, K)); np.add.at(Wpk_nb, (ix.ravel(), np.repeat(np.arange(K), 7)), ww.ravel())
    pos_nb = rng.choice(M * K, len(km_c), replace=False)
    P_nb = np.zeros((M, K)); np.add.at(P_nb, (pos_nb // K, pos_nb % K), rng.choice(km_c, len(km_c)))

    C_mat = np.zeros((126, A))
    for c in range(126):
        C_mat[c, 5 * c : 5 * c + 5] = 1.0
    M2_real = P_real @ (W_pos.T @ C_mat.T)
    M2_nb = P_nb @ (Wpk_nb.T @ C_mat.T)
    M2_bal = P_real @ (W_pos.T @ np.array([np.eye(A)[ls].sum(0) for ls in bal_lists]).T)

    # Row-normalize M2 to remove MBON degree scale (measures pure subspace/compartment redundancy!)
    M2_real_rn = M2_real / np.maximum(np.linalg.norm(M2_real, axis=1, keepdims=True), 1e-12)
    M2_nb_rn = M2_nb / np.maximum(np.linalg.norm(M2_nb, axis=1, keepdims=True), 1e-12)

    print("\nCentered effective rank (DC-removed PR / eRank_var):")
    for lbl, mat in [
        ("P_real (96x5177)", P_real),
        ("P_nobrain (96x5177)", P_nb),
        ("P_real rownorm", P_real / np.maximum(np.linalg.norm(P_real, axis=1, keepdims=True), 1e-12)),
        ("P_nobrain rownorm", P_nb / np.maximum(np.linalg.norm(P_nb, axis=1, keepdims=True), 1e-12)),
        ("2-hop M2_real (96x126)", M2_real),
        ("2-hop M2_nobrain (96x126)", M2_nb),
        ("2-hop M2_real rownorm", M2_real_rn),
        ("2-hop M2_nobrain rownorm", M2_nb_rn),
        ("2-hop M2_balanced (96x126)", M2_bal),
    ]:
        cr = centered_rank_stats(mat)
        rc = cr["row_centered"]; dc = cr["double_centered"]
        print(f"  {lbl:28s} | row-ctr PR={rc['pr']:5.1f} eRank={rc['erank_var']:5.1f} | dbl-ctr PR={dc['pr']:5.1f} eRank={dc['erank_var']:5.1f} top5={100*dc['top5_var_frac']:4.1f}%")

    # Top presynaptic cell_types in Other_central targeting MBONs
    to_mb = cls[post] == 3
    nonkc_mb = to_mb & (cls[pre] != 2)
    top_mb_src = {}
    for u, c_, s_ in zip(pre[nonkc_mb], cnt[nonkc_mb], sgn[nonkc_mb]):
        k = (meta["cell_class"][u] or meta["super_class"][u], meta["cell_type"][u] or "untyped", "+" if s_ > 0 else "-")
        top_mb_src[k] = top_mb_src.get(k, 0.0) + c_
    print("\nTop 15 non-KC presynaptic cell_types -> MBON:")
    for k, v in sorted(top_mb_src.items(), key=lambda x: -x[1])[:15]:
        print(f"  {str(k):45s}: {v:7.0f}")


if __name__ == "__main__":
    main()
