#!/usr/bin/env python3
"""Verify 2-hop channel->KC->MBON reachability, MBON hemisphere bilateralism,
KC->MBON compartment overlap, and dcodeP seed0/seed1 specifics (numpy only)."""
import csv
import json
import os
import sys
import numpy as np

sys.path.insert(0, "/tmp/hshen14_fruitfly_fullbrain_20261231/pyexp")
import fb_core  # noqa: E402
from analyze_connectome import KC_GROUPS, kc_subtype_group, gini, dist_stats, CALC_JSON  # noqa: E402

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    meta = fb_core.load_meta()
    mb, _, _ = fb_core.old_mb_sets(meta)
    e = np.load(f"{fb_core.DER}/edges.npz")
    pre, post, cnt, sgn = e["pre"].astype(np.int64), e["post"].astype(np.int64), e["cnt"].astype(np.float64), e["sgn"].astype(np.int8)

    N = len(meta["root_id"])
    alpn, kc, mbon = mb["alpn"], mb["kc"], mb["mbon"]
    A, K, M = len(alpn), len(kc), len(mbon)
    cls = np.zeros(N, np.int8); cls[alpn] = 1; cls[kc] = 2; cls[mbon] = 3
    apos = -np.ones(N, np.int64); apos[alpn] = np.arange(A)
    kpos = -np.ones(N, np.int64); kpos[kc] = np.arange(K)
    mpos = -np.ones(N, np.int64); mpos[mbon] = np.arange(M)

    alpn_is_left = meta["side"][alpn] == "left"
    kc_is_left = meta["side"][kc] == "left"
    mbon_is_left = meta["side"][mbon] == "left"

    pk = (cls[pre] == 1) & (cls[post] == 2)
    pk_a, pk_k, pk_c, pk_s = apos[pre[pk]], kpos[post[pk]], cnt[pk], sgn[pk]
    W_pos = np.zeros((A, K))
    np.add.at(W_pos, (pk_a[pk_s > 0], pk_k[pk_s > 0]), pk_c[pk_s > 0])

    km = (cls[pre] == 2) & (cls[post] == 3)
    km_k, km_m, km_c = kpos[pre[km]], mpos[post[km]], cnt[km]
    P_real = np.zeros((M, K))
    np.add.at(P_real, (km_m, km_k), km_c)

    # 1. Bilateral vs Ipsilateral MBONs
    with open(os.path.join(OUT_DIR, "mbon_summary.csv")) as f:
        mrows = list(csv.DictReader(f))
    ipsi = np.array([float(r["ipsi_kc_syn_frac"]) for r in mrows])
    print("=== 1. MBON hemisphere structure ===")
    print(f"MBONs with >=95% ipsilateral KC syn: {int((ipsi >= 0.95).sum())}/96")
    print(f"MBONs with 80-95% ipsilateral KC syn: {int(((ipsi >= 0.80) & (ipsi < 0.95)).sum())}/96")
    print(f"MBONs bilateral (<80% ipsi): {int((ipsi < 0.80).sum())}/96")
    bilat = [r for r in mrows if float(r["ipsi_kc_syn_frac"]) < 0.80]
    print("Bilateral MBON types:", sorted(set(r["cell_type"] for r in bilat)), f"(n={len(bilat)})")

    # 2. 2-hop channel->KC->MBON reachability under dcode, Balanced 1L+1R, and NoBrain
    def reach_stats(W_ch_kc_bin, P_bin):
        # [M, C] bool: does MBON m receive >=1 KC that receives >=1 exc ALPN of channel c?
        R = (P_bin @ W_ch_kc_bin.T) > 0  # [M, C]
        ch_per_mbon = R.sum(axis=1)
        mbon_per_ch = R.sum(axis=0)
        return ch_per_mbon, mbon_per_ch

    C_dcode = np.zeros((126, K), dtype=np.float64)
    for c in range(126):
        C_dcode[c] = (W_pos[5*c:5*c+5].sum(axis=0) > 0).astype(np.float64)
    P_bin = (P_real > 0).astype(np.float64)
    ch_pm_real, mb_pc_real = reach_stats(C_dcode, P_bin)

    # Balanced 1L+1R
    alpn_exc = W_pos.sum(axis=1)
    L_s = np.nonzero((alpn_exc > 0) & alpn_is_left)[0]
    R_s = np.nonzero((alpn_exc > 0) & (~alpn_is_left))[0]
    L_s = L_s[np.argsort(-alpn_exc[L_s])]; R_s = R_s[np.argsort(-alpn_exc[R_s])]
    bal = [[int(L_s[i]), int(R_s[125 - i])] for i in range(126)]
    rem = sorted(list(L_s[126:]) + list(R_s[126:]), key=lambda a: -alpn_exc[a])
    cs = np.array([sum(alpn_exc[a] for a in ls) for ls in bal])
    for a in rem:
        cm = int(np.argmin(cs)); bal[cm].append(int(a)); cs[cm] += alpn_exc[a]
    C_bal = np.zeros((126, K), dtype=np.float64)
    for c in range(126):
        C_bal[c] = (W_pos[bal[c]].sum(axis=0) > 0).astype(np.float64)
    ch_pm_bal, mb_pc_bal = reach_stats(C_bal, P_bin)

    # NoBrain s0
    rng = np.random.default_rng(9000)
    ix = np.stack([rng.choice(A, 7, replace=False) for _ in range(K)])
    Wpk_nb = np.zeros((A, K)); np.add.at(Wpk_nb, (ix.ravel(), np.repeat(np.arange(K), 7)), 1.0)
    C_nb = np.zeros((126, K), dtype=np.float64)
    for c in range(126):
        C_nb[c] = (Wpk_nb[5*c:5*c+5].sum(axis=0) > 0).astype(np.float64)
    pos_nb = rng.choice(M * K, len(km_c), replace=False)
    P_nb_bin = np.zeros((M, K)); P_nb_bin[pos_nb // K, pos_nb % K] = 1.0
    ch_pm_nb, mb_pc_nb = reach_stats(C_nb, P_nb_bin)

    print("\n=== 2. 2-hop ch -> KC -> MBON reachability ===")
    for name, cpm, mpc in [("dcode (real)", ch_pm_real, mb_pc_real),
                           ("Balanced 1L+1R (real)", ch_pm_bal, mb_pc_bal),
                           ("NoBrain s0", ch_pm_nb, mb_pc_nb)]:
        print(f"  {name:22s}: ch/MBON mean={cpm.mean():5.1f} [min={cpm.min():3d}, med={np.median(cpm):5.1f}, max={cpm.max():3d}] / 126 | "
              f"MBON/ch mean={mpc.mean():4.1f} [min={mpc.min():2d}, med={np.median(mpc):4.1f}, max={mpc.max():2d}] / 96 (n_zero_ch={int((mpc==0).sum())})")

    print("\n2-hop MBON reachability of x~0 channels in dcode (out of 96 MBONs):")
    for c in [15, 16, 47, 48, 78, 79, 80, 109, 110, 111]:
        # Count L and R MBONs reached
        reached = ((P_bin @ C_dcode[c]) > 0)
        nL = int((reached & mbon_is_left).sum())
        nR = int((reached & (~mbon_is_left)).sum())
        print(f"  ch={c:3d}: reaches {int(reached.sum()):2d}/96 MBONs (L={nL:2d}/48, R={nR:2d}/48)")

    # 3. Check dcodeP seeds 0 and 1 from summary.json
    summ = json.load(open(os.path.join(OUT_DIR, "summary.json")))
    print("\n=== 3. dcodeP seed 0 and seed 1 specifics ===")
    for sk in ("seed0", "seed1"):
        sp = summ["task1_dcodeP_specific"][sk]
        print(f"  dcodeP {sk}: exc_syn Gini={sp['exc_syn']['gini']:.3f}, n_zero={sp['exc_syn']['n_zero']}, "
              f"KC Gini={sp['dist_kc_exc']['gini']:.3f}, 1-hemi={sp['one_hemi_alpn']}, "
              f"adj_d1_zero={sp['adj_d1_co']['n_zero']}/62, pair_zero={sp['pair_co']['n_zero']}/7875")
        print(f"    x~0 exc_syn: {sp['x0_exc_syn']}")
        print(f"    x~0 dist_kc: {sp['x0_dist_kc_exc']}")

    # 4. Check total KC->MBON synapse distribution across the 35 MBON types vs global-z imbalance
    kc_syn = np.array([int(r["kc_syn"]) for r in mrows], dtype=np.float64)
    kc_deg = np.array([int(r["kc_deg"]) for r in mrows], dtype=np.float64)
    nk_inh = np.array([int(r["nonkc_inh"]) for r in mrows], dtype=np.float64)
    nk_exc = np.array([int(r["nonkc_exc"]) for r in mrows], dtype=np.float64)
    print("\n=== 4. Top-10 vs Bottom-20 MBON concentration ===")
    ord_s = np.argsort(-kc_syn)
    print(f"Top 10 MBONs carry {100*kc_syn[ord_s[:10]].sum()/kc_syn.sum():.1f}% of all KC->MBON synapses (top 20: {100*kc_syn[ord_s[:20]].sum()/kc_syn.sum():.1f}%)")
    print(f"Bottom 24 MBONs (25%) carry {100*kc_syn[ord_s[-24:]].sum()/kc_syn.sum():.1f}% of all KC->MBON synapses")
    print(f"MBONs where nonKC_inh > kc_syn: {int((nk_inh > kc_syn).sum())}/96")
    print(f"MBONs where nonKC_inh > 0.5 * kc_syn: {int((nk_inh > 0.5 * kc_syn).sum())}/96")

    # 5. Check top-20 glomeruli/ALPNs driving the max channels in dcode
    print("\n=== 5. Top 5 dcode channels ===")
    for r in summ["task1_dcode"]["best_5_channels"]:
        print(f"  ch={r['ch']:3d} {r['group']:6s} x={r['x_desc']:17s} exc_syn={r['exc_syn']:5d} KCs={r['dist_kc_exc']:3d} (L={r['dist_kc_left']:3d},R={r['dist_kc_right']:3d}) | {r['alpns']}")

    # 6. Check per-group (d1_ON, d1_OFF, d2_ON, d2_OFF) stats in dcode
    print("\n=== 6. dcode stats by channel group ===")
    for grp, gstats in summ["task1_dcode"]["by_group"].items():
        es = gstats["exc_syn"]; ks = gstats["dist_kc_exc"]
        print(f"  {grp:6s}: syn mean={es['mean']:6.1f} Gini={es['gini']:.3f} [min={es['min']:4.0f}, max={es['max']:5.0f}] n_zero={es['n_zero']} | KCs mean={ks['mean']:5.1f} Gini={ks['gini']:.3f} [min={ks['min']:3.0f}, max={ks['max']:3.0f}]")


if __name__ == "__main__":
    main()
