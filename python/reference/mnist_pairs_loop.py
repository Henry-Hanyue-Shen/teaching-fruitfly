"""Does a REAL second nonlinear stage make image-level logical composition feasible?

Same pair interface / frozen ALPN->KC / fixed Gaussian decoder as logic_mnist_pairs.py.  Adds real
FlyWire v783 recurrent edges, unrolled for T steps of rate settling (exploratory rate-model choice):
  loop=mm : MBON->MBON (1,343 signed edges, all 96 MBONs)
            g_ff = H M^T ;  r_0 = f(g_ff) ;  r_{t+1} = f(g_ff + r_t Q^T)          (t < T)
  loop=mk : MBON->KC (10,474 signed edges) feedback, then the same KC->MBON synapses M again
            r_0 = f(H M^T) ; H_{t+1} = f(g_kc + r_t P^T) ; r_{t+1} = f(H_{t+1} M^T)
Sign constraint (Dale-like, stricter than round-2): Q = sign(W_real) * |Qmag|, Qmag >= 0 clamped, so the
extracted excitatory/inhibitory sign of every real edge is preserved during training; topology masks fixed.
Init: real counts * W_SYN*TAU_SYN/1000 (same scale as all other matrices) * loop_gain (fixed constant).
Plastic: M (62,261) and, unless --loop_frozen, the loop magnitudes (+1,343 = +2.2% for mm).
Controls: --loop_frozen (loop present, real weights, not plastic), --loop_rewire (targets permuted per source
neuron, same signed weight multiset), --loop none (= base circuit through this code path).
"""
import sys, argparse, json, time
import torch, torch.nn.functional as F
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from circuit_core import *
from mnist_pairs_battery import make_pairs, labels, CACHE

SC = W_SYN * TAU_SYN / 1000.0


def rewire_rows(W, seed=2468):
    """Permute each presynaptic neuron's (column's) postsynaptic targets; same out-degree and weights."""
    return rewire_kc_mbon(W, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", default="mm", choices=("none", "mm", "mk"))
    ap.add_argument("--T", type=int, default=3)
    ap.add_argument("--loop_gain", type=float, default=1.0)
    ap.add_argument("--loop_frozen", action="store_true"); ap.add_argument("--loop_rewire", action="store_true")
    ap.add_argument("--pairs", default="U"); ap.add_argument("--tasks", default="xor_parity,and_odd,sum_mod10,left_digit")
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--labels", default="true"); ap.add_argument("--group", default="loop")
    ap.add_argument("--out", default=f"{ROOT}/results/loop.jsonl")
    A = ap.parse_args()
    c = torch.load(CACHE, weights_only=False)
    x, y, tri, vali = c["x_pn"].float(), c["ytr"].long(), c["tri"].long(), c["vali"].long()
    u, a, b = make_pairs(A.pairs, x, y, tri, vali)
    G = mb(); Wpn = G["W_pn_kc"].float().to(DEV)
    U = u.to(DEV); Gkc = 0.15 * (U @ Wpn.T)                       # KC feed-forward drive (frozen)
    Hk = lif_rate(Gkc)
    if A.loop == "mm":
        d = np.load(f"{DATA}/mb_graph.npz", allow_pickle=True)
        idx = np.where(d["sub_kind"] == 3)[0]; pm = {v: i for i, v in enumerate(idx)}
        Wl = torch.zeros(96, 96)
        for p_, q_, w_ in zip(d["mbon_mbon_pre"], d["mbon_mbon_post"], d["mbon_mbon_w"]):
            Wl[pm[q_], pm[p_]] += float(w_)
    elif A.loop == "mk":
        d = np.load(f"{DATA}/mb_graph.npz", allow_pickle=True)
        im = {v: i for i, v in enumerate(np.where(d["sub_kind"] == 3)[0])}; ik = {v: i for i, v in enumerate(np.where(d["sub_kind"] == 2)[0])}
        Wl = torch.zeros(5177, 96)
        for p_, q_, w_ in zip(d["mbon_kc_pre"], d["mbon_kc_post"], d["mbon_kc_w"]):
            Wl[ik[q_], im[p_]] += float(w_)
    if A.loop != "none":
        if A.loop_rewire:
            Wl = rewire_rows(Wl)
        Lsign = torch.sign(Wl).to(DEV); Lmask = Lsign != 0
        print(f"loop {A.loop}: {int(Lmask.sum())} edges ({int((Lsign < 0).sum())} inhibitory), T={A.T}, gain={A.loop_gain}", flush=True)
    for seed in [int(s) for s in A.seeds.split(",")]:
        for t in A.tasks.split(","):
            torch.manual_seed(seed); t0 = time.time()
            yy, C = labels(t, a, b); yy = yy.to(DEV)
            if A.labels == "shuffle":
                ytr_all = yy.clone(); ytr_all[tri.to(DEV)] = yy[tri.to(DEV)][torch.randperm(len(tri), generator=torch.Generator().manual_seed(777)).to(DEV)]
            else:
                ytr_all = yy
            M0 = (G["W_kc_mbon"].float() * SC).to(DEV); mask = M0 != 0
            M = torch.nn.Parameter(M0.clone())
            params = [M]
            if A.loop != "none":
                Qm = torch.nn.Parameter((Wl.abs() * SC * A.loop_gain).to(DEV))
                if not A.loop_frozen:
                    params.append(Qm)

            def mbon(idx, M, Qm=None):
                h = Hk[idx]; gff = h @ M.T; r = lif_rate(gff)
                if A.loop == "mm":
                    Q = Lsign * Qm
                    for _ in range(A.T):
                        r = lif_rate(gff + r @ Q.T)
                elif A.loop == "mk":
                    P = Lsign * Qm
                    for _ in range(A.T):
                        h2 = lif_rate(Gkc[idx] + r @ P.T); r = lif_rate(h2 @ M.T)
                return r

            Qarg = Qm if A.loop != "none" else None
            trd, vad = tri.to(DEV), vali.to(DEV)
            with torch.no_grad():
                r0 = torch.cat([mbon(trd[i:i + 4096], M, Qarg) for i in range(0, len(trd), 4096)])
                mu = r0.mean(0, keepdim=True); sd = r0.std(0, unbiased=False, keepdim=True); s = sd.clamp_min(max(float(sd.median()), 1e-3))
                R = gauss_readout(C, 20270100 + seed).to(DEV)
                R = R / max(float((((r0[:4096] - mu) / s) @ R).std()), 1e-6)
                n_sil = int((sd < 1e-3).sum()); mean_rate = float(r0.mean()); del r0

            def evaluate():
                with torch.no_grad():
                    acc = 0
                    for i in range(0, len(vad), 4096):
                        lg = ((mbon(vad[i:i + 4096], M, Qarg) - mu) / s) @ R
                        acc += int((lg.argmax(1) == yy[vad[i:i + 4096]]).sum())
                    return acc / len(vad)
            pre = evaluate()
            opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=A.wd)
            nb = (len(trd) + 511) // 512
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, A.epochs * nb)
            trace = []; best = pre; best_ep = -1
            for ep in range(A.epochs):
                perm = trd[torch.randperm(len(trd), device=DEV)]; tl = 0.0
                for i in range(0, len(perm), 512):
                    idx = perm[i:i + 512]
                    lg = ((mbon(idx, M, Qarg) - mu) / s) @ R
                    loss = F.cross_entropy(lg, ytr_all[idx])
                    opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += float(loss.detach())
                    with torch.no_grad():
                        M.mul_(mask); M.clamp_(min=0.0)
                        if A.loop != "none":
                            Qm.mul_(Lmask); Qm.clamp_(min=0.0)
                va = evaluate(); trace.append(dict(ep=ep, val_acc=va, train_loss=tl / nb))
                if va > best:
                    best, best_ep = va, ep
            maj = float(torch.bincount(yy[vad], minlength=C).max()) / len(vad)
            rec = dict(group=A.group, task=t, pairs=A.pairs, loop=A.loop, T=A.T, loop_gain=A.loop_gain, loop_frozen=A.loop_frozen,
                       loop_rewire=A.loop_rewire, labels=A.labels, seed=seed, epochs=A.epochs, lr=A.lr,
                       n_trainable=int(mask.sum()) + (int(Lmask.sum()) if (A.loop != "none" and not A.loop_frozen) else 0),
                       pre_val_acc=pre, best_val_acc=best, best_ep=best_ep, final_val_acc=trace[-1]["val_acc"],
                       n_silent_mbon_init=n_sil, init_mean_mbon_rate=mean_rate, majority_baseline=maj, trace=trace,
                       secs=round(time.time() - t0, 1))
            print(f"[{A.group}|{t}|{A.loop}|T{A.T}|g{A.loop_gain}|{'frozenloop' if A.loop_frozen else 'plasticloop'}|{'rewire' if A.loop_rewire else 'real'}|{A.labels}|s{seed}] "
                  f"pre {pre:.4f} -> best {best:.4f} (ep {best_ep}) final {trace[-1]['val_acc']:.4f} init_rate {mean_rate:.1f} silent {n_sil} {rec['secs']}s", flush=True)
            with open(A.out, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
