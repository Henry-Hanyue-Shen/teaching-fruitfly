"""Logical/relational tasks over PAIRS of MNIST digit images, same circuit constraints.

Interface P (identical to the previous round's addition interface, portfolio/teachability/prep_pairs.py):
  each sample = (anchor image, partner image from the SAME split), random left/right orientation;
  ALPN channels 0..342 receive the left image's fixed z3-projection drive, 343..684 the right image's;
  frozen real ALPN->KC (gain 0.15, Shiu f-I) -> KC rates.  Only KC->MBON numeric weights learn; the
  decoder is a FIXED Gaussian 96 x C matrix (never trained).
Pair sets:
  U: partner uniformly random (seed 20261230 -> bit-identical construction to the previous addition run)
  B: partner of the same digit class with prob. 0.5 (balanced same/different), seed 20261233
Validation = the 6,000 validation anchors paired only with validation partners. Official test untouched.
Component tasks (left digit identity, left parity, ...) measure how much each digit survives the
split-half interface; they give an interface ceiling for the composed logical tasks.
"""
import sys, argparse
import torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from circuit_core import *

CACHE = f"{ROOT}/cache_inputs.pt"


def make_pairs(kind, x, y, tri, vali):
    if kind == "U":
        g = torch.Generator().manual_seed(20261230)
        partner = torch.empty(60000, dtype=torch.long)
        partner[tri] = tri[torch.randint(0, len(tri), (len(tri),), generator=g)]
        partner[vali] = vali[torch.randint(0, len(vali), (len(vali),), generator=g)]
        flip = torch.randint(0, 2, (60000,), generator=g).bool()
    else:
        g = torch.Generator().manual_seed(20261233)
        partner = torch.empty(60000, dtype=torch.long)
        for idx in (tri, vali):
            yy = y[idx]
            rand = idx[torch.randint(0, len(idx), (len(idx),), generator=g)]
            same = torch.rand(len(idx), generator=g) < 0.5
            by = {c: idx[yy == c] for c in range(10)}
            same_p = torch.stack([by[int(c)][torch.randint(0, len(by[int(c)]), (1,), generator=g)][0] for c in yy])
            partner[idx] = torch.where(same, same_p, rand)
        flip = torch.randint(0, 2, (60000,), generator=g).bool()
    xb = x[partner]
    left = torch.where(flip[:, None], xb[:, :343], x[:, :343])
    right = torch.where(flip[:, None], x[:, 343:], xb[:, 343:])
    a = torch.where(flip, y[partner], y); b = torch.where(flip, y, y[partner])
    return torch.cat([left, right], 1), a, b


def labels(task, a, b):
    if task == "left_digit": return a, 10
    if task == "right_digit": return b, 10
    if task == "left_parity": return a % 2, 2
    if task == "right_parity": return b % 2, 2
    if task == "xor_parity": return (a + b) % 2, 2          # odd(a) XOR odd(b)
    if task == "and_odd": return ((a % 2) & (b % 2)), 2
    if task == "or_odd": return ((a % 2) | (b % 2)), 2
    if task == "sum_mod10": return (a + b) % 10, 10
    if task == "sum19": return a + b, 19
    if task == "greater": return (a > b).long(), 2
    if task == "same": return (a == b).long(), 2
    if task == "both_small": return ((a < 5) & (b < 5)).long(), 2
    raise ValueError(task)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="U")
    ap.add_argument("--tasks", default="left_digit,right_digit,left_parity,right_parity,xor_parity,and_odd,or_odd,both_small,greater,sum_mod10,sum19")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--rewire", action="store_true"); ap.add_argument("--labels", default="true")
    ap.add_argument("--frozen", action="store_true"); ap.add_argument("--rule", default="adam")
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--group", default="main"); ap.add_argument("--out", default=f"{ROOT}/results/mnist_pairs.jsonl")
    ap.add_argument("--kc_mode", default="real")
    A = ap.parse_args()
    c = torch.load(CACHE, weights_only=False)
    x, y, tri, vali = c["x_pn"].float(), c["ytr"].long(), c["tri"].long(), c["vali"].long()
    u, a, b = make_pairs(A.pairs, x, y, tri, vali)
    W = mb()["W_pn_kc"].float()
    if A.kc_mode == "pnrewire":
        W = rewire_pn_kc(W)
    W = W.to(DEV)
    H = kc_rates(u, W).half()
    hl = (W[:, :343] != 0).any(1); hr = (W[:, 343:] != 0).any(1)
    print(f"pairs {A.pairs}: KCs with input from both halves {int((hl & hr).sum())}/5177, left-only {int((hl & ~hr).sum())}, right-only {int((~hl & hr).sum())}; KC active {float((H > 0).float().mean()):.4f}", flush=True)
    for seed in [int(s) for s in A.seeds.split(",")]:
        for t in A.tasks.split(","):
            yy, C = labels(t, a, b)
            maj = float(torch.bincount(yy[vali], minlength=C).max()) / len(vali)
            tag = f"{A.group}|{t}|pairs{A.pairs}|{A.kc_mode}|{'rewire' if A.rewire else 'real_kcmbon'}|{A.labels}|{A.rule}|{'frozen' if A.frozen else 'plastic'}|s{seed}"
            train_M(H[tri], yy[tri], H[vali], yy[vali], C, 20270100 + seed, epochs=A.epochs, lr=A.lr, seed=seed,
                    rule=A.rule, labels=A.labels, rewire=A.rewire, frozen=A.frozen, tag=tag, out=A.out,
                    extra=dict(group=A.group, task=t, pairs=A.pairs, kc_mode=A.kc_mode, interface="mnist_pair_splithalf",
                               majority_baseline=maj))


if __name__ == "__main__":
    main()
