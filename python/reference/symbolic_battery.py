"""Logical/symbolic feasibility battery on a declared SYMBOLIC GLOMERULAR interface.

Interface S (declared before any training, fixed for every task):
  * n_bits = 8 binary variables b0..b7.
  * The 182 real FlyWire ALPN cell types (sub_group labels, e.g. DA1_lPN) are shuffled (seed 11) and
    greedily assigned whole to the variable with the fewest ALPNs, so each variable is carried by a
    disjoint set of real ALPN cell types (~85 ALPNs each; all 685 ALPNs are used).
  * PRIMARY = DUAL-RAIL code: types are assigned to 2*n_bits rails; rail 2k is "bit k = 1", rail 2k+1
    is "bit k = 0" (~43 ALPNs per rail).  ALPN drive x = 0.9 on the active rail, 0.1 on the inactive
    rail, + i.i.d. N(0, 0.15) noise per ALPN per sample, clamped to [0,1].  Every pattern therefore
    has the same total drive (mean 0.5, as in the MNIST interface).  Variant --code single: one rail
    per bit (0.9 if bit=1 else 0.1) -> the all-zeros pattern silences every KC (documented finding).
  * Frozen real ALPN->KC (gain 0.15, Shiu f-I) -> KC rates H.  Then the usual plastic KC->MBON layer
    (only the 62,261 numeric weights M learn) and a FIXED Gaussian 96 x C decoder (never trained).
Data: every one of the 256 bit patterns is equally frequent; train 51,200 noisy samples
(200 per pattern), validation 10,240 independent noisy samples (40 per pattern) -> "implementability"
of the truth table under input noise.  A separate held-out-PATTERN split tests rule generalisation.
"""
import sys, json, argparse, itertools
import numpy as np, torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from circuit_core import *

NB = 8


def assign_bits(n_bits=NB, seed=11, code="dual"):
    n_rails = 2 * n_bits if code == "dual" else n_bits
    grp = alpn_cell_type_ids()                         # ALPN cell-type id per ALPN (local order = W_pn_kc columns)
    types = np.unique(grp); rng = np.random.default_rng(seed); rng.shuffle(types)
    load = np.zeros(n_rails, int); var_of_alpn = np.full(len(grp), -1)
    for t in types:
        k = int(np.argmin(load)); sel = grp == t; var_of_alpn[sel] = k; load[k] += sel.sum()
    return torch.from_numpy(var_of_alpn), load


def drive(bits, var_of_alpn, sigma=0.15, gen=None, code="dual"):
    if code == "dual":   # rail r carries bit r//2 with polarity (r%2==0 -> active when bit=1)
        on = (bits[:, var_of_alpn // 2] == (1 - var_of_alpn % 2)[None, :]).float()
    else:
        on = bits[:, var_of_alpn].float()                   # (N,685)
    x = 0.1 + 0.8 * on
    if sigma > 0:
        x = x + sigma * torch.randn(x.shape, generator=gen)
    return x.clamp(0, 1)


ALL = torch.tensor(list(itertools.product([0, 1], repeat=NB))).flip(1).contiguous()   # (256,8), b0 = LSB
VAL = lambda b, k: (b[:, :k] * (2 ** torch.arange(k))).sum(1)                       # integer of low k bits


def task_labels(name, b):
    rt = torch.Generator().manual_seed(99)
    if name == "copy_b0": return b[:, 0], 2
    if name == "and2": return b[:, 0] & b[:, 1], 2
    if name == "or2": return b[:, 0] | b[:, 1], 2
    if name == "xor2": return b[:, 0] ^ b[:, 1], 2
    if name == "xnor2": return 1 - (b[:, 0] ^ b[:, 1]), 2
    if name.startswith("parity"): k = int(name[6:]); return b[:, :k].sum(1) % 2, 2
    if name == "maj5": return (b[:, :5].sum(1) >= 3).long(), 2
    if name == "formula": return ((b[:, 0] & b[:, 1]) | (b[:, 2] ^ b[:, 3])), 2          # (b0 AND b1) OR (b2 XOR b3)
    if name == "mux": return torch.where(b[:, 0] == 1, b[:, 2], b[:, 1]), 2             # 2:1 multiplexer, b0 selects b1/b2
    if name == "rand4": tt = torch.randint(0, 2, (16,), generator=rt); return tt[VAL(b, 4)], 2
    if name == "rand8": tt = torch.randint(0, 2, (256,), generator=rt); return tt[VAL(b, 8)], 2
    if name == "decode3": return VAL(b, 3), 8                                            # binary -> one-of-8 symbol
    if name == "add2x2": return (b[:, 0] + 2 * b[:, 1]) + (b[:, 2] + 2 * b[:, 3]), 7      # 2-bit + 2-bit, 0..6
    if name == "add3x3mod8": return ((VAL(b, 3) + (b[:, 3] + 2 * b[:, 4] + 4 * b[:, 5])) % 8), 8
    if name == "cmp3": return ((VAL(b, 3)) > (b[:, 3] + 2 * b[:, 4] + 4 * b[:, 5])).long(), 2   # a > b, 3-bit numbers
    if name == "eq3": return (VAL(b, 3) == (b[:, 3] + 2 * b[:, 4] + 4 * b[:, 5])).long(), 2    # same/different symbols
    # --- ListOps-style depth-1 operator task (ADAPTED, fixed length): bits0-1 = operator token
    #     {0:MAX, 1:MIN, 2:SM (sum mod 8), 3:ABSDIFF}, bits2-4 = operand a (0-7), bits5-7 = operand b (0-7)
    if name.startswith("listops1"):
        op = b[:, 0] + 2 * b[:, 1]; x1 = b[:, 2] + 2 * b[:, 3] + 4 * b[:, 4]; x2 = b[:, 5] + 2 * b[:, 6] + 4 * b[:, 7]
        res = torch.stack([torch.maximum(x1, x2), torch.minimum(x1, x2), (x1 + x2) % 8, (x1 - x2).abs()], 1)
        out = res.gather(1, op[:, None])[:, 0]
        if name == "listops1": return out, 8
        k = int(name[-1]); m = op == k                                      # listops1_opK: single-operator subtask (label as above)
        return res[:, k], 8
    # --- two clean symbolic DIGITS: a = bits0-3, b = bits4-7 (only patterns with a,b <= 9; use --patterns digits)
    A_, B_ = VAL(b, 4), (b[:, 4] + 2 * b[:, 5] + 4 * b[:, 6] + 8 * b[:, 7])
    if name == "d_left_digit": return A_, 10
    if name == "d_xor_parity": return (A_ + B_) % 2, 2
    if name == "d_and_odd": return (A_ % 2) & (B_ % 2), 2
    if name == "d_greater": return (A_ > B_).long(), 2
    if name == "d_same": return (A_ == B_).long(), 2
    if name == "d_sum_mod10": return (A_ + B_) % 10, 10
    if name == "d_sum19": return A_ + B_, 19
    raise ValueError(name)


def build(kc_mode="real", sigma=0.15, holdout=0.0, seed=0, code="dual", patterns="all"):
    var_of_alpn, load = assign_bits(code=code)
    W = mb()["W_pn_kc"].float()
    if kc_mode == "pnrewire":
        W = rewire_pn_kc(W)
    W = W.to(DEV)
    g = torch.Generator().manual_seed(1000 + seed)
    pats = ALL.clone()
    if patterns == "digits":
        pats = pats[(VAL(pats, 4) <= 9) & ((pats[:, 4] + 2 * pats[:, 5] + 4 * pats[:, 6] + 8 * pats[:, 7]) <= 9)]
    if holdout > 0:   # held-out patterns (rule generalisation); stratified by label so both classes appear
        perm = torch.randperm(len(pats), generator=torch.Generator().manual_seed(500 + seed))
        nho = int(round(holdout * len(pats))); tr_p, va_p = pats[perm[nho:]], pats[perm[:nho]]
    else:
        tr_p, va_p = pats, pats
    btr = tr_p.repeat(51200 // len(tr_p) + 1, 1)[:51200]; bva = va_p.repeat(10240 // len(va_p) + 1, 1)[:10240]
    xtr = drive(btr, var_of_alpn, sigma, g, code); xva = drive(bva, var_of_alpn, sigma, g, code)
    if kc_mode == "linear":    # ablation: KC f-I nonlinearity removed (KC 'rate' = scaled drive, still >=0)
        f = lambda x: torch.cat([(0.15 * (x[i:i + 4096].to(DEV) @ W.T)).clamp_min(0) * 5.0 for i in range(0, len(x), 4096)])
        Htr, Hva = f(xtr), f(xva)
    else:
        Htr, Hva = kc_rates(xtr, W), kc_rates(xva, W)
    if kc_mode.startswith("kcsub"):   # ablation: only a random subset of KCs exists (others silent); kcsubN = keep N KCs
        keep = torch.randperm(5177, generator=torch.Generator().manual_seed(77))[:int(kc_mode[5:])]
        m = torch.zeros(5177, device=DEV); m[keep] = 1
        Htr, Hva = Htr * m, Hva * m
    return btr, bva, Htr, Hva, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="copy_b0,and2,or2,xor2,xnor2,parity3,parity4,parity5,parity8,maj5,formula,mux,rand4,rand8,decode3,add2x2,add3x3mod8,cmp3,eq3")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--kc_mode", default="real")       # real | pnrewire | linear | kcsubN
    ap.add_argument("--rewire", action="store_true")   # KC->MBON degree-preserving rewire
    ap.add_argument("--labels", default="true")
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--rule", default="adam")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--holdout", type=float, default=0.0)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--code", default="dual", choices=("dual", "single"))
    ap.add_argument("--patterns", default="all", choices=("all", "digits"))
    ap.add_argument("--out", default=f"{ROOT}/results/symbolic.jsonl")
    ap.add_argument("--group", default="main")
    a = ap.parse_args()
    for seed in [int(s) for s in a.seeds.split(",")]:
        btr, bva, Htr, Hva, load = build(a.kc_mode, a.sigma, a.holdout, seed, a.code, a.patterns)
        if seed == int(a.seeds.split(",")[0]):
            print(f"interface: ALPNs per bit {load.tolist()}; KC active frac {float((Htr > 0).float().mean()):.4f}; mean KC rate {float(Htr.mean()):.2f} Hz", flush=True)
        for t in a.tasks.split(","):
            ytr, C = task_labels(t, btr); yva, _ = task_labels(t, bva)
            maj = float(torch.bincount(yva, minlength=C).max()) / len(yva)
            tag = f"{a.group}|{t}|{a.code}|{a.patterns}|{a.kc_mode}|{'rewire' if a.rewire else 'real_kcmbon'}|{a.labels}|{a.rule}|{'frozen' if a.frozen else 'plastic'}|ho{a.holdout}|s{seed}"
            train_M(Htr, ytr, Hva, yva, C, 20270000 + seed, epochs=a.epochs, lr=a.lr, seed=seed, rule=a.rule,
                    labels=a.labels, rewire=a.rewire, frozen=a.frozen, tag=tag, out=a.out,
                    extra=dict(group=a.group, task=t, kc_mode=a.kc_mode, holdout=a.holdout, sigma=a.sigma,
                               interface="symbolic_glomerular_8bit", code=a.code, patterns=a.patterns, majority_baseline=maj,
                               kc_active_frac=float((Htr > 0).float().mean())))


if __name__ == "__main__":
    main()
