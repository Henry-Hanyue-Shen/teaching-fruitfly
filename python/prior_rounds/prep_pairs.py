"""Stronger symbolic task: two-digit addition modulo 10, with a new fixed PAIR interface.

Fixed interface definition (pre-specified before training):
- for each sample index i pair it with a random partner j from the same split (val uses
  only val partners; train only train partners), with a random orientation (a,b) vs (b,a);
- the 685 ALPN channels are split: the first 343 channels receive the left digit's fixed
  z3-projection drive, the remaining 342 receive the right digit's drive;
- frozen ALPN->KC Shiu f-I -> KC rates H_pair (same W_pn_kc, same gain 0.15);
- label = (a + b) mod 10.
Only the KC->MBON numeric weights are then trained against a fixed 96x10 decoder.
"""
import sys, time
import numpy as np
import torch
sys.path.insert(0, "work")
from flylib import THETA, TAU_M, T_RFC, load_mb
DEV = "cuda"


def lif_rate_safe(g, eps=0.02):
    gp = g.clamp_min(THETA + eps)
    T = T_RFC + TAU_M * torch.log(gp / (gp - THETA))
    return torch.where(g > THETA, 1000.0 / T, torch.zeros_like(g))


def main():
    t0 = time.time()
    c = torch.load("work/teachability/cache_inputs.pt", weights_only=False)
    x = c["x_pn"].float(); y = c["ytr"].long(); tri = c["tri"].long(); vali = c["vali"].long()
    g = torch.Generator().manual_seed(20261230)
    partner = torch.empty(60000, dtype=torch.long)
    partner[tri] = tri[torch.randint(0, len(tri), (len(tri),), generator=g)]
    partner[vali] = vali[torch.randint(0, len(vali), (len(vali),), generator=g)]
    xb = x[partner]
    flip = torch.randint(0, 2, (60000,), generator=g).bool()
    left = torch.where(flip[:, None], xb[:, :343], x[:, :343])
    right = torch.where(flip[:, None], x[:, 343:], xb[:, 343:])
    u = torch.cat([left, right], 1).to(DEV)          # (60000, 685)
    ypair = ((y + y[partner]) % 10).long()
    Wpn = load_mb()["W_pn_kc"].float().to(DEV)
    Hs = []
    with torch.no_grad():
        for i in range(0, len(u), 4096):
            Hs.append(lif_rate_safe(0.15 * (u[i:i + 4096] @ Wpn.T)).half().cpu())
    H = torch.cat(Hs)
    print("H_pair", H.shape, "active", float((H > 0).float().mean()), "mean", float(H.float().mean()), "secs", round(time.time() - t0, 1), flush=True)
    torch.save(dict(H_kc=H, ypair=ypair, tri=tri, vali=vali), "work/teachability/cache_inputs_pairs.pt")
    print("saved cache_inputs_pairs.pt", flush=True)


if __name__ == "__main__":
    main()
