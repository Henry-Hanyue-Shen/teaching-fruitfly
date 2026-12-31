"""Build the deterministic input interface for the teachability experiment.

Input: standardized wavelet-scattering zcat?  We use the single z3 scattering view
(1953-d, cached by the prior pipeline) -> fixed Gaussian projection (seed 3000) to the
685 ALPN channels -> train-split z-score -> sigmoid -> ALPN drive in [0,1].
Then the frozen real ALPN->KC connectome (FlyWire v783, signed synapse counts, Shiu
steady-state LIF f-I rate) gives KC rates H (60000 x 5177).  H is the fixed input to
the plastic KC->MBON layer and is cached to avoid recomputation.

Only train-split statistics are used at every step.  No test data are loaded.
"""
import sys, time
import numpy as np
import torch
sys.path.insert(0, "work/pylibs")
sys.path.insert(0, "work")
from flylib import *

DEV = "cuda"
OUT = "work/teachability/cache_inputs.pt"


def lif_rate_safe(g, eps=0.02):
    gp = g.clamp_min(THETA + eps)
    T = T_RFC + TAU_M * torch.log(gp / (gp - THETA))
    return torch.where(g > THETA, 1000.0 / T, torch.zeros_like(g))


def main():
    t0 = time.time()
    Xtr, ytr, _, _, tri_np, vali_np = load_mnist()
    tri = torch.from_numpy(tri_np).long(); vali = torch.from_numpy(vali_np).long()
    mb = load_mb(); Wpn = mb["W_pn_kc"].float().to(DEV)
    d = torch.load("work/data/scatter_feats.pt", map_location="cpu", weights_only=False)
    Z = d["z3"].float().to(DEV)
    P = (torch.randn(Z.shape[1], 685, generator=torch.Generator().manual_seed(3000)) / np.sqrt(Z.shape[1])).to(DEV)
    z = Z @ P
    zmu = z[tri.to(DEV)].mean(0, keepdim=True); zsd = z[tri.to(DEV)].std(0, keepdim=True).clamp_min(1e-6)
    x = torch.sigmoid((z - zmu) / zsd).half().cpu()
    print("x", x.shape, float(x.float().mean()), float(x.float().std()), "secs", round(time.time() - t0, 1), flush=True)
    del Z, z, P
    xd = x.float().to(DEV)
    H = []
    with torch.no_grad():
        for i in range(0, len(xd), 4096):
            H.append(lif_rate_safe(0.15 * (xd[i:i + 4096] @ Wpn.T)).half().cpu())
            if i % 16384 == 0:
                print("kc block", i, round(time.time() - t0, 1), flush=True)
    H = torch.cat(H)
    print("H_kc", H.shape, H.dtype, "active frac", float((H > 0).float().mean()), "mean rate", float(H.float().mean()), "secs", round(time.time() - t0, 1), flush=True)
    torch.save(dict(x_pn=x, H_kc=H, ytr=ytr, tri=tri, vali=vali), OUT)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
