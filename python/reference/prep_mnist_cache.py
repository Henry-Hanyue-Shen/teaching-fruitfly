"""Rebuild the frozen MNIST->ALPN->KC interface from raw MNIST (the ~700 MB cache is not committed).

Identical recipe to portfolio/teachability/prep_inputs.py + test_eval_once.py:
COM-centre -> kymatio Scattering2D(J=3,L=8) -> train-split z-score, clamp +-10 -> fixed Gaussian
projection (seed 3000) 1953->685 -> train-split z-score -> sigmoid = ALPN drive x in [0,1]
-> frozen FlyWire ALPN->KC (gain 0.15, Shiu f-I) -> KC rates H (60000x5177).
Verification: the shipped ckpt_gauss0_adam.pt must reproduce 97.00% validation on the rebuilt H.
Official test images are NOT processed here.
"""
import sys, time, json
import numpy as np, torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kymatio.scattering2d.frontend.torch_frontend import ScatteringTorch2D as Scattering2D
from connectome_lib import load_mnist, load_mb, com_shift_from_ref
from circuit_core import lif_rate, DEV, ROOT

OUT = f"{ROOT}/cache_inputs.pt"
CK = os.environ.get("FRUITFLY_GAUSS0_CKPT", f"{ROOT}/ckpt_gauss0_adam.pt")  # prior-round checkpoint (not committed)


def main():
    t0 = time.time()
    Xtr, ytr, _, _, tri_np, vali_np = load_mnist()
    tri = torch.from_numpy(tri_np).long(); vali = torch.from_numpy(vali_np).long()
    S = Scattering2D(J=3, shape=(28, 28), L=8).to(DEV)
    Fs = []
    with torch.no_grad():
        for i in range(0, 60000, 512):
            xb = com_shift_from_ref(Xtr[i:i + 512].float().to(DEV) / 255.0)
            yb = S(xb[:, None]); Fs.append(yb.reshape(len(yb), -1).half())
    Fs = torch.cat(Fs).float()
    mu = Fs[tri.to(DEV)].mean(0, keepdim=True); sd = Fs[tri.to(DEV)].std(0, keepdim=True).clamp_min(1e-6)
    Z = ((Fs - mu) / sd).clamp(-10, 10).half().float()
    print("z3", Z.shape, round(time.time() - t0, 1), flush=True)
    P = (torch.randn(Z.shape[1], 685, generator=torch.Generator().manual_seed(3000)) / np.sqrt(Z.shape[1])).to(DEV)
    z = Z @ P
    zmu = z[tri.to(DEV)].mean(0, keepdim=True); zsd = z[tri.to(DEV)].std(0, keepdim=True).clamp_min(1e-6)
    x = torch.sigmoid((z - zmu) / zsd).half()
    Wpn = load_mb()["W_pn_kc"].float().to(DEV)
    H = torch.cat([lif_rate(0.15 * (x[i:i + 4096].float() @ Wpn.T)).half() for i in range(0, 60000, 4096)])
    ck = torch.load(CK, map_location=DEV, weights_only=False)
    with torch.no_grad():
        r = lif_rate(H[vali.to(DEV)].float() @ ck["M"].float().to(DEV).T)
        lg = ((r - ck["mu"].to(DEV)) / ck["s"].to(DEV)) @ ck["R"].to(DEV)
        va = float((lg.argmax(1).cpu() == ytr[vali]).float().mean())
    print("VERIFY gauss0 ckpt val acc on rebuilt H:", va, "(expected 0.9700)", flush=True)
    torch.save(dict(x_pn=x.cpu(), H_kc=H.cpu(), ytr=ytr, tri=tri, vali=vali, verify_val_gauss0=va), OUT)
    json.dump(dict(verify_val_gauss0=va, kc_active_frac=float((H > 0).float().mean()), kc_mean_rate=float(H.float().mean())),
              open(OUT.replace(".pt", "_verify.json"), "w"), indent=1)
    print("saved", OUT, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
