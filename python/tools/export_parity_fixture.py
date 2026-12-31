"""Export a Python-reference fixture for the Rust parity test (tests/python_parity.rs).

Everything is computed with the legacy reference code (python/reference/*) and torch autograd on
CPU in float32, from the committed connectome CSVs:
  * rail assignment (dual and single code) of every ALPN,
  * labels of every task on all 256 bit patterns,
  * a clean (noise-free) forward pass for 16 patterns: KC activity, MBON rates, standardisation,
    calibrated decoder logits and loss,
  * the autograd gradient dL/dM on a sample of real KC->MBON edges,
  * 3 AdamW+cosine steps and 3 local-rule steps on that batch (mask + clamp after every step).

    CUDA_VISIBLE_DEVICES= python python/tools/export_parity_fixture.py --out tests/fixtures/python_reference_parity.json
"""
import argparse
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ["FRUITFLY_DATA"] = "/nonexistent"  # force the committed CSV export
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "reference"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import symbolic_battery as sb  # noqa: E402
from circuit_core import W_SYN, TAU_SYN, lif_rate, lif_rate_and_deriv, mb, kc_rates  # noqa: E402

PATTERNS = [0, 1, 2, 3, 37, 85, 96, 128, 170, 200, 201, 255, 15, 240, 99, 154]
TASKS = ["copy_b0", "and2", "or2", "xor2", "xnor2", "parity3", "parity4", "parity5", "parity8", "maj5", "formula",
         "mux", "rand4", "rand8", "decode3", "add2x2", "add3x3mod8", "cmp3", "eq3", "listops1", "listops1_op0",
         "listops1_op1", "listops1_op2", "listops1_op3", "d_left_digit", "d_xor_parity", "d_and_odd", "d_greater",
         "d_same", "d_sum_mod10", "d_sum19"]
EDGE_STRIDE = 97
N_CLS = 2
TASK = "xor2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/fixtures/python_reference_parity.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    out = dict(source="python/reference via python/tools/export_parity_fixture.py (torch %s, CPU float32)" % torch.__version__)
    for code in ("dual", "single"):
        v, load = sb.assign_bits(code=code)
        out[f"rails_{code}"] = v.tolist()
        out[f"rail_load_{code}"] = load.tolist()
    out["labels"] = {t: sb.task_labels(t, sb.ALL)[0].tolist() for t in TASKS}
    assert sb.ALL[37].tolist() == [(37 >> j) & 1 for j in range(8)]

    G = mb()
    Wpn = G["W_pn_kc"].float()
    W = G["W_kc_mbon"].float()
    M0 = W * (W_SYN * TAU_SYN / 1000.0)
    mask = M0 != 0
    bits = sb.ALL[PATTERNS]
    var_of_alpn, _ = sb.assign_bits(code="dual")
    x = sb.drive(bits, var_of_alpn, sigma=0.0, code="dual")
    H = kc_rates(x, Wpn)
    r0 = lif_rate(H @ M0.T)
    mu = r0.mean(0, keepdim=True)
    sd = r0.std(0, unbiased=False, keepdim=True)
    s = sd.clamp_min(max(float(sd.median()), 1e-3))
    R = torch.from_numpy(np.random.default_rng(5).standard_normal((96, N_CLS)).astype(np.float32)) / np.sqrt(96)
    kappa = float((((r0 - mu) / s) @ R).std())
    Rc = R / max(kappa, 1e-6)
    y = sb.task_labels(TASK, bits)[0].long()

    def logits(M):
        return ((lif_rate(H @ M.T) - mu) / s) @ Rc

    Mp = torch.nn.Parameter(M0.clone())
    loss = F.cross_entropy(logits(Mp), y)
    loss.backward()
    grad = Mp.grad
    # real edges in canonical order (sorted by (mbon, kc)) = row order of kc_to_mbon.csv
    sample = torch.nonzero(mask)[::EDGE_STRIDE]  # (mbon, kc) pairs
    pick = lambda T: [float(T[m, k]) for m, k in sample.tolist()]  # noqa: E731

    out.update(
        patterns=PATTERNS, task=TASK, n_classes=N_CLS, edge_stride=EDGE_STRIDE,
        sample_edges=[[k, m] for m, k in sample.tolist()],  # (kc, mbon)
        kc_nnz=[int((H[i] > 0).sum()) for i in range(len(PATTERNS))],
        kc_sum=[float(H[i].sum()) for i in range(len(PATTERNS))],
        mbon_rates=r0.tolist(), mu=mu[0].tolist(), s=s[0].tolist(),
        readout_raw=R.flatten().tolist(), calib_kappa=kappa,
        logits=logits(M0).tolist(), loss=float(loss.detach()),
        grad_sample=pick(grad), grad_sum=float(grad[mask].sum()), grad_abs_sum=float(grad[mask].abs().sum()),
    )

    # 3 AdamW + cosine(T=10) steps, reference code path
    M = torch.nn.Parameter(M0.clone())
    opt = torch.optim.AdamW([M], lr=1e-2, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10)
    losses = []
    for _ in range(3):
        lv = F.cross_entropy(logits(M), y)
        opt.zero_grad(); lv.backward(); opt.step(); sched.step()
        losses.append(float(lv))
        with torch.no_grad():
            M.mul_(mask); M.clamp_(min=0.0)
    out["adamw"] = dict(lr=1e-2, weight_decay=1e-4, total_steps=10, losses=losses, w_sample=pick(M.detach()),
                        w_sum=float(M.detach()[mask].sum()))

    # 3 local three-factor steps, reference code (verbatim math)
    M = M0.clone(); lm = torch.zeros_like(M); lvv = torch.zeros_like(M); losses = []
    for t in range(1, 4):
        g = H @ M.T; r, fp = lif_rate_and_deriv(g)
        lg = ((r - mu) / s) @ Rc; p = torch.softmax(lg, -1)
        err = (p - F.one_hot(y, N_CLS).float()) / len(y)
        dg = (err @ Rc.T) * fp / s
        gr = dg.T @ H
        lm.mul_(0.9).add_(gr, alpha=0.1); lvv.mul_(0.999).addcmul_(gr, gr, value=0.001)
        M.add_((lm / (1 - 0.9 ** t)) / ((lvv / (1 - 0.999 ** t)).sqrt() + 1e-8), alpha=-1e-2)
        M.mul_(mask); M.clamp_(min=0.0)
        losses.append(float(F.cross_entropy(lg, y)))
    out["local"] = dict(lr=1e-2, losses=losses, w_sample=pick(M), w_sum=float(M[mask].sum()))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"wrote {a.out}: loss {out['loss']:.6f}, |grad| sum {out['grad_abs_sum']:.6f}, {len(sample)} sampled edges")


if __name__ == "__main__":
    main()
