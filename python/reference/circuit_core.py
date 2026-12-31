"""Shared core for the logical/symbolic FEASIBILITY phase (Python reference implementation, 2026-12-30).

Circuit (identical constraints to portfolio/teachability/teach.py):
  ALPN drive x (685) --[frozen real FlyWire v783 ALPN->KC counts, gain 0.15, Shiu f-I]--> KC rates H (5177)
  H --[real KC->MBON topology (62,261 edges), numeric weights M PLASTIC, hard mask, M>=0]--> Shiu f-I --> 96 MBON rates
  MBON rates --[frozen per-MBON z-score from pre-training train-split rates]--> z --[FIXED non-trainable decoder R (96xC)]--> logits
Only M is ever optimised. R, mu, s, ALPN->KC, the f-I curve and the input interface are frozen.
"""
import sys, time, json, os
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from connectome_lib import THETA, TAU_M, T_RFC, W_SYN, TAU_SYN, DATA, load_mb, alpn_cell_type_ids

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPS = 0.02
import os as _os
_REPO = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
ROOT = _os.environ.get("FRUITFLY_WORK", _os.path.join(_REPO, "work", "python_reference"))  # outputs (gitignored)
torch.set_num_threads(8)


def lif_rate(g, eps=EPS):
    gp = g.clamp_min(THETA + eps)
    T = T_RFC + TAU_M * torch.log(gp / (gp - THETA))
    return torch.where(g > THETA, 1000.0 / T, torch.zeros_like(g))


def lif_rate_and_deriv(g, eps=EPS):
    gp = g.clamp_min(THETA + eps)
    T = T_RFC + TAU_M * torch.log(gp / (gp - THETA))
    r = torch.where(g > THETA, 1000.0 / T, torch.zeros_like(g))
    fp = torch.where(g > THETA, 1000.0 * TAU_M * THETA / (T * T * gp * (gp - THETA)), torch.zeros_like(g))
    return r, fp


_MB = None


def mb():
    global _MB
    if _MB is None:
        _MB = load_mb()
    return _MB


def rewire_kc_mbon(W, seed=1234):
    """Degree-preserving control: permute each KC's target MBONs (same out-degree & weight multiset)."""
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros_like(W); Wc = W.cpu()
    for j in range(Wc.shape[1]):
        idx = torch.nonzero(Wc[:, j] != 0).squeeze(1)
        if len(idx):
            out[idx[torch.randperm(len(idx), generator=g)], j] = Wc[idx, j]
    return out


def rewire_pn_kc(W, seed=4321):
    """Degree-preserving ALPN->KC control: each KC keeps its in-degree and weight multiset but its
    presynaptic ALPNs are redrawn uniformly (destroys the real glomerulus->KC structure)."""
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros_like(W); n_in = W.shape[1]
    for i in range(W.shape[0]):
        idx = torch.nonzero(W[i] != 0).squeeze(1)
        if len(idx):
            new = torch.randperm(n_in, generator=g)[:len(idx)]
            out[i, new] = W[i, idx]
    return out


def kc_rates(x, Wpn, gain=0.15, bs=4096):
    with torch.no_grad():
        return torch.cat([lif_rate(gain * (x[i:i + bs].float().to(DEV) @ Wpn.T)) for i in range(0, len(x), bs)])


def gauss_readout(n_cls, seed, n=96):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, n_cls, generator=g) / np.sqrt(n)


def train_M(Htr, ytr, Hva, yva, n_cls, readout_seed, *, epochs=60, lr=1e-3, wd=1e-4, bs=512, seed=0,
            rule="adam", labels="true", rewire=False, frozen=False, calib=True, tag="", out=None,
            extra=None, Htr_eval_n=8192, save=None, log_every=1, M_override=None, mask_override=None):
    """Train only the numeric KC->MBON weights M against a FIXED Gaussian decoder R (96 x n_cls).

    calib=True: R <- R / std(z R) at init (fixed temperature, computed once from pre-training train
    rates; review item P3 of the previous round).  Selection: best validation epoch is reported AND the
    final epoch is reported.  Returns the result record.
    """
    torch.manual_seed(seed); np.random.seed(seed)
    t0 = time.time()
    Htr = Htr.to(DEV); Hva = Hva.to(DEV); ytr = ytr.to(DEV).long(); yva = yva.to(DEV).long()
    W = mb()["W_kc_mbon"].float()
    if rewire:
        W = rewire_kc_mbon(W, 1234)
    M0 = (W * (W_SYN * TAU_SYN / 1000.0)).to(DEV)
    if M_override is not None:
        M0 = M_override.to(DEV)
    mask = (M0 != 0) if mask_override is None else mask_override.to(DEV)
    R = gauss_readout(n_cls, readout_seed).to(DEV)
    with torch.no_grad():
        r0 = torch.cat([lif_rate(Htr[i:i + 4096].float() @ M0.T) for i in range(0, len(Htr), 4096)])
        mu = r0.mean(0, keepdim=True); sd = r0.std(0, unbiased=False, keepdim=True)
        s = sd.clamp_min(max(float(sd.median()), 1e-3))
        kappa = 1.0
        if calib:
            kappa = float((((r0[:4096] - mu) / s) @ R).std())
            R = R / max(kappa, 1e-6)
        n_silent = int((sd < 1e-3).sum())
        del r0
    if labels == "shuffle":
        g = torch.Generator().manual_seed(777)
        ytr = ytr[torch.randperm(len(ytr), generator=g).to(DEV)]

    def logits(h, M):
        return ((lif_rate(h.float() @ M.T) - mu) / s) @ R

    @torch.no_grad()
    def evaluate(H, y, M):
        acc = 0; loss = 0.0
        for i in range(0, len(H), 4096):
            lg = logits(H[i:i + 4096], M)
            acc += int((lg.argmax(1) == y[i:i + 4096]).sum()); loss += float(F.cross_entropy(lg, y[i:i + 4096], reduction="sum"))
        return acc / len(H), loss / len(H)

    pre_va, pre_vl = evaluate(Hva, yva, M0)
    M = torch.nn.Parameter(M0.clone())
    rec = dict(tag=tag, n_cls=n_cls, readout_seed=readout_seed, epochs=epochs, lr=lr, wd=wd, bs=bs, seed=seed,
               rule=rule, labels=labels, rewire=rewire, frozen=frozen, calib=calib, calib_kappa=kappa,
               n_train=len(Htr), n_val=len(Hva), n_trainable_edges=int(mask.sum()), n_silent_mbon_init=n_silent,
               pre_val_acc=pre_va, trace=[])
    if extra:
        rec.update(extra)
    best = pre_va; best_ep = -1; best_M = M0.clone()
    if not frozen:
        nb_ep = (len(Htr) + bs - 1) // bs
        if rule == "adam":
            opt = torch.optim.AdamW([M], lr=lr, weight_decay=wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * nb_ep)
        else:  # local three-factor rule with per-edge metaplastic (momentum+RMS) normaliser; no autograd
            lm = torch.zeros_like(M); lv = torch.zeros_like(M); tstep = 0
        gstep = 0; rec["step_trace"] = []
        STEPS = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}
        for ep in range(epochs):
            perm = torch.randperm(len(Htr), device=DEV); tl = 0.0
            for i in range(0, len(Htr), bs):
                idx = perm[i:i + bs]; h = Htr[idx].float()
                if rule == "adam":
                    lg = logits(h, M); loss = F.cross_entropy(lg, ytr[idx])
                    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                    tl += float(loss.detach())
                else:
                    with torch.no_grad():
                        g = h @ M.T; r, fp = lif_rate_and_deriv(g)
                        lg = ((r - mu) / s) @ R; p = torch.softmax(lg, -1)
                        err = (p - F.one_hot(ytr[idx], n_cls).float()) / len(idx)   # supervised class error
                        dg = (err @ R.T) * fp / s                                   # broadcast via frozen readout x local f' (post factor)
                        grad = dg.T @ h                                             # x presynaptic KC rate (pre factor)
                        tstep += 1
                        lm.mul_(0.9).add_(grad, alpha=0.1); lv.mul_(0.999).addcmul_(grad, grad, value=0.001)
                        M.add_((lm / (1 - 0.9 ** tstep)) / ((lv / (1 - 0.999 ** tstep)).sqrt() + 1e-8), alpha=-lr)
                        tl += float(F.cross_entropy(lg, ytr[idx]))
                with torch.no_grad():
                    M.mul_(mask); M.clamp_(min=0.0)
                gstep += 1
                if gstep in STEPS:
                    rec["step_trace"].append(dict(step=gstep, samples=gstep * bs, val_acc=evaluate(Hva, yva, M)[0]))
            va, vl = evaluate(Hva, yva, M)
            if ep % log_every == 0 or ep == epochs - 1:
                tra = evaluate(Htr[:Htr_eval_n], ytr[:Htr_eval_n], M)[0]
            rec["trace"].append(dict(ep=ep, val_acc=va, val_loss=vl, train_loss=tl / nb_ep, train_acc=tra))
            if va > best:
                best, best_ep, best_M = va, ep, M.detach().clone()
        final_va = rec["trace"][-1]["val_acc"]
    else:
        final_va = pre_va
    dM = (best_M - M0)
    rec.update(best_val_acc=best, best_ep=best_ep, final_val_acc=final_va,
               final_train_acc=rec["trace"][-1]["train_acc"] if rec["trace"] else None,
               delta_fro_rel=float(dM[mask].norm() / M0[mask].norm().clamp_min(1e-12)),
               frac_zero_after=float((best_M[mask] == 0).float().mean()), secs=round(time.time() - t0, 1))
    print(f"[{tag}] pre {pre_va:.4f} -> best {best:.4f} (ep {best_ep}) final {final_va:.4f} train {rec['final_train_acc']} {rec['secs']}s", flush=True)
    if out:
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
    if save:
        torch.save(dict(M=best_M.cpu(), M0=M0.cpu(), mask=mask.cpu(), R=R.cpu(), mu=mu.cpu(), s=s.cpu(), rec=rec), save)
    return rec, best_M
