"""Symbolic follow-up: learn digit parity (odd/even) in the same frozen FlyWire MB circuit.

Fixed topology (real ALPN->KC frozen, KC->MBON numeric weights on 62,261 real edges plastic,
hard mask, nonnegative), fixed input interface (cached z3 scattering -> 685 ALPN -> KC rates),
and a FIXED non-trainable decoder from 96 MBONs to the parity decision. Validation-only.

Parity decoders (all fixed, never in the optimizer):
  gauss     : 96x2 N(0,1)/sqrt(96), seed 20261232 (new, pre-specified)
  partition : MBON i votes for parity i%2; each column = mean of its group's z-scored rates
  livepartition : same but only on the ~49 MBONs live before training (s > 0.01 Hz)
  derived   : constructed from the learned gauss0 DIGIT decoder: column even = mean of the
              5 even-digit columns, column odd = mean of the 5 odd-digit columns. This is a
              fixed linear "symbolic readout" of the learned number code (no new training).
Initial M: scratch = real connectome weights M0; digit = best val KC->MBON weights from
ckpt_gauss0_adam.pt (the digit-trained same-connected brain).
Optional --aux_digit_weight adds lambda * digit CE under the original frozen digit decoder
(a fixed dual-task/rehearsal objective) to test retention.
"""
import sys, json, time, argparse, os
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "work")
from flylib import THETA, TAU_M, T_RFC, W_SYN, TAU_SYN, load_mb

DEV = "cuda"
CACHE = "work/teachability/cache_inputs.pt"
OUTDIR = "work/teachability"
DIGIT_CKPT = "work/teachability/ckpt_gauss0_adam.pt"
EPS = 0.02


def lif_rate_safe(g, eps=EPS):
    gp = g.clamp_min(THETA + eps)
    T = T_RFC + TAU_M * torch.log(gp / (gp - THETA))
    return torch.where(g > THETA, 1000.0 / T, torch.zeros_like(g)), T


def build_parity_readout(name, mu, s, sd=None, R_digit=None):
    if name == "gauss":
        g = torch.Generator().manual_seed(20261232)
        return torch.randn(96, 2, generator=g) / np.sqrt(96)
    if name == "partition":
        R = torch.zeros(96, 2)
        for i in range(96):
            R[i, i % 2] = 1.0
        return R / R.sum(0, keepdim=True)
    if name == "livepartition":
        live = torch.nonzero(sd.squeeze(0) > 0.01).squeeze(1)
        R = torch.zeros(96, 2)
        for k, i in enumerate(live.tolist()):
            R[i, k % 2] = 1.0
        return R / R.sum(0, keepdim=True)
    if name == "derived":
        R = torch.zeros(96, 2)
        R[:, 0] = R_digit[:, [0, 2, 4, 6, 8]].mean(1)  # even
        R[:, 1] = R_digit[:, [1, 3, 5, 7, 9]].mean(1)  # odd
        return R
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readout", default="gauss", choices=("gauss", "partition", "livepartition", "derived"))
    ap.add_argument("--init", default="scratch", choices=("scratch", "digit"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--labels", default="true", choices=("true", "shuffle"))
    ap.add_argument("--aux_digit_weight", type=float, default=0.0)
    ap.add_argument("--ewc_lambda", type=float, default=0.0, help="weight-consolidation strength (0 = off)")
    ap.add_argument("--ewc_kind", default="ewc", choices=("ewc", "l2"), help="ewc = diagonal Fisher anchor; l2 = uniform L2 anchor to digit-trained M")
    ap.add_argument("--nonneg", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(OUTDIR, "results_parity.jsonl"))
    ap.add_argument("--save", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tag = args.tag or f"parity_{args.readout}_{args.init}_ep{args.epochs}_lr{args.lr:g}_aux{args.aux_digit_weight:g}{'_shuf' if args.labels == 'shuffle' else ''}{'_frozen' if args.frozen else ''}"
    t0 = time.time()
    c = torch.load(CACHE, weights_only=False)
    H = c["H_kc"].to(DEV); y = c["ytr"].long().to(DEV); tri = c["tri"].long().to(DEV); vali = c["vali"].long().to(DEV)
    ypar = (y % 2).long()
    dck = torch.load(DIGIT_CKPT, map_location="cpu", weights_only=False)
    M0 = dck["M0"].float().to(DEV); mask = dck["mask"].to(DEV); mu = dck["mu"].float().to(DEV); s = dck["s"].float().to(DEV)
    R_digit = dck["R"].float().to(DEV)
    sd = None
    if args.readout == "livepartition":
        with torch.no_grad():
            Htri = H[tri]
            r0 = torch.cat([lif_rate_safe(Htri[i:i + 4096].float() @ M0.T)[0] for i in range(0, len(tri), 4096)])
            sd = r0.std(0, unbiased=False, keepdim=True).cpu()
            del r0, Htri
    R = build_parity_readout(args.readout, mu, s, sd=sd, R_digit=R_digit).float().to(DEV)
    M_init = M0.clone() if args.init == "scratch" else dck["M"].float().to(DEV)
    ewc_F = None; ewc_Mstar = None
    if args.ewc_lambda > 0:
        ewc_Mstar = M_init.detach().clone()
        if args.ewc_kind == "ewc":
            fisher = torch.zeros_like(ewc_Mstar); n_f = 0
            with torch.no_grad():
                for i in range(0, len(tri), 512):
                    idx = tri[i:i + 512]
                    h = H[idx].float()
                    g = h @ ewc_Mstar.T
                    r, T = lif_rate_safe(g)
                    z = (r - mu) / s
                    lg = z @ R_digit
                    p = torch.softmax(lg, -1)
                    yh = F.one_hot(y[idx], 10).float()
                    gp = g.clamp_min(THETA + EPS)
                    fp = torch.where(g > THETA,
                                     1000.0 * TAU_M * THETA / (T * T * gp * (gp - THETA)),
                                     torch.zeros_like(g))
                    dq = ((p - yh) @ R_digit.T) * fp / s
                    fisher += (dq * dq).T @ (h * h)
                    n_f += len(idx)
            fisher = fisher / n_f
            fisher = fisher * mask
            fisher = fisher / fisher[mask].mean()
            ewc_F = fisher
            print(f"[{tag}] EWC diagonal Fisher computed on {n_f} digit train samples; mean over connected edges = {float(fisher[mask].mean()):.3f}, max {float(fisher[mask].max()):.1f}", flush=True)
        else:
            ewc_F = mask.float(); ewc_F = ewc_F / ewc_F[mask].mean()
            print(f"[{tag}] uniform L2 anchor to digit-trained M", flush=True)
    Hval = H[vali].float(); yv = y[vali]; ypv = ypar[vali]

    def forward(h, M):
        g = h @ M.T
        r, T = lif_rate_safe(g)
        z = (r - mu) / s
        return z @ R, z @ R_digit, r

    @torch.no_grad()
    def evaluate(M):
        pa = 0.0; da = 0.0; n = 0
        for i in range(0, len(Hval), 1024):
            lp, ld, _ = forward(Hval[i:i + 1024], M)
            pa += (lp.argmax(1) == ypv[i:i + 1024]).sum().item()
            da += (ld.argmax(1) == yv[i:i + 1024]).sum().item()
            n += len(yv[i:i + 1024])
        return pa / n, da / n

    pre_par, pre_digit = evaluate(M_init)
    print(f"[{tag}] pre parity acc {pre_par:.4f}, digit-readout retention acc {pre_digit:.4f}, readout={args.readout}, init={args.init}", flush=True)

    ytrain_par = ypar.clone()
    if args.labels == "shuffle":
        g = torch.Generator().manual_seed(778)
        perm = torch.randperm(len(tri), generator=g).to(DEV)
        ytrain_par[tri] = ypar[tri][perm]

    rec = dict(tag=tag, task="digit_parity", readout=args.readout, init=args.init, epochs=args.epochs, lr=args.lr,
               wd=args.wd, bs=args.bs, seed=args.seed, frozen=bool(args.frozen), labels=args.labels,
               aux_digit_weight=args.aux_digit_weight, nonneg=bool(args.nonneg),
               n_trainable_edges=int(mask.sum().item()), pre_parity_acc=pre_par, pre_digit_acc=pre_digit,
               ewc_lambda=args.ewc_lambda, ewc_kind=args.ewc_kind,
               per_class_parity_pre=evaluate(M_init), trace=[])
    # per-parity-class acc helper
    @torch.no_grad()
    def per_class(M):
        lp, ld, _ = forward(Hval, M)
        pp = lp.argmax(1); dp = ld.argmax(1)
        return dict(even=float((pp[yv % 2 == 0] == 0).float().mean()), odd=float((pp[yv % 2 == 1] == 1).float().mean()),
                    digit_per_class=[float((dp[yv == k] == k).float().mean()) for k in range(10)])

    if not args.frozen:
        M = torch.nn.Parameter(M_init.clone())
        opt = torch.optim.AdamW([M], lr=args.lr, weight_decay=args.wd)
        spe = (len(tri) + args.bs - 1) // args.bs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * spe)
        best = pre_par; best_ep = -1; best_M = M.detach().clone()
        for ep in range(args.epochs):
            perm = torch.randperm(len(tri), device=DEV)
            tot = 0.0; nb = 0
            for i in range(0, len(tri), args.bs):
                idx = tri[perm[i:i + args.bs]]
                h = H[idx].float()
                lp, ld, _ = forward(h, M)
                loss = F.cross_entropy(lp, ytrain_par[idx])
                if args.aux_digit_weight > 0:
                    loss = loss + args.aux_digit_weight * F.cross_entropy(ld, y[idx])
                if ewc_F is not None:
                    loss = loss + args.ewc_lambda * 0.5 * (ewc_F * (M - ewc_Mstar) ** 2).sum()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                with torch.no_grad():
                    M.mul_(mask)
                    if args.nonneg:
                        M.clamp_(min=0.0)
                tot += loss.item(); nb += 1
            pa, da = evaluate(M)
            if pa > best:
                best = pa; best_ep = ep; best_M = M.detach().clone()
            rec["trace"].append(dict(ep=ep, parity_val_acc=pa, digit_val_acc=da, train_loss=tot / nb))
            print(f"[{tag}] ep {ep} parity {pa:.4f} digit {da:.4f} loss {tot/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)
        Mbest = best_M; tail_par, tail_digit = evaluate(M); best_state = "selected_on_val"
    else:
        Mbest = M_init; best = pre_par; best_ep = -1; tail_par, tail_digit = pre_par, pre_digit
        best_state = "frozen"
        rec["trace"].append(dict(ep=-1, parity_val_acc=pre_par, digit_val_acc=pre_digit, train_loss=float("nan")))

    post_par, post_digit = evaluate(Mbest)
    dM = (Mbest - M0).abs()
    pc = per_class(Mbest)
    rec.update(dict(post_parity_acc=post_par, post_digit_acc=post_digit, best_parity_val_acc=best,
                    best_ep=best_ep, final_epoch_parity_acc=tail_par, final_epoch_digit_acc=tail_digit,
                    frozen_state=best_state, parity_even_recall=pc["even"], parity_odd_recall=pc["odd"],
                    digit_per_class_recall=pc["digit_per_class"],
                    n_edges_changed_gt1e_7=int((dM > 1e-7).sum()), delta_fro_rel=float(torch.linalg.norm((Mbest - M0)[mask]) / torch.linalg.norm(M0[mask])),
                    frac_zero_after=float((Mbest[mask] == 0).float().mean()), n_negative_after=int((Mbest[mask] < 0).sum()),
                    secs=round(time.time() - t0, 1)))
    print(f"[{tag}] DONE pre parity {pre_par:.4f} digit {pre_digit:.4f} -> best parity {best:.4f} (ep {best_ep}) final parity {tail_par:.4f} digit {tail_digit:.4f}", flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    if args.save:
        torch.save(dict(M=Mbest.cpu(), M0=M0.cpu(), mask=mask.cpu(), R=R.cpu(), R_digit=R_digit.cpu(),
                        mu=mu.cpu(), s=s.cpu(), rec=rec, args=vars(args)), args.save)


if __name__ == "__main__":
    main()
