"""Teachability test in the FlyWire v783 mushroom body (Shiu LIF f-I rate circuit).

Frozen: deterministic input encoder (scattering z3 -> fixed projection -> 685 ALPN drive),
        real ALPN->KC synapse-count matrix, Shiu f-I rate curve, and a fixed (non-trainable)
        readout from the 96 MBON rates to the 10 digit decisions.
Plastic: KC->MBON numeric weights on the real 62,261 connected edges only (topology fixed).

Rules:
  adam  : supervised backprop-through-circuit oracle (AdamW, cosine LR, hard edge mask).
  local : local error-gated three-factor rule. For this single plastic layer the update is
          the same gradient computed without autograd: pre activity x post error x local
          f-I derivative, with MSE? no: softmax cross-entropy error feedback through the
          frozen readout. Plain SGD. (Supervised error feedback, NOT reward-only learning.)

Controls: --labels shuffle (train labels permuted), --rewire (degree-preserving target
permutation of the KC->MBON matrix, same weight multiset), --frozen (no update).
Only the fixed validation split (from train set) is evaluated. Test set is never loaded.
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
READOUTS = ("partition", "gauss0", "gauss1", "livepartition")
GAUSS_SEEDS = {"gauss0": 20261230, "gauss1": 20261231}
EPS = 0.02


def lif_rate_safe(g, eps=EPS):
    gp = g.clamp_min(THETA + eps)
    T = T_RFC + TAU_M * torch.log(gp / (gp - THETA))
    return torch.where(g > THETA, 1000.0 / T, torch.zeros_like(g)), T


def build_readout(name, n=96, ncls=10):
    if name == "partition":
        R = torch.zeros(n, ncls)
        for i in range(n):
            R[i, i % ncls] = 1.0
        R = R / R.sum(0, keepdim=True).clamp_min(1.0)
        return R
    if name in GAUSS_SEEDS:
        g = torch.Generator().manual_seed(GAUSS_SEEDS[name])
        return torch.randn(n, ncls, generator=g) / np.sqrt(n)
    if name == "livepartition":
        # built after the frozen pre-training MBON statistics are known
        return torch.zeros(n, ncls)
    raise ValueError(name)


def rewire_kc_mbon(W, seed=1234):
    """Permute target MBONs of each KC's outgoing weights (preserves each KC out-degree,
    the weight multiset and total synapses; randomised wiring control)."""
    g = torch.Generator().manual_seed(seed)
    out = torch.zeros_like(W)
    Wc = W.cpu()
    for j in range(Wc.shape[1]):
        idx = torch.nonzero(Wc[:, j] != 0).squeeze(1)
        if len(idx) == 0:
            continue
        perm = idx[torch.randperm(len(idx), generator=g)]
        out[perm, j] = Wc[idx, j]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readout", default="partition", choices=READOUTS)
    ap.add_argument("--rule", default="adam", choices=("adam", "local"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--labels", default="true", choices=("true", "shuffle"))
    ap.add_argument("--rewire", action="store_true")
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--nonneg", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(OUTDIR, "results.jsonl"))
    ap.add_argument("--save", default="")
    ap.add_argument("--classes", default="", help="comma-separated digit classes used for training (default all 10); validation stays the full 6k split")
    ap.add_argument("--init_from", default="", help="optional checkpoint whose learned M initialises this run (sequential learning)")
    ap.add_argument("--calib", action="store_true", help="review item P3: freeze R <- R/std_train(z@R) at init (logit temperature calibration)")
    ap.add_argument("--dropout", type=float, default=0.0, help="review item P5: KC-rate dropout during training (Adam rule)")
    ap.add_argument("--label_smoothing", type=float, default=0.0, help="review item P5: label smoothing epsilon")
    ap.add_argument("--feedback", default="readout", choices=("readout", "independent"), help="review item P7: local-rule error feedback matrix (R^T or independent fixed random B)")
    ap.add_argument("--local_opt", default="sgd", choices=("sgd", "adam"), help="review item P8: local-rule per-edge update (plain SGD or local momentum+RMS normalization)")
    ap.add_argument("--replay_frac", type=float, default=0.0, help="optional replay: include this fraction of samples from other classes (for --classes continual runs)")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tag = args.tag or f"{args.readout}_{args.rule}_lr{args.lr:g}_wd{args.wd:g}_ep{args.epochs}_{args.labels}{'_rewire' if args.rewire else ''}{'_frozen' if args.frozen else ''}{'_signed' if not args.nonneg else ''}"
    t0 = time.time()
    c = torch.load(CACHE, weights_only=False)
    H = c["H_kc"].to(DEV)             # fp16 (60000,5177)
    y = c["ytr"].long().to(DEV)
    tri = c["tri"].long().to(DEV)
    vali = c["vali"].long().to(DEV)
    cls_seen = [int(v) for v in args.classes.split(",") if v != ""]
    if cls_seen:
        sel = torch.isin(y[tri].cpu(), torch.tensor(cls_seen, dtype=torch.long)).to(DEV)
        tri_fit = tri[sel]
        if args.replay_frac > 0:
            sel_other = ~sel
            tri_other = tri[sel_other]
            gen_r = torch.Generator().manual_seed(555)
            krep = int(round(args.replay_frac * len(tri_fit)))
            tri_other = tri_other[torch.randperm(len(tri_other), generator=gen_r)[:krep]]
            tri_fit = torch.cat([tri_fit, tri_other])
    else:
        tri_fit = tri
    print(f"[{tag}] train classes {cls_seen or 'all'} n_fit={len(tri_fit)}", flush=True)

    mb = load_mb()
    Wmb = mb["W_kc_mbon"].float()
    if args.rewire:
        Wmb = rewire_kc_mbon(Wmb, 1234)
    M0 = (Wmb * (W_SYN * TAU_SYN / 1000.0)).to(DEV)
    mask = (M0 != 0).to(DEV)
    R = build_readout(args.readout).to(DEV)
    Hval = H[vali].float()
    yval = y[vali]
    fbB = None
    if args.feedback == "independent":
        gfb = torch.Generator().manual_seed(424242)
        fbB = (torch.randn(10, 96, generator=gfb) / np.sqrt(96)).to(DEV)

    def mbon_rates_from_H(h, M):
        g = h @ M.T
        r, T = lif_rate_safe(g)
        return r, g, T

    # ---- frozen, train-split-only per-MBON standardisation of MBON rates at init
    with torch.no_grad():
        Htri = H[tri]
        r0 = torch.cat([mbon_rates_from_H(Htri[i:i + 4096].float(), M0)[0] for i in range(0, len(tri), 4096)])
        del Htri
        mu = r0.mean(0, keepdim=True)
        sd = r0.std(0, unbiased=False, keepdim=True)
        sd_med = float(sd.median().item())
        s = sd.clamp_min(max(sd_med, 1e-3))
        print(f"[{tag}] init MBON rates: mean {r0.mean():.2f} Hz, active_frac {(r0 > 0).float().mean():.4f}, per-MBON mean range {r0.mean(0).min():.2f}-{r0.mean(0).max():.2f}, std median {sd_med:.2f}, n_silent {int((sd < 1e-3).sum())}", flush=True)
        del r0

    n_live = None
    if args.readout == "livepartition":
        live = torch.nonzero(sd.squeeze(0) > 0.01).squeeze(1)
        n_live = int(len(live))
        R = torch.zeros(96, 10, device=DEV)
        for k, i in enumerate(live.tolist()):
            R[i, k % 10] = 1.0
        R = R / R.sum(0, keepdim=True).clamp_min(1.0)
        print(f"[{tag}] livepartition uses {n_live} live MBONs (pre-training std > 0.01 Hz)", flush=True)

    calib_kappa = 1.0
    if args.calib:
        with torch.no_grad():
            rr = mbon_rates_from_H(H[tri[:4096]].float(), M0)[0]
            calib_kappa = float((((rr - mu) / s) @ R).std().item())
            R = R / max(calib_kappa, 1e-6)
        print(f"[{tag}] readout logit temperature calibration kappa={calib_kappa:.4f} (R divided)", flush=True)

    def logits_from_h(h, M):
        r, g, T = mbon_rates_from_H(h, M)
        z = (r - mu) / s
        return z @ R, r

    @torch.no_grad()
    def evaluate(M):
        accs = 0.0; loss = 0.0; n = 0
        for i in range(0, len(Hval), 1024):
            h = Hval[i:i + 1024]
            lg, _ = logits_from_h(h, M)
            loss += F.cross_entropy(lg, yval[i:i + 1024], reduction="sum").item()
            accs += (lg.argmax(1) == yval[i:i + 1024]).sum().item()
            n += len(lg)
        return accs / n, loss / n

    @torch.no_grad()
    def evaluate_train(M):
        acc = 0.0; n = 0
        for i in range(0, len(tri_fit), 2048):
            idx = tri_fit[i:i + 2048]
            lg, _ = logits_from_h(H[idx].float(), M)
            acc += (lg.argmax(1) == y[idx]).sum().item(); n += len(idx)
        return acc / n

    @torch.no_grad()
    def evaluate_by_class(M):
        lg, _ = logits_from_h(Hval, M)
        preds = lg.argmax(1)
        return [float((preds[yval == k] == k).float().mean()) for k in range(10)]

    pre_acc, pre_loss = evaluate(M0)
    print(f"[{tag}] PRE-TRAINING val acc {pre_acc:.4f} (loss {pre_loss:.4f}) params={int(mask.sum())} readout={args.readout}", flush=True)

    if args.labels == "shuffle":
        g = torch.Generator().manual_seed(777)
        ytr_train = y.clone()
        perm = torch.randperm(len(tri), generator=g).to(DEV)
        ytr_train[tri] = y[tri][perm]
    else:
        ytr_train = y

    M_init = M0.clone()
    if args.init_from:
        M_init = torch.load(args.init_from, map_location=DEV, weights_only=False)["M"].float().to(DEV)
        pre_acc, pre_loss = evaluate(M_init)
        print(f"[{tag}] init_from={args.init_from} starting val acc {pre_acc:.4f}", flush=True)
    M = torch.nn.Parameter(M_init.clone())
    ylog = []
    rec = dict(tag=tag, readout=args.readout, rule=args.rule, epochs=args.epochs, lr=args.lr, wd=args.wd,
               bs=args.bs, seed=args.seed, labels=args.labels, rewire=bool(args.rewire), frozen=bool(args.frozen),
               nonneg=bool(args.nonneg), n_trainable_edges=int(mask.sum().item()), pre_val_acc=pre_acc, trace=[],
               train_classes=cls_seen, n_fit_examples=int(len(tri_fit)), init_from=args.init_from,
               calib=bool(args.calib), calib_kappa=calib_kappa, dropout=args.dropout,
               label_smoothing=args.label_smoothing, feedback=args.feedback, local_opt=args.local_opt,
               replay_frac=args.replay_frac, n_live=n_live)

    if not args.frozen and args.rule == "adam":
        opt = torch.optim.AdamW([M], lr=args.lr, weight_decay=args.wd)
        steps_per_epoch = (len(tri_fit) + args.bs - 1) // args.bs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * steps_per_epoch)
        best = pre_acc; best_ep = -1; best_M = M.detach().clone()
        for ep in range(args.epochs):
            perm = torch.randperm(len(tri_fit), device=DEV)
            tot_loss = 0.0; nb = 0
            for i in range(0, len(tri_fit), args.bs):
                idx = tri_fit[perm[i:i + args.bs]]
                h = H[idx].float()
                if args.dropout > 0:
                    h = F.dropout(h, p=args.dropout, training=True)
                lg, _ = logits_from_h(h, M)
                loss = F.cross_entropy(lg, ytr_train[idx], label_smoothing=args.label_smoothing)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                with torch.no_grad():
                    M.mul_(mask)
                    if args.nonneg:
                        M.clamp_(min=0.0)
                tot_loss += loss.item(); nb += 1
            va, vl = evaluate(M)
            if va > best:
                best = va; best_ep = ep; best_M = M.detach().clone()
            rec["trace"].append(dict(ep=ep, val_acc=va, val_loss=vl, train_loss=tot_loss / nb))
            print(f"[{tag}] ep {ep} val {va:.4f} loss {vl:.4f} trainloss {tot_loss/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)
            if args.save:
                torch.save(dict(tag=tag, ep=ep, M=M.detach().cpu()), args.save.replace(".pt", "_last.pt"))
        Mbest = best_M
        best_state = "selected_on_val"
        tail_acc = evaluate(M)[0]
    elif not args.frozen and args.rule == "local":
        best = pre_acc; best_ep = -1; best_M = M.detach().clone()
        if args.local_opt == "adam":
            lm = torch.zeros_like(M); lv = torch.zeros_like(M); tstep = 0
        for ep in range(args.epochs):
            perm = torch.randperm(len(tri_fit), device=DEV)
            tot_loss = 0.0; nb = 0
            for i in range(0, len(tri_fit), args.bs):
                idx = tri_fit[perm[i:i + args.bs]]
                h = H[idx].float()
                with torch.no_grad():
                    Md = M.detach()
                    g = h @ Md.T
                    r, T = lif_rate_safe(g)
                    fp = torch.where(g > THETA,
                                     1000.0 * TAU_M * THETA / (T * T * g.clamp_min(THETA + EPS) * (g.clamp_min(THETA + EPS) - THETA)),
                                     torch.zeros_like(g))
                    z = (r - mu) / s
                    lg = z @ R
                    p = torch.softmax(lg, -1)
                    yh = F.one_hot(ytr_train[idx], 10).float()
                    if args.label_smoothing > 0:
                        yh = yh * (1.0 - args.label_smoothing) + args.label_smoothing / 10.0
                    err = (p - yh) / len(idx)
                    dg = (err @ (fbB if fbB is not None else R.T)) * fp / s
                    grad = dg.T @ h
                    loss = F.cross_entropy(lg, ytr_train[idx], label_smoothing=args.label_smoothing).item()
                    if args.local_opt == "adam":
                        tstep += 1
                        lm.mul_(0.9).add_(grad, alpha=0.1)
                        lv.mul_(0.999).addcmul_(grad, grad, value=0.001)
                        mhat = lm / (1 - 0.9 ** tstep); vhat = lv / (1 - 0.999 ** tstep)
                        M.add_(mhat / (vhat.sqrt() + 1e-8), alpha=-args.lr)
                    else:
                        M.add_(-args.lr * grad)
                    M.mul_(mask)
                    if args.nonneg:
                        M.clamp_(min=0.0)
                tot_loss += loss; nb += 1
            va, vl = evaluate(M)
            if va > best:
                best = va; best_ep = ep; best_M = M.detach().clone()
            rec["trace"].append(dict(ep=ep, val_acc=va, val_loss=vl, train_loss=tot_loss / nb))
            print(f"[{tag}] ep {ep} val {va:.4f} loss {vl:.4f} trainloss {tot_loss/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)
        Mbest = best_M
        best_state = "selected_on_val"
        tail_acc = evaluate(M)[0]
    else:
        best = pre_acc; best_ep = -1; Mbest = M.detach().clone(); tail_acc = pre_acc
        best_state = "frozen"
        rec["trace"].append(dict(ep=-1, val_acc=pre_acc, val_loss=pre_loss, train_loss=float("nan")))

    post_acc, post_loss = evaluate(Mbest)
    train_acc = evaluate_train(Mbest)
    dM = (Mbest - M0).abs()
    rec.update(dict(post_val_acc=post_acc, post_val_loss=post_loss, best_val_acc=best, best_ep=best_ep,
               final_epoch_val_acc=tail_acc, best_val_train_acc=train_acc, pre_val_loss=pre_loss,
               frozen_state=best_state, n_edges=int(mask.sum()), n_edges_changed_gt1e_7=int((dM > 1e-7).sum()),
               n_edges_changed_gt1e_5=int((dM > 1e-5).sum()),
               delta_abs_mean=float(dM[mask].mean()), delta_abs_max=float(dM.max()),
               delta_fro_rel=float(torch.linalg.norm((Mbest - M0)[mask]) / torch.linalg.norm(M0[mask])),
               M_abs_mean=float(Mbest[mask].mean()), frac_zero_after=float((Mbest[mask] == 0).float().mean()),
               n_negative_after=int((Mbest[mask] < 0).sum()),
               per_class_recall=evaluate_by_class(Mbest),
               secs=round(time.time() - t0, 1)))
    print("[%s] DONE pre %.4f -> best %.4f (ep %d), final %.4f, train_acc %.4f, dF_rel %.4f, changed>1e-7 %d, neg %d, %ss" % (
        tag, pre_acc, best, best_ep, tail_acc, train_acc, rec["delta_fro_rel"], rec["n_edges_changed_gt1e_7"], rec["n_negative_after"], rec["secs"]), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    if args.save:
        torch.save(dict(M=Mbest.cpu(), M0=M0.cpu(), mask=mask.cpu(), R=R.cpu(), mu=mu.cpu(), s=s.cpu(),
                        rec=rec, args=vars(args)), args.save)
        print("saved", args.save, flush=True)


if __name__ == "__main__":
    main()
