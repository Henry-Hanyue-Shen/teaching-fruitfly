"""Two-digit addition modulo 10 learned in the same fixed-topology FlyWire v783 MB circuit.

Fixed topology (frozen ALPN->KC; only KC->MBON numeric weights on the 62,261 real edges
plastic, hard mask, nonnegative). Fixed input interface: cache_inputs_pairs.pt (split-half
ALPN pair drive -> frozen ALPN->KC). Fixed, never-trained decoder: z-scored MBON rates ->
96x10 matrix R. Validation-only; official test is not loaded.
"""
import sys, json, time, argparse, os
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, "work"); sys.path.insert(0, "work/teachability")
from flylib import THETA, TAU_M, T_RFC, W_SYN, TAU_SYN, load_mb
from teach import build_readout, lif_rate_safe

DEV = "cuda"
CACHE = "work/teachability/cache_inputs_pairs.pt"
OUTDIR = "work/teachability"
READOUTS = ("gauss0", "gauss1", "partition", "livepartition")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readout", default="gauss0", choices=READOUTS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--labels", default="true", choices=("true", "shuffle"))
    ap.add_argument("--init_digit", action="store_true", help="initialise KC->MBON weights from the digit-trained gauss0 checkpoint instead of M0")
    ap.add_argument("--nonneg", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(OUTDIR, "results_addition.jsonl"))
    ap.add_argument("--save", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    tag = args.tag or f"addition_{args.readout}_ep{args.epochs}_lr{args.lr:g}_wd{args.wd:g}{'_shuf' if args.labels == 'shuffle' else ''}{'_frozen' if args.frozen else ''}{'_initdigit' if args.init_digit else ''}"
    t0 = time.time()
    c = torch.load(CACHE, weights_only=False)
    H = c["H_kc"].to(DEV); y = c["ypair"].long().to(DEV); tri = c["tri"].long().to(DEV); vali = c["vali"].long().to(DEV)
    Wmb = load_mb()["W_kc_mbon"].float()
    M0 = (Wmb * (W_SYN * TAU_SYN / 1000.0)).to(DEV)
    mask = (M0 != 0).to(DEV)
    R = build_readout(args.readout).to(DEV)
    Hval = H[vali].float(); yv = y[vali]

    with torch.no_grad():
        Htri = H[tri]
        r0 = torch.cat([lif_rate_safe(Htri[i:i + 4096].float() @ M0.T)[0] for i in range(0, len(tri), 4096)])
        del Htri
        mu = r0.mean(0, keepdim=True); sd = r0.std(0, unbiased=False, keepdim=True)
        sd_med = float(sd.median().item()); s = sd.clamp_min(max(sd_med, 1e-3))
        print(f"[{tag}] init MBON rates mean {r0.mean():.2f} Hz, active {(r0 > 0).float().mean():.4f}, std median {sd_med:.2f}, n_silent {int((sd < 1e-3).sum())}", flush=True)
        del r0
    n_live = None
    if args.readout == "livepartition":
        live = torch.nonzero(sd.squeeze(0) > 0.01).squeeze(1)
        n_live = int(len(live))
        R = torch.zeros(96, 10, device=DEV)
        for k, i in enumerate(live.tolist()):
            R[i, k % 10] = 1.0
        R = R / R.sum(0, keepdim=True).clamp_min(1.0)
        print(f"[{tag}] livepartition uses {n_live} live MBONs", flush=True)

    def logits(h, M):
        r, _ = lif_rate_safe(h @ M.T)
        return ((r - mu) / s) @ R, r

    @torch.no_grad()
    def evaluate(M):
        acc = 0.0; loss = 0.0; n = 0
        for i in range(0, len(Hval), 1024):
            lg, _ = logits(Hval[i:i + 1024], M)
            loss += F.cross_entropy(lg, yv[i:i + 1024], reduction="sum").item()
            acc += (lg.argmax(1) == yv[i:i + 1024]).sum().item(); n += len(yv[i:i + 1024])
        return acc / n, loss / n

    M_init = M0.clone()
    if args.init_digit:
        dck = torch.load("work/teachability/ckpt_gauss0_adam.pt", map_location="cpu", weights_only=False)
        M_init = dck["M"].float().to(DEV)
    pre_acc, pre_loss = evaluate(M_init)
    print(f"[{tag}] PRE val acc {pre_acc:.4f} loss {pre_loss:.4f} readout={args.readout} init_digit={args.init_digit}", flush=True)

    ytrain = y.clone()
    if args.labels == "shuffle":
        g = torch.Generator().manual_seed(779)
        ytrain[tri] = y[tri][torch.randperm(len(tri), generator=g).to(DEV)]

    rec = dict(tag=tag, task="two_digit_addition_mod10", readout=args.readout, epochs=args.epochs, lr=args.lr,
               wd=args.wd, bs=args.bs, seed=args.seed, frozen=bool(args.frozen), labels=args.labels,
               init_digit=bool(args.init_digit), nonneg=bool(args.nonneg), n_trainable_edges=int(mask.sum().item()),
               n_live=n_live, pre_val_acc=pre_acc, trace=[])
    M = torch.nn.Parameter(M_init.clone())
    if not args.frozen:
        opt = torch.optim.AdamW([M], lr=args.lr, weight_decay=args.wd)
        spe = (len(tri) + args.bs - 1) // args.bs
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * spe)
        best = pre_acc; best_ep = -1; best_M = M.detach().clone()
        for ep in range(args.epochs):
            perm = torch.randperm(len(tri), device=DEV)
            tot = 0.0; nb = 0
            for i in range(0, len(tri), args.bs):
                idx = tri[perm[i:i + args.bs]]
                lg, _ = logits(H[idx].float(), M)
                loss = F.cross_entropy(lg, ytrain[idx])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                with torch.no_grad():
                    M.mul_(mask)
                    if args.nonneg:
                        M.clamp_(min=0.0)
                tot += loss.item(); nb += 1
            va, vl = evaluate(M)
            if va > best:
                best = va; best_ep = ep; best_M = M.detach().clone()
            rec["trace"].append(dict(ep=ep, val_acc=va, val_loss=vl, train_loss=tot / nb))
            print(f"[{tag}] ep {ep} val {va:.4f} loss {vl:.4f} trainloss {tot/nb:.4f} ({time.time()-t0:.0f}s)", flush=True)
        Mbest = best_M; best_state = "selected_on_val"; tail_acc = evaluate(M)[0]
    else:
        best = pre_acc; best_ep = -1; Mbest = M_init; best_state = "frozen"; tail_acc = pre_acc
        rec["trace"].append(dict(ep=-1, val_acc=pre_acc, val_loss=pre_loss, train_loss=float("nan")))

    post_acc, post_loss = evaluate(Mbest)
    dM = (Mbest - M0).abs()
    rec.update(dict(post_val_acc=post_acc, best_val_acc=best, best_ep=best_ep, final_epoch_val_acc=tail_acc,
                    frozen_state=best_state, n_edges_changed_gt1e_7=int((dM > 1e-7).sum()),
                    delta_fro_rel=float(torch.linalg.norm((Mbest - M0)[mask]) / torch.linalg.norm(M0[mask])),
                    frac_zero_after=float((Mbest[mask] == 0).float().mean()),
                    n_negative_after=int((Mbest[mask] < 0).sum()), secs=round(time.time() - t0, 1)))
    # per class val recall
    with torch.no_grad():
        preds = []
        for i in range(0, len(Hval), 1024):
            lg, _ = logits(Hval[i:i + 1024], Mbest); preds.append(lg.argmax(1))
        p = torch.cat(preds)
        rec["per_class_recall"] = [float((p[yv == k] == k).float().mean()) for k in range(10)]
    print(f"[{tag}] DONE pre {pre_acc:.4f} -> best {best:.4f} (ep {best_ep}), final {tail_acc:.4f}, dF_rel {rec['delta_fro_rel']:.3f}, zero_frac {rec['frac_zero_after']:.3f}, {rec['secs']}s", flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    if args.save:
        torch.save(dict(M=Mbest.cpu(), M0=M0.cpu(), mask=mask.cpu(), R=R.cpu(), mu=mu.cpu(), s=s.cpu(), rec=rec, args=vars(args)), args.save)


if __name__ == "__main__":
    main()
