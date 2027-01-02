"""Runner: plastic full brain + gaze programs + fixed fair decoder on Calculus-I graph heads.

Arms
  frozen : w = counts, no learning; fixed-decoder floor + (optionally) TRAINED linear readouts (reservoir controls; NOT brain
           learning) on pooled KC / MBON / input features under the same program.
  rule   : local three-factor learning of the 62,261 KC->MBON magnitudes (+ optional P2 MBON intrinsic bias), fixed decoder.

Question-conditioned attention (--qprog): heads are partitioned into groups, each with its own gaze program, e.g.
  --qprog "0,3:fix_w3_g8;1,2:scan_w3_s2"  -> derivative/concavity trials fixate x=0, monotonicity/extrema trials sweep.
  Each group = a separate trial of the same stimulus through the same brain/weights; the decoder head h reads only the
  pooled MBONs of its own trial.  A question cue (6 ALPNs per group) is added when --cue.  The gaze program is an EXTERNAL
  sensory policy (like saccade control), not a learned brain computation, unless selected by the search in policy_search.py.

Local rule (per synapse e = KC k -> MBON m; per trial group; averaged over batch):
  dw_e = eta * sched * rule(pre=pooled KC_k/100, post=pooled MBON_m/100, da=DAN_m, us=valence DAN_m, w, w0) - decay (w - w0)
  pooled = the same time-pooling the decoder uses (eligibility trace of the sweep).  w projected to [0, 200].
P2 (--p2 da|homeo|both): per-MBON intrinsic bias b_m (mV), db = eta_b * mean_b da_m  and/or  eta_h*(target - rate_m)/100;
  clipped to [-bmax, bmax].  96 params.  Never touches edges.
"""
import os, sys, json, time, argparse, math
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/tmp/hshen14_fruitfly_fullbrain_20261231/phase2_p1_hl/code")
from tcore import TBrain, FairDecoder
import enc
sys.path.insert(0, "/tmp/hshen14_fruitfly_fullbrain_20261231/phase2_p1_hl/code")
import rules as R  # noqa: E402  (phase-2 AST-audited local-rule DSL)

WS = "/tmp/hshen14_fly_calculus_10h_20270101"
torch.set_num_threads(3)


def parse_groups(qprog, prog, H):
    if not qprog:
        return [(list(range(H)), prog)]
    out = []
    for part in qprog.split(";"):
        hs, p = part.split(":"); out.append(([int(x) for x in hs.split(",")], p))
    assert sorted(sum([g[0] for g in out], [])) == list(range(H)), "every head in exactly one group"
    return out


class Exp:
    def __init__(self, a):
        self.a = a
        import tcore2
        if a.variant in ("nobrain", "nobrain_linear"):
            self.b = tcore2.NoBrain(seed=a.seed, kc_active=a.kc_active, linear=a.variant == "nobrain_linear")
        else:
            self.b = tcore2.XBrain(a.variant, a.init, seed=a.seed)
        self.topo0 = self.b.topology_hash()
        self.D = enc.load(enc.MAIN4 if a.heads == "main4" else a.heads.split(","))
        if a.diet != "base":
            import diet
            self.D = diet.apply(self.D, a.diet)
        H = len(self.D["tasks"])
        self.groups = parse_groups(a.qprog, a.prog, H)
        self.progs = [enc.Program(p, seed=a.seed, cue_heads=(len(self.groups) if a.cue else 0)) for _, p in self.groups]
        self.in_idx = self.b.sets["ALPN"]
        self.bias = torch.zeros(self.b.M, device="cuda"); self.preds = {}
        self.w0 = self.b.w0.clone()
        cal = slice(0, 1024)
        Fs = self.features(self.w0, cal, want_kc=False)
        self.decs = [FairDecoder(F, [self.D["n_classes"][h] for h in hs], seed=a.seed, norm=a.norm, heads=hs,
                                 all_classes=self.D["n_classes"]) for (hs, _), F in zip(self.groups, Fs["MBON"])]

    def pool(self, Z):  # Z [G,B,X]
        if self.a.pool == "mean":
            return Z.float().mean(0)
        if self.a.pool == "end":
            return Z[-1].float()
        if self.a.pool.startswith("last"):
            return Z[-int(self.a.pool[4:]):].float().mean(0)
        raise ValueError(self.a.pool)

    def forward_idx(self, w, idx, want_kc=True, stats=False):
        cur = self.D["curves"][idx]; res = []
        for gi, ((hs, _), pr) in enumerate(zip(self.groups, self.progs)):
            Xs = pr.encode(cur, cue=gi if self.a.cue else None)
            o = self.b.run_seq(w, self.in_idx, Xs, S=self.a.S, R=self.a.R, bias_m=self.bias if self.a.p2 != "none" else None,
                               want_kc=want_kc, stats=stats)
            res.append({"MBON": self.pool(o["MBON"]), "KC": self.pool(o["KC"]) if want_kc else None,
                        "stats": o.get("stats"), "Xpool": Xs.mean(0) if self.a.pool == "mean" else Xs[-1]})
        return res

    def features(self, w, sl, want_kc=False, bs=512, extra_input=False):
        idx = np.arange(sl.start, sl.stop); out = {"MBON": [[] for _ in self.groups], "KC": [[] for _ in self.groups],
                                                    "IN": [[] for _ in self.groups], "stats": []}
        for i in range(0, len(idx), bs):
            rr = self.forward_idx(w, idx[i:i + bs], want_kc=want_kc, stats=True)
            for g, r in enumerate(rr):
                out["MBON"][g].append(r["MBON"])
                if want_kc: out["KC"][g].append(r["KC"].half())
                if extra_input: out["IN"][g].append(r["Xpool"].half())
                out["stats"].append(r["stats"])
        res = {"MBON": [torch.cat(x) for x in out["MBON"]]}
        if want_kc: res["KC"] = [torch.cat(x) for x in out["KC"]]
        if extra_input: res["IN"] = [torch.cat(x) for x in out["IN"]]
        res["stats"] = {k: float(np.mean([s[k] for s in out["stats"]])) for k in out["stats"][0]}
        return res

    def evaluate(self, w, sets):
        out = {}
        for s in sets:
            sl = self.D["split"][s]; F = self.features(w, sl)
            Y = torch.tensor(self.D["Y"][sl], device="cuda")
            acc = [None] * len(self.D["tasks"]); pred = np.zeros((sl.stop - sl.start, len(self.D["tasks"])), np.int8)
            for (hs, _), dec, Fm in zip(self.groups, self.decs, F["MBON"]):
                for j, h in enumerate(hs):
                    acc[h] = dec.acc_h(Fm, Y[:, h], j)
                    pred[:, h] = dec.logits_h(Fm, j).argmax(1).cpu().numpy()
            self.preds[s] = pred
            out[s] = {"acc": acc, "mean": float(np.mean(acc)), "health": F["stats"],
                      "mbon_sd_active": float((torch.cat(F["MBON"]).std(0) > 0.5).float().mean())}
        return out

    def train_rule(self, log):
        a = self.a; fn = R.compile_rule(a.expr)
        tr = self.D["split"]["train"]; n = tr.stop - tr.start
        rng = np.random.default_rng(a.seed); w = self.w0.clone(); hist = []
        steps = a.epochs * math.ceil(n / a.bs); k = 0; b = self.b
        for ep in range(a.epochs):
            perm = rng.permutation(n) + tr.start; t0 = time.time(); Ls = []
            for i in range(0, n, a.bs):
                idx = perm[i:i + a.bs]
                rr = self.forward_idx(w, idx)
                Y = torch.tensor(self.D["Y"][idx], device="cuda")
                sched = 0.5 * (1 + math.cos(math.pi * k / steps)) if a.sched == "cos" else 1.0; k += 1
                dw = torch.zeros_like(w); db = torch.zeros_like(self.bias)
                for (hs, _), dec, r in zip(self.groups, self.decs, rr):
                    da = torch.zeros_like(r["MBON"]); us = torch.zeros_like(r["MBON"]); nh = torch.zeros(len(idx), 1, device="cuda")
                    for j, h in enumerate(hs):
                        d, m = dec.dan_h(r["MBON"], Y[:, h], j); da += d; nh += m
                        us += m * dec.D[j][Y[:, h].clamp(min=0)]
                        Ls.append(dec.loss_h(r["MBON"], Y[:, h], j))
                    da = da / nh.clamp(min=1); us = us / nh.clamp(min=1)
                    pre, post = r["KC"].float() / 100.0, r["MBON"] / 100.0
                    dw += R.apply_rule(fn, w, self.w0, pre[:, b.ek], post[:, b.em], da[:, b.em], us[:, b.em])
                    if a.p2 in ("da", "both"):
                        db += a.eta_b * da.mean(0)
                    if a.p2 in ("homeo", "both"):
                        db += a.eta_h * (a.target - r["MBON"].mean(0)) / 100.0
                ng = len(self.groups)   # A1-C2 fix: average (not sum) the trial groups' updates -> eta comparable across arms
                w = torch.clamp(w + a.eta * sched * dw / ng - a.decay * (w - self.w0), 0.0, R.WMAX)
                if a.p2 != "none":
                    self.bias = torch.clamp(self.bias + sched * db / ng, -a.bmax, a.bmax)
            if a.eval_every <= 0 or (ep + 1) % a.eval_every != 0:
                if ep < a.epochs - 1:
                    hist.append({"epoch": ep, "train_loss": float(np.mean(Ls)), "sec": round(time.time() - t0, 1)}); log(hist[-1]); continue
            ev = self.evaluate(w, enc.SELECT); va = ev["val"]
            hist.append({"epoch": ep, "train_loss": float(np.mean(Ls)), "val_acc": va["acc"], "val_mean": va["mean"],
                         "valood_acc": ev["valood"]["acc"], "valood_mean": ev["valood"]["mean"],
                         "health": va["health"], "bias_mean": float(self.bias.mean()), "bias_absmax": float(self.bias.abs().max()),
                         "sec": round(time.time() - t0, 1)})
            log(hist[-1])
        return w, hist

    def trained_readouts(self, log):
        """Reservoir / no-brain controls with TRAINED linear readouts (NOT brain learning)."""
        from fb_core import train_readout
        ev_sets = enc.EVAL if self.a.final else enc.SELECT   # A1-C1 fix: sealed tests only with --final
        F = {s: self.features(self.w0, self.D["split"][s], want_kc=True, extra_input=True) for s in ["train"] + ev_sets}
        res = {}
        for key in ["KC", "MBON", "IN"]:
            res[key] = {}
            for s in ev_sets:
                acc = [None] * len(self.D["tasks"])
                for g, (hs, _) in enumerate(self.groups):
                    Ytr = torch.tensor(self.D["Y"][self.D["split"]["train"]][:, hs], device="cuda")
                    Yev = torch.tensor(self.D["Y"][self.D["split"][s]][:, hs], device="cuda")
                    r_ = train_readout(F["train"][key][g], Ytr, F[s][key][g], Yev, [self.D["n_classes"][h] for h in hs],
                                       seed=self.a.seed, epochs=self.a.ro_epochs)
                    for j, h in enumerate(hs): acc[h] = r_["final_val"][j]
                res[key][s] = acc
            log({"trained_readout": key, **{s: round(100 * float(np.mean(v)), 1) for s, v in res[key].items()}})
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="rule", choices=["rule", "frozen"])
    ap.add_argument("--prog", default="scan_w3_s2"); ap.add_argument("--qprog", default="")
    ap.add_argument("--cue", action="store_true"); ap.add_argument("--heads", default="main4")
    ap.add_argument("--S", type=int, default=10); ap.add_argument("--R", type=int, default=5)
    ap.add_argument("--pool", default="mean"); ap.add_argument("--norm", default="global")
    ap.add_argument("--variant", default="full", help="full | mb_only (ALPN/KC/MBON edges only: CONTROL, not the fly brain)")
    ap.add_argument("--init", default="counts"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expr", default="pre*da"); ap.add_argument("--eta", type=float, default=2000.)
    ap.add_argument("--decay", type=float, default=0.0); ap.add_argument("--sched", default="cos")
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--p2", default="none"); ap.add_argument("--eta_b", type=float, default=0.0)
    ap.add_argument("--eta_h", type=float, default=0.0); ap.add_argument("--target", type=float, default=10.0)
    ap.add_argument("--bmax", type=float, default=10.0)
    ap.add_argument("--readouts", action="store_true"); ap.add_argument("--ro_epochs", type=int, default=100)
    ap.add_argument("--final", action="store_true", help="evaluate the SEALED test splits (only for pre-registered final runs)")
    ap.add_argument("--eval_every", type=int, default=1, help="selection-split eval every k epochs (0 = last epoch only)")
    ap.add_argument("--kc_active", type=float, default=0.14, help="NoBrain only: fraction of KCs active (APL-like)")
    ap.add_argument("--diet", default="base", help="base | moreid | dlo (5.6 worker's diet.py)")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    os.makedirs(f"{WS}/out", exist_ok=True); os.makedirs(f"{WS}/ckpt", exist_ok=True); os.makedirs(f"{WS}/logs", exist_ok=True)
    logf = open(f"{WS}/logs/{a.name}.jsonl", "a")
    def log(x):
        s = json.dumps(x); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    t0 = time.time(); E = Exp(a)
    log({"args": vars(a), "topology": E.topo0, "groups": [(hs, p) for hs, p in E.groups], "G": [p.G for p in E.progs]})
    sets = enc.EVAL if a.final else enc.SELECT
    res = {"name": a.name, "args": vars(a), "tasks": E.D["tasks"], "topology_before": E.topo0,
           "trainable": {"KC->MBON": E.b.Ep if a.arm == "rule" else 0, "MBON_bias": E.b.M if a.p2 != "none" else 0}}
    # Codex M2 fix (10h sprint, 04:25): before training only the SELECTION splits are evaluated; the sealed init floor is
    # computed after the final weights are fixed.
    res["init_eval"] = E.evaluate(E.w0, enc.SELECT); log({"init": {s: v["mean"] for s, v in res["init_eval"].items()}})
    if a.arm == "rule":
        w, res["history"] = E.train_rule(log)
    else:
        w = E.w0
    if a.final and a.arm == "rule":
        sealed_init = E.evaluate(E.w0, [s for s in sets if s not in enc.SELECT]); res["init_eval"].update(sealed_init)
    res["final_eval"] = E.evaluate(w, sets)
    log({"final": {s: (round(100 * v["mean"], 1), [round(100 * x, 1) for x in v["acc"]]) for s, v in res["final_eval"].items()}})
    if a.readouts:
        res["trained_readouts"] = E.trained_readouts(log)
    res["calib"] = getattr(E.b, "calib", None)
    res["topology_after"] = E.b.topology_hash()
    assert res["topology_after"] == E.topo0, "TOPOLOGY CHANGED"
    wn, w0n = w.cpu().numpy(), E.w0.cpu().numpy()
    res["weights"] = {"drift_rel_l2": float(np.linalg.norm(wn - w0n) / np.linalg.norm(w0n)), "min": float(wn.min()),
                      "max": float(wn.max()), "sign_violations": int((wn < 0).sum()), "nan": bool(np.isnan(wn).any()),
                      "n_zero": int((wn <= 0).sum()), "n_plastic": int(len(wn)),
                      "bias": E.bias.cpu().numpy().round(3).tolist()}
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(f"{WS}/out/{a.name}.json", "w"), indent=1)
    np.savez_compressed(f"{WS}/ckpt/{a.name}.npz", w=wn, w0=w0n, bias=E.bias.cpu().numpy(), ek=E.b.ek.cpu().numpy(),
                        em=E.b.em.cpu().numpy(), **{f"pred_{k}": v for k, v in E.preds.items()}, **{f"g{g}_{k}": v for g, d in enumerate(E.decs) for k, v in d.state().items()})
    log({"done": res["wall_s"], "topology_unchanged": True})


if __name__ == "__main__":
    main()
