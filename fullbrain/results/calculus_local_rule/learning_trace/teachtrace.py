"""Event-level teaching/training trace for run_t.py (--trace).  (Named teachtrace, NOT trace: a file called trace.py would shadow the stdlib module, cf. the queue.py incident.).  Pure observer: it never writes to w, bias, the decoder, the
dataset or any RNG used by training.  Everything is computed from tensors the training step already produced (pre-update
forward of each batch) plus extra no-update probe forwards at epoch boundaries.

Output directory  {WS}/trace/{name}/  (schema: TRACE_SCHEMA.md)
  meta.json          code/data/topology fingerprints, args, device, timing
  manifest.json      curriculum/teaching manifest (static diet + deterministic schedule) ; manifest_perm.npz (per-epoch order)
  examples.npz       one row per dataset example: id, split, family, source, labels, ...
  train_trace.npz    one row per training exposure (epoch x example): logits, pred, loss, margin, DA norm, KC/MBON activity
  step_trace.npz     one row per plastic update (batch): lr, |dw|, drift, clamp counts, batch loss/acc per head
  probe_trace.npz    per probe epoch x probe example: logits/pred/loss (no weight update) ; probe_summary in events.jsonl
  weights.npz        w and MBON bias after every epoch (+ w0) ; float32, exact
  events.jsonl       chronological event records (run_start, schedule, epoch_start/end, probe, snapshot, run_end)
"""
import os, sys, json, time, hashlib, socket, subprocess, glob
import numpy as np, torch

CODE = os.path.dirname(os.path.abspath(__file__))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def file_sha(p):
    return sha(open(p, "rb").read())


def code_fingerprint():
    own = {os.path.basename(p): file_sha(p) for p in sorted(glob.glob(f"{CODE}/*.py") + glob.glob(f"{CODE}/*.json"))}
    ext = {}
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None) or ""
        if f.startswith("/tmp/hshen14_") and not f.startswith(CODE) and f.endswith(".py"):
            ext[f] = file_sha(f)
    agg = sha(json.dumps([own, sorted(ext.items())], sort_keys=True).encode())
    try:
        head = subprocess.run(["git", "-C", CODE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", CODE, "status", "--porcelain", "."], capture_output=True, text=True).stdout.strip()
    except Exception:
        head, dirty = None, None
    return {"aggregate_sha256": agg, "own_files": own, "readonly_imported_files": ext, "git_head": head,
            "git_dirty_files": dirty.splitlines() if dirty else []}


# ---------------------------------------------------------------- dlo curriculum provenance (exact replay of diet.rnd)
def dlo_kinds(n, kmax, seed):
    """Replays diet.rnd's RNG stream draw-for-draw and returns the generator kind of every accepted curve.
    kind: fourier | cubic | monotone ; parity: even(d'(0)=0 by construction) | odd(concavity 0) | none ; n_rejected."""
    sys.path.insert(0, "/tmp/hshen14_fruitfly_fullbrain_20261231/pyexp/calculus"); import data_encoders as de
    r = np.random.default_rng(seed); x = de.XD; kinds, par, C = [], [], []; rej = 0
    while len(C) < n:
        t = r.random(); K = r.integers(2, 5); w = r.uniform(.2, kmax, K) * np.pi; a = r.normal(size=K); ph = r.uniform(0, 2 * np.pi, K)
        s = r.random()
        if s < .17: ph[:] = np.pi / 2
        elif s < .34: ph[:] = 0
        arg = w[:, None] * x + ph[:, None]
        y = a @ np.sin(arg); d = (a * w) @ np.cos(arg)
        kind = "fourier"
        if t < .2:
            c = r.normal(size=4) * [1, 1, 1, 1.5]
            if s < .17: c[1] = c[3] = 0
            elif s < .34: c[2] = 0
            y = c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x ** 3; kind = "cubic"
        elif t < .45:
            f = y; d = f * f; y = np.concatenate([[0], np.cumsum((d[1:] + d[:-1]) / 2)]) * (x[1] - x[0]); kind = "monotone"
        y = y - y.mean(); m = np.abs(y).max()
        if m < 1e-6:
            rej += 1; continue
        sc = r.uniform(.15, .65) * r.choice([-1, 1]) / 1.4 / m; y = y * sc + r.uniform(-.1, .1) / 1.4
        C.append(y[::32]); kinds.append(kind); par.append("even" if s < .17 else "odd" if s < .34 else "none")
    return np.array(C, np.float32), kinds, par, rej


def example_table(D, diet_name, base_D):
    """base_D: dataset before the diet (to mark replaced rows).  Returns dict of columns (numpy)."""
    import enc
    N = len(D["Y"]); split = np.empty(N, object); fam = np.empty(N, object); src = np.empty(N, object); par = np.empty(N, object)
    for s, sl in D["split"].items():
        split[sl] = s
    meta = D["meta"]
    for i in range(len(meta)):
        fam[i] = meta[i][0]
    vo = D["split"].get("valood")
    if vo is not None:
        import valood
        for j, i in enumerate(range(vo.start, vo.stop)):
            fam[i] = valood.FAM[j % 4]
    jump = np.zeros(N, np.int8); jump[:len(meta)] = [int(m[5]) for m in meta]
    src[:] = "base"; par[:] = ""
    replaced = np.zeros(N, bool)
    if diet_name != "base":
        replaced = ~((D["curves"] == base_D["curves"]).all(1) & (D["Y"] == base_D["Y"]).all(1))
        rid = np.nonzero(replaced)[0]
        if diet_name in ("dlo", "dhi"):
            C, kinds, pars, rej = dlo_kinds(len(rid), {"dlo": .85, "dhi": 2.}[diet_name], 9001)
            assert np.array_equal(C, D["curves"][rid]), "dlo replay mismatch"
            for i, k, p in zip(rid, kinds, pars):
                src[i] = f"{diet_name}_{k}"; par[i] = p; fam[i] = f"{diet_name}_{k}"; jump[i] = 0
        else:
            for i in rid:
                src[i] = diet_name; jump[i] = 0
    return {"id": np.arange(N, dtype=np.int32), "split": split.astype("U12"), "family": fam.astype("U24"),
            "source": src.astype("U16"), "dlo_parity": par.astype("U5"), "jump": jump, "replaced_by_diet": replaced,
            "Y": D["Y"].astype(np.int8), "curve": D["curves"].astype(np.float32)}


class Tracer:
    def __init__(self, ws, name, E, a):
        self.dir = f"{ws}/trace/{name}"; os.makedirs(self.dir, exist_ok=True)
        self.E, self.a = E, a; self.t0 = time.time()
        self.ev = open(f"{self.dir}/events.jsonl", "w")
        self.H = len(E.D["tasks"]); self.C = max(E.D["n_classes"])
        self.rows = {k: [] for k in ["epoch", "step", "pos", "id", "logits", "loss", "da_norm", "mbon_mean", "mbon_active",
                                     "kc_active", "kc_mean"]}
        self.steps = {k: [] for k in ["epoch", "step", "sched", "lr_eff", "dw_l2", "drift_l2", "n_at0", "n_atmax", "bias_absmax",
                                      "batch_n_labelled", "batch_loss", "batch_acc"]}
        self.probe = {k: [] for k in ["epoch", "id", "logits", "loss"]}; self.probe_sum = []
        self.W, self.B, self.wep = [], [], []; self.timing = {"epoch_train_s": [], "probe_s": [], "trace_overhead_s": 0.0}

    def event(self, kind, **kw):
        self.ev.write(json.dumps({"t": round(time.time() - self.t0, 3), "event": kind, **kw}) + "\n"); self.ev.flush()

    # ---------------------------------------------------------------- start: meta + manifest + examples
    def start(self, base_D, topo0):
        E, a = self.E, self.a; D = E.D
        ex = example_table(D, a.diet, base_D); self.ex = ex
        np.savez_compressed(f"{self.dir}/examples.npz", **ex)
        fp = {"curves_sha256": sha(np.ascontiguousarray(D["curves"]).tobytes()), "Y_sha256": sha(np.ascontiguousarray(D["Y"]).tobytes()),
              "per_split": {s: sha(np.ascontiguousarray(D["curves"][sl]).tobytes() + np.ascontiguousarray(D["Y"][sl]).tobytes())[:16]
                            for s, sl in D["split"].items()},
              "base_dataset_npz_sha256": file_sha(f"{__import__('enc').CALC}/dataset.npz")}
        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        self.meta = {"name": a.name, "args": vars(a), "seed": a.seed, "topology_before": topo0, "code": code_fingerprint(),
                     "dataset": fp, "device": dev, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                     "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__, "host": socket.gethostname(),
                     "pid": os.getpid(), "start_unix": time.time(), "start_local": time.strftime("%F %T %Z"),
                     "argv": sys.argv, "trace_version": 1}
        json.dump(self.meta, open(f"{self.dir}/meta.json", "w"), indent=1)
        tr = D["split"]["train"]; n = tr.stop - tr.start; Ytr = D["Y"][tr]
        steps_per_ep = -(-n // a.bs)
        src = ex["source"][tr]
        man = {"kind": "STATIC training diet (not adaptive tutoring): the set of training examples and the order in which they are "
                       "shown are fully determined before training by (--diet, --seed); nothing the model does changes what it is taught.",
               "adaptive": False, "diet": a.diet,
               "diet_definition": {"base": "phase-2 C5 calculus train split (3072 curves; 1536 jump curves unlabelled on all 4 heads)",
                                   "moreid": "the all-unlabelled jump rows replaced by fresh curves from the same 5 train families "
                                             "(data_encoders.make_split seed 9001)",
                                   "dlo": "the all-unlabelled jump rows replaced by random smooth curves (diet.rnd, kmax .85, seed 9001): "
                                          "random Fourier sums (freq <= .85 pi), random cubic polys (p=.2), monotone integrals of F^2 "
                                          "(p=.25); 17% forced even (d'(0)=0), 17% forced odd (f''(0)=0)"}.get(a.diet),
               "generator_seed": (9001 if a.diet != "base" else None),
               "generator_seed_note": "diet.apply is called with its default seed=0, so the replacement curves are IDENTICAL for every "
                                      "training --seed (only order/decoder/NoBrain wiring vary with --seed).",
               "train_n": int(n), "train_range": [tr.start, tr.stop],
               "n_replaced_by_diet": int(ex["replaced_by_diet"][tr].sum()),
               "train_source_counts": {k: int(v) for k, v in zip(*np.unique(src, return_counts=True))},
               "train_family_counts": {k: int(v) for k, v in zip(*np.unique(ex["family"][tr], return_counts=True))},
               "dlo_parity_counts": {k: int(v) for k, v in zip(*np.unique(ex["dlo_parity"][tr], return_counts=True))},
               "train_labelled_per_head": {t: int((Ytr[:, h] >= 0).sum()) for h, t in enumerate(D["tasks"])},
               "train_class_counts_per_head": {t: np.bincount(Ytr[:, h][Ytr[:, h] >= 0], minlength=D["n_classes"][h]).tolist()
                                               for h, t in enumerate(D["tasks"])},
               "n_all_unlabelled_train_rows": int((Ytr < 0).all(1).sum()),
               "schedule": {"epochs": a.epochs, "batch_size": a.bs, "steps_per_epoch": steps_per_ep, "total_steps": a.epochs * steps_per_ep,
                            "order": "epoch e uses perm_e = rng.permutation(n) with rng = np.random.default_rng(seed) drawn sequentially "
                                     "(e=0..E-1); batches are contiguous slices of perm_e; last batch may be short",
                            "lr": f"eta * sched_k / n_groups, sched_k = 0.5(1+cos(pi k/total_steps)) ('{a.sched}'), eta={a.eta}",
                            "rule": a.expr, "decay": a.decay, "early_stopping": None,
                            "probes": "no-update forward passes at init and after every epoch; they do not feed back into training"},
               "probe_sets": self.probe_sets()}
        json.dump(man, open(f"{self.dir}/manifest.json", "w"), indent=1)
        self.event("run_start", topology=topo0, code_sha=self.meta["code"]["aggregate_sha256"], data_sha=fp["curves_sha256"])
        self.event("schedule", **man["schedule"], diet=a.diet, adaptive=False, n_replaced=man["n_replaced_by_diet"])
        self.perms = []

    def probe_sets(self):
        import enc
        p = self.a.probe_sets
        return list(enc.EVAL) if p == "all" else p.split(",")

    # ---------------------------------------------------------------- per-batch (called with PRE-update forward outputs)
    def batch(self, ep, k, pos, idx, Y, groups, decs, rr, das, sched, w_old, w_new, bias):
        t = time.time(); B = len(idx)
        with torch.no_grad():
            L = torch.full((B, self.H, self.C), float("nan"), device=Y.device); loss = torch.full((B, self.H), float("nan"), device=Y.device)
            for (hs, _), dec, r in zip(groups, decs, rr):
                for j, h in enumerate(hs):
                    z = dec.logits_h(r["MBON"], j); L[:, h, :z.shape[1]] = z
                    m = Y[:, h] >= 0
                    if m.any():
                        loss[m, h] = torch.nn.functional.cross_entropy(z[m], Y[m, h], reduction="none")
            da_n = torch.stack([d.norm(dim=1) for d in das], 1)                       # [B, n_groups]
            mb = torch.stack([r["MBON"] for r in rr], 1)                              # [B, g, M]
            kc = torch.stack([r["KC"].float() for r in rr], 1)                        # [B, g, K]
            R = self.rows
            R["epoch"].append(np.full(B, ep, np.int16)); R["step"].append(np.full(B, k, np.int32))
            R["pos"].append(np.arange(pos, pos + B, dtype=np.int32)); R["id"].append(np.asarray(idx, np.int32))
            R["logits"].append(L.half().cpu().numpy()); R["loss"].append(loss.cpu().numpy().astype(np.float32))
            R["da_norm"].append(da_n.cpu().numpy().astype(np.float32))
            R["mbon_mean"].append(mb.mean(2).cpu().numpy().astype(np.float32)); R["mbon_active"].append((mb > .5).float().mean(2).cpu().numpy().astype(np.float16))
            R["kc_active"].append((kc > .5).float().mean(2).cpu().numpy().astype(np.float16)); R["kc_mean"].append(kc.mean(2).cpu().numpy().astype(np.float32))
            S = self.steps; w0 = self.E.w0
            lab = (Y >= 0)
            pred = L.nan_to_num(-1e9).argmax(2)
            S["epoch"].append(ep); S["step"].append(k); S["sched"].append(sched)
            S["lr_eff"].append(self.a.eta * sched / len(groups))
            S["dw_l2"].append(float((w_new - w_old).norm())); S["drift_l2"].append(float((w_new - w0).norm()))
            S["n_at0"].append(int((w_new <= 0).sum())); S["n_atmax"].append(int((w_new >= 200.0).sum()))
            S["bias_absmax"].append(float(bias.abs().max()))
            S["batch_n_labelled"].append(lab.sum(0).cpu().numpy().astype(np.int32))
            S["batch_loss"].append(torch.where(lab, loss, torch.zeros_like(loss)).sum(0).div(lab.sum(0).clamp(min=1)).cpu().numpy())
            S["batch_acc"].append(((pred == Y) & lab).float().sum(0).div(lab.sum(0).clamp(min=1)).cpu().numpy())
        self.timing["trace_overhead_s"] += time.time() - t

    # ---------------------------------------------------------------- epoch boundary: probe + snapshot + flush
    def probe_eval(self, ep, w):
        """No-update forward on the probe sets.  Does not touch E.preds, w, bias or decoders."""
        t = time.time(); E = self.E; summ = {}
        with torch.no_grad():
            for s in self.probe_sets():
                sl = E.D["split"][s]; F = E.features(w, sl)
                Y = torch.tensor(E.D["Y"][sl], device="cuda"); B = len(Y)
                L = torch.full((B, self.H, self.C), float("nan"), device="cuda"); loss = torch.full((B, self.H), float("nan"), device="cuda")
                for (hs, _), dec, Fm in zip(E.groups, E.decs, F["MBON"]):
                    for j, h in enumerate(hs):
                        z = dec.logits_h(Fm, j); L[:, h, :z.shape[1]] = z; m = Y[:, h] >= 0
                        if m.any(): loss[m, h] = torch.nn.functional.cross_entropy(z[m], Y[m, h], reduction="none")
                pred = L.nan_to_num(-1e9).argmax(2); lab = Y >= 0
                acc = (((pred == Y) & lab).float().sum(0) / lab.sum(0).clamp(min=1)).cpu().numpy()
                ls = (torch.where(lab, loss, torch.zeros_like(loss)).sum(0) / lab.sum(0).clamp(min=1)).cpu().numpy()
                summ[s] = {"acc": [round(float(x), 5) for x in acc], "mean_acc": round(float(acc.mean()), 5),
                           "loss": [round(float(x), 5) for x in ls], "health": F["stats"]}
                self.probe["epoch"].append(np.full(B, ep, np.int16)); self.probe["id"].append(np.arange(sl.start, sl.stop, dtype=np.int32))
                self.probe["logits"].append(L.half().cpu().numpy()); self.probe["loss"].append(loss.cpu().numpy().astype(np.float32))
        dt = time.time() - t; self.timing["probe_s"].append(round(dt, 2))
        self.probe_sum.append({"epoch": ep, **summ}); self.event("probe", epoch=ep, sec=round(dt, 2), **summ)
        return summ

    def snapshot(self, ep, w, bias):
        self.W.append(w.detach().cpu().numpy().astype(np.float32).copy()); self.B.append(bias.detach().cpu().numpy().astype(np.float32).copy())
        self.wep.append(ep)
        w0 = self.E.w0.cpu().numpy(); wn = self.W[-1]
        d = wn - w0; em = self.E.b.em.cpu().numpy()
        per_m = np.bincount(em, weights=d * d, minlength=self.E.b.M) ** .5
        self.event("snapshot", epoch=ep, w_l2=float(np.linalg.norm(wn)), drift_l2=float(np.linalg.norm(d)),
                   drift_rel_l2=float(np.linalg.norm(d) / np.linalg.norm(w0)),
                   n_at0=int((wn <= 0).sum()), n_atmax=int((wn >= 200).sum()), frac_changed=float((np.abs(d) > 1e-6).mean()),
                   mbon_drift_top5=np.argsort(-per_m)[:5].tolist(), n_mbon_drift_gt1=int((per_m > 1).sum()))

    def epoch_start(self, ep, perm):
        self.perms.append(np.asarray(perm, np.int32)); self.event("epoch_start", epoch=ep, first_ids=np.asarray(perm[:8]).tolist())

    def epoch_end(self, ep, train_sec, train_loss):
        self.timing["epoch_train_s"].append(round(train_sec, 2))
        self.event("epoch_end", epoch=ep, train_sec=round(train_sec, 2), train_loss=train_loss)

    def flush(self):
        cat = lambda v: np.concatenate(v) if v else np.zeros(0)
        np.savez_compressed(f"{self.dir}/train_trace.npz", **{k: cat(v) for k, v in self.rows.items()},
                            heads=np.array(self.E.D["tasks"]))
        st = {k: (np.stack(v) if v and isinstance(v[0], np.ndarray) else np.array(v)) for k, v in self.steps.items()}
        np.savez_compressed(f"{self.dir}/step_trace.npz", **st)
        np.savez_compressed(f"{self.dir}/probe_trace.npz", **{k: cat(v) for k, v in self.probe.items()})
        np.savez_compressed(f"{self.dir}/weights.npz", epoch=np.array(self.wep, np.int16), w=np.stack(self.W) if self.W else np.zeros(0),
                            bias=np.stack(self.B) if self.B else np.zeros(0), w0=self.E.w0.cpu().numpy(),
                            ek=self.E.b.ek.cpu().numpy(), em=self.E.b.em.cpu().numpy())
        np.savez_compressed(f"{self.dir}/manifest_perm.npz", perm=np.stack(self.perms) if self.perms else np.zeros(0))
        json.dump(self.probe_sum, open(f"{self.dir}/probe_summary.json", "w"), indent=1)

    def end(self, res):
        self.flush()
        self.meta.update({"topology_after": res.get("topology_after"), "wall_s": res.get("wall_s"), "timing": self.timing,
                          "end_local": time.strftime("%F %T %Z"),
                          "final_eval_mean": {s: v["mean"] for s, v in res.get("final_eval", {}).items()}})
        json.dump(self.meta, open(f"{self.dir}/meta.json", "w"), indent=1)
        self.event("run_end", wall_s=res.get("wall_s"), topology_unchanged=res.get("topology_after") == self.meta["topology_before"],
                   timing=self.timing)
