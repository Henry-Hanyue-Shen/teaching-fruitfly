"""Across-seed summary of the traced 8-epoch curriculum runs: the measures fixed in PREREG_LONG.md. Descriptive, no tests.

  python3 trace_summary.py --brain DIR DIR DIR --nobrain DIR ... --out OUTDIR
Writes epochs.csv (one row per run and epoch) and summary.json.
"""
import argparse, csv, json, os
import numpy as np

OOD = ("family", "parameter", "composition"); HEADS = ("derivative", "monotonicity", "extrema", "concavity")


def one(d):
    L = lambda n: np.load(os.path.join(d, n)); ex, tt, pt, W = L("examples.npz"), L("train_trace.npz"), L("probe_trace.npz"), L("weights.npz")
    meta = json.load(open(os.path.join(d, "meta.json"))); rows = []
    def correct(z, Y): c = (np.nan_to_num(z.astype(np.float32), nan=-1e9).argmax(2) == Y).astype(float); c[Y < 0] = np.nan; return c
    c, sp, fam = correct(pt["logits"], ex["Y"][pt["id"]]), ex["split"][pt["id"]], ex["family"][pt["id"]]
    w0 = W["w0"]; keys = W.files; snaps = W["w"]; eps = np.unique(pt["epoch"])
    for i, e in enumerate(eps):
        m = pt["epoch"] == e; acc = {s: 100 * np.nanmean(np.nanmean(c[m & (sp == s)], 0)) for s in ("val", "valood", *OOD)}
        w = snaps[i]
        rows.append({"epoch": int(e) + 1, **acc, "ood": np.mean([acc[s] for s in OOD]),
                     "conc_exp": 100 * np.nanmean(c[m & (fam == "exp"), 3]), "conc_softplus": 100 * np.nanmean(c[m & (fam == "softplus"), 3]),
                     "drift": float(np.linalg.norm(w - w0) / np.linalg.norm(w0)), "at_zero": int((w <= 0).sum()), "at_cap": int((w >= 200).sum())})
    ct = correct(tt["logits"], ex["Y"][tt["id"]]); ids = np.unique(tt["id"]); E = int(tt["epoch"].max()) + 1
    M = np.full((len(ids), E, 4), np.nan); M[np.searchsorted(ids, tt["id"]), tt["epoch"]] = ct
    forget = ((M[:, 1:] == 0) & (M[:, :-1] == 1)).sum((0, 1))
    ood = [r["ood"] for r in rows]
    return {"name": meta["name"], "seed": meta["seed"], "rows": rows, "forgetting": dict(zip(HEADS, map(int, forget))),
            "largest_ood_drop": max([0.0] + [ood[i - 1] - ood[i] for i in range(2, len(ood))])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--brain", nargs="+"); ap.add_argument("--nobrain", nargs="+"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); S, flat = {}, []
    for arm, ds in (("brain", a.brain), ("nobrain", a.nobrain)):
        R = [one(d) for d in ds]; flat += [{"arm": arm, "seed": r["seed"], **{k: round(v, 3) if isinstance(v, float) else v for k, v in q.items()}} for r in R for q in r["rows"]]
        ms = lambda v: [float(np.mean(v)), float(np.std(v, ddof=1))]
        S[arm] = {"n": len(R), "seeds": [r["seed"] for r in R],
                  "epoch_ood": [ms([r["rows"][e]["ood"] for r in R]) for e in range(len(R[0]["rows"]))],
                  "epoch_valood": [ms([r["rows"][e]["valood"] for r in R]) for e in range(len(R[0]["rows"]))],
                  "drift_after_epoch_1": [r["rows"][1]["drift"] for r in R], "drift_final": [r["rows"][-1]["drift"] for r in R],
                  "clamped_zero_after_epoch_1": [r["rows"][1]["at_zero"] for r in R], "clamped_cap_after_epoch_1": [r["rows"][1]["at_cap"] for r in R],
                  "clamped_zero_final": [r["rows"][-1]["at_zero"] for r in R], "clamped_cap_final": [r["rows"][-1]["at_cap"] for r in R],
                  "zero_at_init": [r["rows"][0]["at_zero"] for r in R],
                  "forgetting": {h: [r["forgetting"][h] for r in R] for h in HEADS}, "largest_ood_drop": [r["largest_ood_drop"] for r in R],
                  "conc_exp": [[r["rows"][e]["conc_exp"] for e in range(len(R[0]["rows"]))] for r in R], "conc_softplus": [[r["rows"][e]["conc_softplus"] for e in range(len(R[0]["rows"]))] for r in R]}
    w = csv.DictWriter(open(os.path.join(a.out, "epochs.csv"), "w", newline=""), fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
    json.dump(S, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    for arm, s in S.items():
        print(arm, "n =", s["n"]); print("  OOD by epoch:", " ".join(f"{m:.1f}±{d:.1f}" for m, d in s["epoch_ood"]))
        for k in list(s)[4:]: print(" ", k, json.dumps(s[k], default=float) if k.startswith("conc") is False else [[round(x) for x in r] for r in s[k]])
