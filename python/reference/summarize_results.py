"""Aggregate result jsonl files into mean +- SD tables (markdown) and a CSV."""
import json, glob, sys, collections
import numpy as np

import os
ROOT = os.environ.get("FRUITFLY_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "work", "python_reference"))


def load(pattern):
    rows = []
    for f in sorted(glob.glob(f"{ROOT}/results/{pattern}")):
        for line in open(f):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def ms(v):
    v = np.array(v) * 100
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def steps_to(r, thr):
    for s in r.get("step_trace", []):
        if s["val_acc"] >= thr:
            return s["samples"]
    for t in r.get("trace", []):
        if t["val_acc"] >= thr:
            return (t["ep"] + 1) * r.get("n_train", 54000)
    return None


def table(rows, key_cols, metric="best_val_acc"):
    g = collections.defaultdict(list)
    for r in rows:
        g[tuple(r.get(k) for k in key_cols)].append(r)
    out = {}
    for k, rs in g.items():
        out[k] = dict(n=len(rs), best=ms([r["best_val_acc"] for r in rs]), final=ms([r["final_val_acc"] for r in rs]),
                      pre=ms([r["pre_val_acc"] for r in rs]), maj=rs[0].get("majority_baseline"),
                      best_mean=float(np.mean([r["best_val_acc"] for r in rs])),
                      final_mean=float(np.mean([r["final_val_acc"] for r in rs])),
                      s90=[steps_to(r, 0.9) for r in rs] if "step_trace" in rs[0] or "trace" in rs[0] else None)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "sym"
    if which == "sym":
        rows = load("sym_*.jsonl")
        T = table(rows, ["task", "group"])
        tasks = list(dict.fromkeys(r["task"] for r in rows))
        groups = list(dict.fromkeys(r["group"] for r in rows))
        print("| task | " + " | ".join(groups) + " |"); print("|---" * (len(groups) + 1) + "|")
        for t in tasks:
            cells = []
            for gname in groups:
                v = T.get((t, gname))
                cells.append("" if v is None else (v["final"] if gname in ("shuffle", "digits_shuffle") else v["best"]))
            print(f"| {t} | " + " | ".join(cells) + " |")
        print("\nchance/majority & pre:", {t: (T[(t, 'main')]['maj'], T[(t, 'main')]['pre']) for t in tasks if (t, 'main') in T})
        print("\nsamples to 90% val (main):", {t: T[(t, 'main')]['s90'] for t in tasks if (t, 'main') in T})
        print("samples to 90% val (digits_main):", {t: T[(t, 'digits_main')]['s90'] for t in tasks if (t, 'digits_main') in T})
    elif which == "pairs":
        rows = load("mnist_pairs.jsonl")
        T = table(rows, ["task", "pairs", "group"])
        for k in sorted(T, key=lambda k: (k[0], k[2])):
            v = T[k]; print(k, "n", v["n"], "pre", v["pre"], "best", v["best"], "final", v["final"], "maj", round(v["maj"] * 100, 2))
    elif which == "loop":
        rows = load("loop.jsonl")
        T = table(rows, ["task", "pairs", "group"])
        for k in sorted(T, key=lambda k: (k[0], k[2])):
            v = T[k]; print(k, "n", v["n"], "pre", v["pre"], "best", v["best"], "final", v["final"], "maj", round(v["maj"] * 100, 2))
