"""Condense Rust `fruitfly bench` outputs into compact committed tables (stdlib only).

    python python/tools/curate_rust_results.py --runs work/bench/*/runs.jsonl --out results/rust

Writes:
  runs_symbolic.csv     one row per run (no traces)
  summary_symbolic.csv  mean +- SD over seeds per (condition, task), accuracies in %
  comparison_with_python.csv  Rust vs Python-reference summary for every (condition, task) run by both
  learning_curves_symbolic.csv  step-level val accuracy for the plastic condition
"""
import argparse
import csv
import json
import os
import statistics as st
from collections import OrderedDict

FIELDS = ["suite", "condition", "task", "legacy_task", "n_classes", "seed", "rule", "epochs", "lr", "n_train", "n_val",
          "kc_active_frac", "majority_baseline", "pre_val_acc", "best_val_acc", "best_epoch", "final_val_acc",
          "final_train_acc", "n_trainable_edges", "n_silent_mbon_init", "secs"]


def agg(xs):
    xs = [100 * x for x in xs]
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--python-summary", default="results/python_reference/summary_symbolic.csv")
    ap.add_argument("--out", default="results/rust")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs = [json.loads(l) for p in a.runs for l in open(p) if l.strip()]
    recs.sort(key=lambda r: (r["condition"], r["task"], r["seed"]))
    with open(f"{a.out}/runs_symbolic.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in recs:
            w.writerow({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items() if k in FIELDS})
    groups = OrderedDict()
    for r in recs:
        groups.setdefault((r["condition"], r["task"]), []).append(r)
    with open(f"{a.out}/summary_symbolic.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "task", "n_seeds", "seeds", "epochs", "n_train", "n_val", "majority_pct", "pre_pct",
                    "best_mean_pct", "best_sd_pct", "final_mean_pct", "final_sd_pct", "final_train_mean_pct"])
        for (c, t), rs in groups.items():
            bm, bs = agg([r["best_val_acc"] for r in rs])
            fm, fs = agg([r["final_val_acc"] for r in rs])
            tr = [r["final_train_acc"] for r in rs if r["final_train_acc"] is not None]
            w.writerow([c, t, len(rs), " ".join(str(r["seed"]) for r in rs), rs[0]["epochs"], rs[0]["n_train"], rs[0]["n_val"],
                        f"{100 * rs[0]['majority_baseline']:.2f}", f"{agg([r['pre_val_acc'] for r in rs])[0]:.2f}",
                        f"{bm:.2f}", f"{bs:.2f}", f"{fm:.2f}", f"{fs:.2f}", f"{agg(tr)[0]:.2f}" if tr else ""])
    py = {}
    if os.path.exists(a.python_summary):
        for row in csv.DictReader(open(a.python_summary)):
            py[(row["condition"], row["task"])] = row
    with open(f"{a.out}/comparison_with_python.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "task", "python_best_mean_pct", "python_best_sd_pct", "python_n_seeds",
                    "rust_best_mean_pct", "rust_best_sd_pct", "rust_n_seeds", "rust_minus_python_pp"])
        for (c, t), rs in groups.items():
            p = py.get((c, t))
            if not p:
                continue
            bm, bs = agg([r["best_val_acc"] for r in rs])
            w.writerow([c, t, p["best_mean_pct"], p["best_sd_pct"], p["n_seeds"], f"{bm:.2f}", f"{bs:.2f}", len(rs),
                        f"{bm - float(p['best_mean_pct']):+.2f}"])
    with open(f"{a.out}/learning_curves_symbolic.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "seed", "step", "samples", "val_acc"])
        for r in recs:
            if r["condition"] == "plastic":
                for s in r["step_trace"]:
                    w.writerow([r["task"], r["seed"], s["step"], s["samples"], round(s["val_acc"], 5)])
    print(f"{len(recs)} runs, {len(groups)} groups -> {a.out}")


if __name__ == "__main__":
    main()
