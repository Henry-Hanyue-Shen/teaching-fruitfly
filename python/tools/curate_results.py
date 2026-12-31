"""Curate the Python-reference result logs into compact CSV tables for results/python_reference/.

Reads the original one-record-per-run JSONL files (with full epoch/step traces) and writes:
  runs_<battery>.csv     one row per run (no traces): condition, task, seed, sizes, accuracies
  summary_<battery>.csv  mean +- SD over seeds per (condition, task), accuracies in %
  learning_curves_symbolic.csv  step-level validation accuracy for the main symbolic condition

Task names are mapped to the canonical snake_case names used by the Rust crate (legacy name kept).
Only completed batteries are read; the aborted 60-epoch/contended partial runs are excluded.

    python python/tools/curate_results.py --src <old logic/results dir> --out results/python_reference
"""
import argparse
import collections
import csv
import glob
import json
import os

import numpy as np

CANON = {"maj5": "majority5", "mux": "mux2to1", "rand4": "random_table4", "rand8": "random_table8",
         "add3x3mod8": "add3x3_mod8", "cmp3": "greater3", "eq3": "equal3", "listops1_op0": "listops1_max",
         "listops1_op1": "listops1_min", "listops1_op2": "listops1_sum_mod8", "listops1_op3": "listops1_absdiff",
         "d_left_digit": "digits_left", "d_xor_parity": "digits_xor_parity", "d_and_odd": "digits_and_odd",
         "d_greater": "digits_greater", "d_same": "digits_same", "d_sum_mod10": "digits_sum_mod10", "d_sum19": "digits_sum"}
# legacy group -> condition name used by the Rust crate (docs/benchmarks.md)
COND = {"main": "plastic", "frozen": "frozen", "shuffle": "shuffled_labels", "local_rule": "local_rule", "local": "local_rule",
        "linear_kc": "linear_kc", "pnkc_rewire": "alpn_kc_rewired", "kcmbon_rewire": "kc_mbon_shuffle_weights",
        "holdout25": "holdout25", "single_rail": "single_rail", "kcsub1000": "kc_subset1000", "long200": "long200"}
BATTERIES = {
    "symbolic": ["sym_main.jsonl", "sym_frozen.jsonl", "sym_ctrl.jsonl", "sym_long.jsonl", "sym_single.jsonl",
                 "sym_kcsub.jsonl", "sym_digits.jsonl"],
    "mnist_pairs": ["mnist_pairs.jsonl"],
    "mnist_pairs_loop": ["loop.jsonl"],
}
FIELDS = ["condition", "legacy_group", "task", "legacy_task", "n_classes", "seed", "rule", "epochs", "lr", "n_train",
          "n_val", "majority_baseline", "pre_val_acc", "best_val_acc", "best_epoch", "final_val_acc", "final_train_acc",
          "n_trainable", "extra"]


def condition(r):
    g = r.get("group", "")
    if g.startswith("digits_"):
        g = g[len("digits_"):]
    if "loop" in r:  # loop battery: group names already descriptive (mk_plastic, none_samepath, ...)
        return r["group"]
    if r.get("interface") == "mnist_pair_splithalf":
        return COND.get(g, g) + (f"_pairs{r.get('pairs')}" if r.get("pairs") == "B" else "")
    return COND.get(g, g)


def rows(path):
    for line in open(path):
        if line.strip():
            yield json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="results/python_reference")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for battery, files in BATTERIES.items():
        recs = [r for f in files for r in rows(os.path.join(a.src, f))]
        out_rows = []
        for r in recs:
            t = r["task"]
            extra = {k: r[k] for k in ("loop", "T", "loop_gain", "loop_frozen", "loop_rewire", "pairs") if k in r}
            out_rows.append(dict(
                condition=condition(r), legacy_group=r.get("group"), task=CANON.get(t, t), legacy_task=t,
                n_classes=r.get("n_cls", ""), seed=r["seed"], rule=r.get("rule", "adam"), epochs=r["epochs"],
                lr=r["lr"], n_train=r.get("n_train", ""), n_val=r.get("n_val", ""),
                majority_baseline=round(r.get("majority_baseline", float("nan")), 5),
                pre_val_acc=round(r["pre_val_acc"], 5), best_val_acc=round(r["best_val_acc"], 5),
                best_epoch=r["best_ep"], final_val_acc=round(r["final_val_acc"], 5),
                final_train_acc="" if r.get("final_train_acc") is None else round(r["final_train_acc"], 5),
                n_trainable=r.get("n_trainable_edges", r.get("n_trainable", "")),
                extra=json.dumps(extra) if extra else ""))
        out_rows.sort(key=lambda x: (x["condition"], x["task"], x["seed"]))
        with open(f"{a.out}/runs_{battery}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(out_rows)
        groups = collections.OrderedDict()
        for x in out_rows:
            groups.setdefault((x["condition"], x["task"]), []).append(x)
        with open(f"{a.out}/summary_{battery}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["condition", "task", "n_seeds", "seeds", "epochs", "majority_pct", "pre_pct", "best_mean_pct",
                        "best_sd_pct", "final_mean_pct", "final_sd_pct"])
            for (c, t), xs in groups.items():
                b = np.array([x["best_val_acc"] for x in xs]) * 100
                fi = np.array([x["final_val_acc"] for x in xs]) * 100
                sd = lambda v: float(v.std(ddof=1)) if len(v) > 1 else 0.0  # noqa: E731
                w.writerow([c, t, len(xs), " ".join(str(x["seed"]) for x in xs), xs[0]["epochs"],
                            f"{100 * xs[0]['majority_baseline']:.2f}", f"{100 * np.mean([x['pre_val_acc'] for x in xs]):.2f}",
                            f"{b.mean():.2f}", f"{sd(b):.2f}", f"{fi.mean():.2f}", f"{sd(fi):.2f}"])
        print(battery, len(out_rows), "runs,", len(groups), "groups")
    with open(f"{a.out}/learning_curves_symbolic.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "seed", "step", "samples", "val_acc"])
        for r in rows(os.path.join(a.src, "sym_main.jsonl")):
            for s in r.get("step_trace", []):
                w.writerow([CANON.get(r["task"], r["task"]), r["seed"], s["step"], s["samples"], round(s["val_acc"], 5)])


if __name__ == "__main__":
    main()
