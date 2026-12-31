"""Figures for FEASIBILITY_REPORT.md (static PNG; reference palette from the dataviz skill)."""
import json, glob, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
ROOT = os.environ.get("FRUITFLY_WORK", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "work", "python_reference"))
C = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100", magenta="#e87ba4", violet="#6250d6", grey="#8a8985")
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6})


def load(p):
    return [json.loads(l) for f in sorted(glob.glob(f"{ROOT}/results/{p}")) for l in open(f) if l.strip()]


def agg(rows, key, metric="best_val_acc"):
    g = collections.defaultdict(list)
    for r in rows:
        g[key(r)].append(r[metric] * 100)
    return {k: (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0, len(v)) for k, v in g.items()}


# ---------------- Fig 1: symbolic battery, main vs controls (dot plot)
sym = load("sym_main.jsonl") + load("sym_ctrl.jsonl") + load("sym_frozen.jsonl") + load("sym_long.jsonl")
A = agg(sym, lambda r: (r["task"], r["group"]))
Afin = agg(sym, lambda r: (r["task"], r["group"]), "final_val_acc")
tasks = ["copy_b0", "and2", "xor2", "maj5", "eq3", "parity3", "add3x3mod8", "listops1", "rand8", "parity5", "parity8"]
series = [("main", "plastic KC→MBON (real wiring)", C["blue"], "o"), ("long200", "same, 200-epoch schedule", C["violet"], "D"),
          ("local_rule", "local three-factor rule", C["aqua"], "s"), ("linear_kc", "ablation: linear KC (no f–I)", C["orange"], "v"),
          ("holdout25", "held-out 25% of patterns", C["yellow"], "^"), ("shuffle", "shuffled labels (final ep)", C["grey"], "x")]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for j, (g, lab, col, mk) in enumerate(series):
    xs, ys, es = [], [], []
    for i, t in enumerate(tasks):
        src = Afin if g == "shuffle" else A
        if (t, g) in src:
            m, s, n = src[(t, g)]; xs.append(m); ys.append(i + (j - 2.5) * 0.11); es.append(s)
    ax.errorbar(xs, ys, xerr=es, fmt=mk, ms=6, color=col, label=lab, lw=1, capsize=0, mec=SURF, mew=0.8)
ax.set_yticks(range(len(tasks))); ax.set_yticklabels(tasks); ax.invert_yaxis()
ax.set_xlabel("validation accuracy (%)  — mean ± SD over 3 seeds"); ax.set_xlim(0, 101)
ax.set_title("Symbolic glomerular interface: which logical functions the fixed MB circuit can acquire", loc="left", color=INK, fontsize=10)
ax.legend(loc="lower left", fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(f"{ROOT}/figures/fig1_symbolic_battery.png", dpi=160)

# ---------------- Fig 2: learning curves (val acc vs training samples)
fig, ax = plt.subplots(figsize=(8.0, 3.6))
cur = [("and2", C["blue"]), ("xor2", C["aqua"]), ("parity3", C["yellow"]), ("add3x3mod8", C["orange"]), ("listops1", C["violet"]), ("parity8", C["magenta"])]
main = [r for r in sym if r["group"] == "main"]
for t, col in cur:
    for r in [r for r in main if r["task"] == t]:
        xs = [s["samples"] for s in r["step_trace"]] + [(e["ep"] + 1) * r["n_train"] for e in r["trace"]]
        ys = [s["val_acc"] * 100 for s in r["step_trace"]] + [e["val_acc"] * 100 for e in r["trace"]]
        o = np.argsort(xs); ax.plot(np.array(xs)[o], np.array(ys)[o], color=col, lw=1.6, alpha=0.85, label=t if r["seed"] == 0 else None)
ax.set_xscale("log"); ax.set_xlabel("training samples seen (log)"); ax.set_ylabel("validation accuracy (%)")
ax.set_title("Acquisition curves, symbolic interface (3 seeds each; only KC→MBON weights change)", loc="left", fontsize=10, color=INK)
ax.legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.tight_layout(); fig.savefig(f"{ROOT}/figures/fig2_learning_curves.png", dpi=160)

# ---------------- Fig 3: image-pair tasks vs interface ceiling, base vs MBON->KC loop
pairs = load("mnist_pairs.jsonl"); loop = load("loop.jsonl")
P = agg(pairs, lambda r: (r["task"], r["group"])); L = agg(loop, lambda r: (r["task"], r["group"]))
lp = P[("left_parity", "main")][0] / 100; rp = P[("right_parity", "main")][0] / 100
ld = P[("left_digit", "main")][0] / 100; rd = P[("right_digit", "main")][0] / 100
ceil = {"and_odd": lp * rp + 0, "or_odd": lp * rp, "xor_parity": lp * rp + (1 - lp) * (1 - rp), "greater": ld * rd, "same": ld * rd, "sum_mod10": ld * rd}
rows = [("and_odd", "main", None), ("or_odd", "main", None), ("greater", "main", None), ("xor_parity", "main", "mk_plastic"),
        ("same", "main", "mk_plastic_B"), ("sum_mod10", "main", "mk_plastic")]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for i, (t, g, gl) in enumerate(rows):
    m, s, n = P[(t, g)]
    ax.barh(i - 0.18, m, height=0.34, color=C["blue"], label="feed-forward circuit (KC→MBON plastic)" if i == 0 else None)
    if gl and (t, gl) in L:
        ml, sl, nl = L[(t, gl)]
        ax.barh(i + 0.18, ml, height=0.34, color=C["aqua"], label="+ real MBON→KC feedback pass (plastic, sign-fixed)" if t == "xor_parity" else None)
    ax.plot([ceil[t] * 100] * 2, [i - 0.42, i + 0.42], color=INK, lw=1.5, label="interface ceiling (component accuracy)" if i == 0 else None)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlim(0, 100)
ax.set_xlabel("validation accuracy (%), mean of 3 seeds")
ax.set_title("MNIST digit pairs: what the fixed circuit can compose", loc="left", fontsize=10, color=INK)
ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.tight_layout(); fig.savefig(f"{ROOT}/figures/fig3_mnist_pairs_loop.png", dpi=160)
json.dump(dict(ceilings={k: v * 100 for k, v in ceil.items()}, left_parity=lp, right_parity=rp, left_digit=ld, right_digit=rd),
          open(f"{ROOT}/results/pair_ceilings.json", "w"), indent=1)
print("ceilings", {k: round(v * 100, 2) for k, v in ceil.items()})
