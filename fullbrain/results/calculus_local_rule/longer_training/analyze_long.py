"""H8: 32-epoch against the published 8-epoch curriculum runs (rules in PREREG_LONG.md).

  python3 analyze_long.py --runs8 ../../runs --runs32 ../runs [--json RESULTS.json]
CPU only; reads the per-run JSON files. Welch tests, seeds as units, two-sided, unadjusted.
"""
import argparse, json, os
import numpy as np
from scipy import stats

OOD = ("family", "parameter", "composition")
ARMS = {"A_full_dlo": 3, "A_nobrain_dlo": 5, "B_full_dlo": 4, "B_nobrain_dlo": 5, "B_nblin_dlo": (3, 5)}


def load(d, arm, n, tag=""):
    runs = []
    for s in range(n):
        r = json.load(open(os.path.join(d, f"{arm}{tag}_s{s}.json")))
        assert r["args"]["final"] and r["args"]["seed"] == s and r["args"]["epochs"] == (32 if tag else 8) and r["args"]["diet"] == "dlo"
        assert r["topology_before"] == r["topology_after"] and ("full" not in arm or r["topology_before"]["sha256"].startswith("1e7dbe02"))
        e = r["final_eval"]
        row = {"ood": np.mean([e[k]["mean"] for k in OOD]), "conc": np.mean([e[k]["acc"][3] for k in OOD])}
        row |= {k: e[k]["mean"] for k in ("val", "valood", *OOD)}
        runs.append({k: 100 * v for k, v in row.items()})
    return runs


def welch(a, b):
    a, b = np.asarray(a), np.asarray(b); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    d, se = a.mean() - b.mean(), (va + vb) ** .5; df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = stats.t.ppf(.975, df) * se
    return {"diff": d, "ci": [d - h, d + h], "df": df, "p": 2 * stats.t.sf(abs(d / se), df)}


def did(a1, a0, b1, b0):
    """(a1 - a0) - (b1 - b0) with Welch-Satterthwaite degrees of freedom over the four groups."""
    g = [np.asarray(x) for x in (a1, a0, b1, b0)]; v = [x.var(ddof=1) / len(x) for x in g]
    d = g[0].mean() - g[1].mean() - g[2].mean() + g[3].mean(); se = sum(v) ** .5
    df = sum(v) ** 2 / sum(x ** 2 / (len(y) - 1) for x, y in zip(v, g)); h = stats.t.ppf(.975, df) * se
    return {"diff": d, "ci": [d - h, d + h], "df": df, "p": 2 * stats.t.sf(abs(d / se), df)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs8", required=True); ap.add_argument("--runs32", required=True); ap.add_argument("--json")
    a = ap.parse_args(); R = {}
    for arm, n in ARMS.items():
        n8, n32 = n if isinstance(n, tuple) else (n, n)
        R[arm] = {8: load(a.runs8, arm, n8), 32: load(a.runs32, arm, n32, "_e32")}
    col = lambda arm, e, k: [r[k] for r in R[arm][e]]
    ms = lambda x: f"{np.mean(x):.1f} ± {np.std(x, ddof=1):.1f}"
    print("| arm | epochs | n | valood | family | parameter | composition | OOD | concavity OOD |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        for e in (8, 32): print(f"| {arm} | {e} | {len(R[arm][e])} | " + " | ".join(ms(col(arm, e, k)) for k in ("valood", *OOD, "ood", "conc")) + " |")
    out = {"runs": R, "tests": {}, "verdict": {}}
    def test(name, t): out["tests"][name] = t; print(f"| {name} | {t['diff']:+.1f} | [{t['ci'][0]:+.1f}, {t['ci'][1]:+.1f}] | {t['p']:.2g} |"); return t
    print("\n| comparison | difference (pp) | 95% CI | p |\n|---|---:|---:|---:|")
    for enc, full, nb in (("dcode", "A_full_dlo", "A_nobrain_dlo"), ("d1code", "B_full_dlo", "B_nobrain_dlo")):
        g8 = test(f"{enc}: brain - NoBrain, OOD, 8 epochs", welch(col(full, 8, "ood"), col(nb, 8, "ood")))
        g32 = test(f"{enc}: brain - NoBrain, OOD, 32 epochs", welch(col(full, 32, "ood"), col(nb, 32, "ood")))
        test(f"{enc}: brain, 32 - 8 epochs, OOD", welch(col(full, 32, "ood"), col(full, 8, "ood")))
        test(f"{enc}: NoBrain, 32 - 8 epochs, OOD", welch(col(nb, 32, "ood"), col(nb, 8, "ood")))
        dd = test(f"{enc}: change in the gap (difference in differences), OOD", did(col(full, 32, "ood"), col(full, 8, "ood"), col(nb, 32, "ood"), col(nb, 8, "ood")))
        test(f"{enc}: brain - NoBrain, concavity OOD, 32 epochs", welch(col(full, 32, "conc"), col(nb, 32, "conc")))
        out["verdict"][enc] = ("brain ahead at 32 epochs" if g32["diff"] > 0 and g32["p"] < .05 else
                               "gap narrowed" if abs(g32["diff"]) < abs(g8["diff"]) and dd["diff"] > 0 and dd["p"] < .05 else "gap not shown to narrow")
    c = test("d1code: brain - linear NoBrain, concavity OOD, 32 epochs", welch(col("B_full_dlo", 32, "conc"), col("B_nblin_dlo", 32, "conc")))
    out["verdict"]["second_order"] = "brain above the linear control (this is not an advantage of the wiring)" if c["diff"] > 0 and c["p"] < .05 else "not supported"
    print("\nVerdicts:", json.dumps(out["verdict"], indent=1))
    if a.json: json.dump(out, open(a.json, "w"), indent=1)
