"""H4 mechanistic probe: does the FIXED connectome hold stimulus information after the stimulus is removed (working memory)?
Protocol (selection data only: train for probe fitting, val for scoring; no sealed split touched):
  dcode stimulus clamped on ALPNs for 4 x 100 ms, then ALPNs clamped to 0 for 4 x 100 ms (S=25 steps x 4 ms per bin).
  Per 100-ms bin: mean KC / MBON rates; TRAINED linear probes (fb_core.train_readout, 100 ep) from that bin's MBON (96) and KC
  (5177) rates to the 4 Calc-I labels, fitted on train, scored on val.  Also mean activity per bin (decay curve).
Weights: w0 (connectome counts) or a trained checkpoint (--ckpt).
usage: python3 code/memprobe.py --variant full|mb_only [--ckpt path] --name X
"""
import sys, os, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/tmp/hshen14_fruitfly_fullbrain_20261231/phase2_p1_hl/code")
import enc, tcore2
from fb_core import train_readout

ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="full"); ap.add_argument("--ckpt", default="")
ap.add_argument("--name", required=True); ap.add_argument("--nb", type=int, default=4); a = ap.parse_args()
WS = "/tmp/hshen14_fly_calculus_10h_20270101"
b = tcore2.XBrain(a.variant) if a.variant != "nobrain" else tcore2.NoBrain()
w = b.w0.clone()
if a.ckpt:
    z = np.load(a.ckpt); assert np.array_equal(z["ek"], b.ek.cpu().numpy()); w = torch.tensor(z["w"], device="cuda")
D = enc.load(); pr = enc.Program("dcode")
def feats(sl, bs=256):
    idx = np.arange(sl.start, sl.stop); M, K = [], []
    for i in range(0, len(idx), bs):
        X = pr.encode(D["curves"][idx[i:i + bs]])[0]
        Xs = torch.cat([X[None].expand(a.nb, -1, -1), torch.zeros_like(X)[None].expand(a.nb, -1, -1)])
        o = b.run_seq(w, b.sets["ALPN"], Xs, S=25, R=25, want_kc=True)
        M.append(o["MBON"].cpu()); K.append(o["KC"].cpu())
    return torch.cat(M, 1), torch.cat(K, 1)   # [G, n, .]
tr, va = D["split"]["train"], D["split"]["val"]
Mt, Kt = feats(tr); Mv, Kv = feats(va)
Yt = torch.tensor(D["Y"][tr]); Yv = torch.tensor(D["Y"][va]); keep = (Yt >= 0).all(1)
res = {"name": a.name, "variant": a.variant, "ckpt": a.ckpt, "bins_ms": [100 * (g + 1) for g in range(2 * a.nb)],
       "stim_off_after_bin": a.nb - 1, "bins": []}
for g in range(2 * a.nb):
    row = {"bin": g, "stim": g < a.nb, "mbon_mean_hz": float(Mv[g].mean()), "kc_mean_hz": float(Kv[g].float().mean()),
           "kc_frac_active": float((Kv[g].float() > 0.5).float().mean()), "mbon_frac_active": float((Mv[g] > 0.5).float().mean())}
    for key, Ft, Fv in [("MBON", Mt[g], Mv[g]), ("KC", Kt[g], Kv[g])]:
        if float(Ft.float().std()) < 1e-6:
            row[f"probe_{key}"] = None; continue
        r = train_readout(Ft[keep].float().cuda(), Yt[keep].cuda(), Fv.float().cuda(), Yv.cuda(), D["n_classes"], epochs=100)
        row[f"probe_{key}"] = [round(100 * x, 1) for x in r["final_val"]]
    print(json.dumps(row), flush=True); res["bins"].append(row)
json.dump(res, open(f"{WS}/out/mem_{a.name}.json", "w"), indent=1)
