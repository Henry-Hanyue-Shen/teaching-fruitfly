"""Calculus-attention sprint core: full FlyWire v783 brain (Phase-2 P1Brain, unchanged topology/signs) driven by
TEMPORAL / GAZE-SEQUENCED input, with optional intrinsic (P2) MBON excitability and a fair fixed decoder.

Structure: identical to phase2 P1Brain (138,639 neurons, 15,091,983 edges; 62,261 plastic KC->MBON magnitudes, all other
edges frozen).  Nothing here adds/removes an edge.  `topology_hash()` hashes (pre, post, sign) of every edge actually used
by the simulator (frozen CSR + plastic block) so runs can verify the connectome before/after training.

New (allowed: inputs / temporal presentation / intrinsic gains / weights):
  run_seq(w, Xseq):  Xseq [G, B, n_in] is a sequence of G "gazes" (fixations); each held S steps (dt=4 ms) on the clamped
                     ALPNs; the brain state carries over between gazes (recurrent working memory, if any).  Returns the
                     per-gaze mean MBON / KC rates over the last R steps of each gaze.
  bias_m [M] (mV):   per-MBON intrinsic excitability offset added to the MBON membrane drive (P2 site; 96 params).
"""
import os, sys, math, time, hashlib
import numpy as np
import torch

P2DIR = "/tmp/hshen14_fruitfly_fullbrain_20261231/phase2_p1_hl/code"
sys.path.insert(0, P2DIR)
from p1core import P1Brain, f_I, U  # noqa: E402  (verified phase-2 engine; forward bit-identical to Shiu at init)
from fb_core import TAU_M  # noqa: E402


class TBrain(P1Brain):
    def topology_hash(self):
        """sha256 over the sorted (post, pre, sign) triples of all edges the simulator uses (frozen CSR + plastic)."""
        W = self.W
        crow, col, val = W.crow_indices().cpu().numpy(), W.col_indices().cpu().numpy(), W.values().cpu().numpy()
        rows = np.repeat(np.arange(self.N), np.diff(crow))
        fr = np.stack([rows, col, np.sign(val).astype(np.int64)], 1)
        kc, mb = self.kc_t.cpu().numpy(), self.mbon_t.cpu().numpy()
        pl = np.stack([mb[self.em.cpu().numpy()], kc[self.ek.cpu().numpy()], np.ones(self.Ep, np.int64)], 1)
        allx = np.concatenate([fr, pl]).astype(np.int64)
        allx = allx[np.lexsort((allx[:, 2], allx[:, 1], allx[:, 0]))]
        return {"n_edges_frozen": int(len(fr)), "n_edges_plastic": int(self.Ep), "n_edges_total": int(len(allx)),
                "sha256": hashlib.sha256(allx.tobytes()).hexdigest()}

    def run_seq(self, w, in_idx, Xseq, S=10, R=5, bias_m=None, gain_m=None, want_kc=True, kc_dtype=torch.half,
                stats=False, pre_steps=0):
        """Xseq: [G, B, n_in] (Hz).  Returns MBON [G,B,M] and KC [G,B,K] per-gaze means over the last R of S steps."""
        dev = self.device; a = 0.004 / TAU_M
        P = self.dense_P(w)
        in_t = torch.as_tensor(np.asarray(in_idx), device=dev)
        Xseq = torch.as_tensor(Xseq, device=dev, dtype=torch.float32)
        G, B = Xseq.shape[0], Xseq.shape[1]
        r = torch.zeros(self.N, B, device=dev)
        mb_out = torch.zeros(G, B, self.M, device=dev)
        kc_out = torch.zeros(G, B, self.K, device=dev, dtype=kc_dtype) if want_kc else None
        nact = torch.zeros(self.N, device=dev); nsteps = 0
        for g in range(G):
            Xg = Xseq[g].T
            r[in_t] = Xg
            accm = torch.zeros(self.M, B, device=dev); acck = torch.zeros(self.K, B, device=dev) if want_kc else None
            for s in range(S + (pre_steps if g == 0 else 0)):
                mu = torch.sparse.mm(self.W, r)
                mm = mu[self.mbon_t] + P @ r[self.kc_t]
                if gain_m is not None:
                    mm = mm * gain_m[:, None]
                if bias_m is not None:
                    mm = mm + bias_m[:, None]
                mu[self.mbon_t] = mm
                r = r + a * (f_I(mu) - r)
                r[in_t] = Xg
                if s >= S + (pre_steps if g == 0 else 0) - R:
                    accm += r[self.mbon_t]
                    if want_kc:
                        acck += r[self.kc_t]
                    if stats:
                        nact += (r > 0.5).float().mean(1); nsteps += 1
            mb_out[g] = (accm / R).T
            if want_kc:
                kc_out[g] = (acck / R).T.to(kc_dtype)
        out = {"MBON": mb_out, "KC": kc_out}
        if stats:
            fa = nact / max(nsteps, 1)
            out["stats"] = {"frac_active": float(fa.mean()), "active_KC": float(fa[self.kc_t].mean()),
                            "active_MBON_t": float(fa[self.mbon_t].mean()),
                            "frac_active_MBON_any": float((mb_out.amax((0, 1)) > 0.5).float().mean()),
                            "nan": bool(torch.isnan(mb_out).any()), "max_rate": float(r.max())}
        return out


class FairDecoder:
    """FIXED (never trained) decoder on a readout feature F [B, M] (MBON rates, possibly time-pooled).
    norm='global': z = (F - mu_m) / sd_global, sd_global = RMS of per-MBON sd on calibration data (one scalar), so a
                   silent MBON has no leverage (fixes phase-2 A3-C1).  norm='per_mbon': the phase-2 decoder (sd floored at 1 Hz).
    D_h: fixed Gaussian C_h x M per head (x3/sqrt(M)), seeded.  Calibrated once on the arm's INITIAL brain."""
    def __init__(self, Fcal, n_classes, seed=0, norm="global", heads=None, all_classes=None):
        """heads/all_classes (A1-C2 fix): D matrices are generated for ALL heads in head order from one seeded generator and the
        group's heads are selected, so head h has the same fixed D_h in every program/arm and trial groups never share a D."""
        self.mu = Fcal.mean(0, keepdim=True)
        sdm = Fcal.std(0, keepdim=True)
        if norm == "global":
            self.sd = torch.full_like(sdm, float(sdm.pow(2).mean().sqrt().clamp_min(1e-3)))
        else:
            self.sd = sdm.clamp_min(1.0)
        g = torch.Generator(device="cpu").manual_seed(4242 + seed)
        M = Fcal.shape[1]
        allD = [(torch.randn(C, M, generator=g) / math.sqrt(M)).to(Fcal.device) * 3.0 for C in (all_classes or n_classes)]
        self.D = [allD[h] for h in heads] if heads is not None else allD
        self.n_classes = n_classes; self.norm = norm

    def state(self):
        return {"mu": self.mu.cpu().numpy(), "sd": self.sd.cpu().numpy(), **{f"D{h}": d.cpu().numpy() for h, d in enumerate(self.D)}}

    def logits_h(self, F, h):
        return ((F - self.mu) / self.sd) @ self.D[h].T

    def acc_h(self, F, y, h):
        m = y >= 0
        return float((self.logits_h(F[m], h).argmax(1) == y[m]).float().mean()) if m.any() else float("nan")

    def loss_h(self, F, y, h):
        m = y >= 0
        if not m.any():
            return 0.0
        return float(torch.nn.functional.cross_entropy(self.logits_h(F[m], h), y[m]))

    def dan_h(self, F, y, h):
        """error-coded DAN per MBON compartment for head h: (onehot - p) @ D_h / sd ; zero for unlabeled samples.
        (= -dL/dF_m: weight transport of the fixed decoder, as in phase 2; see report.)"""
        m = (y >= 0).float()[:, None]
        z = self.logits_h(F, h); p = torch.softmax(z, 1)
        oh = torch.nn.functional.one_hot(y.clamp(min=0), z.shape[1]).float()
        return m * ((oh - p) @ self.D[h]) / self.sd, m
