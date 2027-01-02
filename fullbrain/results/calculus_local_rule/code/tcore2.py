"""10h sprint core extensions (new file; tcore.py is an unmodified copy of the extra sprint's).

XBrain(variant) : P1Brain engine with extra CONTROL wirings (all keep the SAME 62,261 plastic KC->MBON (ek, em, counts) block):
  full        : FlyWire v783, unchanged (identical to TBrain('full')).
  mb_only     : ALPN/KC/MBON blocks only (identical to TBrain('mb_only')).
  shuffle_deg : CONTROL.  Every frozen (non-plastic) edge keeps its pre neuron, count and sign, but its post target is permuted
                across all frozen edges -> each neuron keeps its out-degree/in-degree, counts, transmitter sign; wiring random.
                (ALPN->KC edges are shuffled too, so KCs receive random partners.)
  pnkc_shuf   : CONTROL.  Only the ALPN->KC edges are rewired: the ALPN presynaptic partner of each ALPN->KC edge is permuted
                among ALPN->KC edges (each KC keeps its claw count/counts; each ALPN keeps its out-degree).  Rest = FlyWire.
NoBrain : wiring-free P1 analog (CONTROL, not the fly).  Per Codex audit H2/M1: this is an ENGINEERED rank-sparse feed-forward
  control, not an activity-matched analog: KC activity is fixed by a per-stimulus quantile (default 14% = trained full-brain level;
  full brain at init = 4.3%, see --kc_active), gk = 1 (not calibrated), only gm is calibrated (MBON ~72% active at init, the
  1.05 factor overshoots the 0.62 target), claws are exactly 7 excitatory (real mean 5.4, mixed sign).  Original description:  ALPN(685) -> KC(5177) random feed-forward (7 ALPN claws per KC, claw
  counts resampled from the real ALPN->KC count distribution), APL-like global inhibition (per-stimulus offset so that the
  same fraction of KCs is active as in the TRAINED full brain, 14% (init 4.3%: see --kc_active)), KC -> MBON(96) through the SAME number (62,261) of plastic
  synapses at random (KC, MBON) positions with counts resampled from the real KC->MBON counts; the same f-I function, the same
  U scaling; feed-forward so the clamped steady state is computed exactly (no recurrence, no rest of brain).  Two scalar gains
  (KC drive, MBON drive) are calibrated ONCE on 512 train curves at init so that the mean rate of active KCs and the fraction
  of active MBONs match the full brain at init under the same program (reported in `calib`).
"""
import math, time, hashlib
import numpy as np
import torch
from tcore import TBrain, FairDecoder, P1Brain, f_I, U  # noqa
from fb_core import load_meta, old_mb_sets, DER, THETA  # noqa


class XBrain(TBrain):
    def __init__(self, variant="full", init="counts", seed=0, device="cuda"):
        if variant in ("full", "mb_only"):
            return P1Brain.__init__(self, variant, init, seed=seed, device=device)
        t0 = time.time()
        self.meta = meta = load_meta(); self.N = N = len(meta["root_id"])
        e = np.load(f"{DER}/edges.npz")
        pre, post = e["pre"].astype(np.int64), e["post"].astype(np.int64)
        cnt, sgn = e["cnt"].astype(np.float32), e["sgn"].astype(np.float32)
        self.mb, self.alpn_type, self.alpn_order = old_mb_sets(meta)
        kc, mbon = self.mb["kc"], self.mb["mbon"]
        cls = np.zeros(N, np.int8); cls[self.mb["alpn"]] = 1; cls[kc] = 2; cls[mbon] = 3
        isP = (cls[pre] == 2) & (cls[post] == 3)
        rng = np.random.default_rng(5000 + seed)
        if variant == "shuffle_deg":
            fr = np.nonzero(~isP)[0]
            post = post.copy(); post[fr] = post[fr][rng.permutation(len(fr))]
            # a shuffled frozen edge may land on a KC->MBON pair: keep it frozen (it is not part of the plastic block)
            isP2 = np.zeros_like(isP); isP2[np.nonzero(isP)[0]] = True; isP = isP2
        elif variant == "pnkc_shuf":   # NOTE (Codex H1): sign-INCONSISTENT (538 edges get a sign != new pre's sign). Kept as run.
            pk = np.nonzero((cls[pre] == 1) & (cls[post] == 2))[0]
            pre = pre.copy(); pre[pk] = pre[pk][rng.permutation(len(pk))]
        elif variant == "pnkc_shuf2":  # sign-stratified: permute ALPN partners only among ALPN->KC edges of the same sign
            pre = pre.copy()
            for sg in (-1.0, 1.0):
                pk = np.nonzero((cls[pre] == 1) & (cls[post] == 2) & (sgn == sg))[0]
                pre[pk] = pre[pk][rng.permutation(len(pk))]
        else:
            raise ValueError(variant)
        kpos = -np.ones(N, np.int64); kpos[kc] = np.arange(len(kc))
        mpos = -np.ones(N, np.int64); mpos[mbon] = np.arange(len(mbon))
        ek, em, c0 = kpos[pre[isP]], mpos[post[isP]], cnt[isP].copy()
        assert (sgn[isP] > 0).all() and len(ek) == 62261
        self.counts_orig = c0.copy()
        self.variant, self.init, self.gain = variant, init, 1.0
        self.ek = torch.tensor(ek, device=device); self.em = torch.tensor(em, device=device)
        self.Ep = len(ek); self.K = len(kc); self.M = len(mbon)
        self.w0 = torch.tensor(c0, device=device)
        self.kc_t = torch.tensor(kc, device=device); self.mbon_t = torch.tensor(mbon, device=device)
        fp, fq, fw = pre[~isP], post[~isP], (sgn * cnt)[~isP] * U
        self.E_frozen = int((~isP).sum())
        W = torch.sparse_coo_tensor(torch.tensor(np.stack([fq, fp])), torch.tensor(fw), (N, N)).coalesce()
        self.W = W.to_sparse_csr().to(device)
        self.device = device
        sc = meta["super_class"]
        self.sets = {"ALPN": self.mb["alpn"], "KC": kc, "MBON": mbon}
        self.load_s = round(time.time() - t0, 1)


class NoBrain:
    """Wiring-free P1 analog with the TBrain interface used by run_t.Exp (run_seq / w0 / ek / em / sets / topology_hash)."""
    KC_ACTIVE = 0.14          # full brain AFTER training, dcode (extra-sprint final health active_KC 0.140; init is 0.043)

    def __init__(self, seed=0, device="cuda", kc_active=None, mbon_active=0.62, linear=False):
        """linear=True: CONTROL without the KC nonlinearity: 'KC' layer = the 685 input channels themselves (rate/2, linear),
        KC->MBON dense 685x96 = 65,760 plastic synapses (vs 62,261), same rule/decoder/MBON f-I."""
        self.device = device; self.variant = "nobrain_linear" if linear else "nobrain"; self.linear = linear
        rng = np.random.default_rng(9000 + seed)
        meta = load_meta(); mb, _, _ = old_mb_sets(meta)
        e = np.load(f"{DER}/edges.npz")
        pre, post, cnt = e["pre"].astype(np.int64), e["post"].astype(np.int64), e["cnt"].astype(np.float32)
        N = len(meta["root_id"]); cls = np.zeros(N, np.int8)
        cls[mb["alpn"]] = 1; cls[mb["kc"]] = 2; cls[mb["mbon"]] = 3
        pk_cnt = cnt[(cls[pre] == 1) & (cls[post] == 2)]; km_cnt = cnt[(cls[pre] == 2) & (cls[post] == 3)]
        self.A, self.K, self.M = 685, len(mb["kc"]), len(mb["mbon"])
        claws = 7
        ix = np.stack([rng.choice(self.A, claws, replace=False) for _ in range(self.K)])
        ww = rng.choice(pk_cnt, (self.K, claws)).astype(np.float32)
        Wpk = np.zeros((self.K, self.A), np.float32); np.add.at(Wpk, (np.repeat(np.arange(self.K), claws), ix.ravel()), ww.ravel())
        self.Wpk = torch.tensor(Wpk, device=device)
        if linear:
            self.K = self.A; ix = np.arange(1); ww = np.zeros(1, np.float32)
        pos = rng.choice(self.M * self.K, len(km_cnt), replace=False) if not linear else np.arange(self.M * self.K)
        self.em = torch.tensor(pos // self.K, device=device); self.ek = torch.tensor(pos % self.K, device=device)
        self.w0 = torch.tensor(rng.choice(km_cnt, len(pos)).astype(np.float32), device=device)
        self.Ep = len(pos); self.N = self.A + self.K + self.M
        self.sets = {"ALPN": np.arange(self.A)}
        self.kc_active = kc_active or self.KC_ACTIVE; self.mbon_active = mbon_active
        self.gk, self.gm, self.calib = 1.0, 1.0, None
        self.topo = hashlib.sha256(np.concatenate([ix.ravel(), ww.ravel().view(np.int32), pos]).tobytes()).hexdigest()

    def topology_hash(self):   # Codex M4: hash the CURRENT structural arrays
        h = hashlib.sha256(self.Wpk.cpu().numpy().tobytes() + self.ek.cpu().numpy().tobytes() + self.em.cpu().numpy().tobytes())
        return {"nobrain_sha256": self.topo, "nobrain_struct_sha256": h.hexdigest(), "n_edges_plastic": int(self.Ep)}

    def dense_P(self, w):
        P = torch.zeros(self.M, self.K, device=self.device)
        P.index_put_((self.em, self.ek), w * U, accumulate=True)
        return P

    def kc_rates(self, X):            # X [B, 685] Hz -> KC [B, K] Hz
        if self.linear:
            return X / 2.0
        mu = self.gk * U * (X @ self.Wpk.T)                      # mV
        q = torch.quantile(mu, 1 - self.kc_active, dim=1, keepdim=True)
        return f_I(mu - q + THETA)                                # APL-like: top kc_active fraction above threshold

    def calibrate(self, Xcal, w):
        """Xcal [B,685]: pick gk so mean active-KC rate ~ 60 Hz-equivalent of f_I(theta+2mV); pick gm so mbon_active of MBONs fire."""
        kc = self.kc_rates(Xcal)
        drive = U * (kc @ self.dense_P(w).T / U)                  # [B,M] mV per unit gm
        # choose gm s.t. fraction (B x M) of drive*gm > THETA equals mbon_active
        thr = torch.quantile(drive.flatten(), 1 - self.mbon_active)
        self.gm = float(THETA * 1.05 / thr.clamp_min(1e-6))
        self.calib = {"gm": self.gm, "kc_mean_active_rate": float(kc[kc > 0.5].mean()),
                      "kc_frac_active": float((kc > 0.5).float().mean())}
        mb = f_I(self.gm * drive)
        self.calib["mbon_frac_active"] = float((mb > 0.5).float().mean()); self.calib["mbon_mean"] = float(mb.mean())
        return self.calib

    def run_seq(self, w, in_idx, Xseq, S=None, R=None, bias_m=None, want_kc=True, stats=False, **kw):
        Xseq = torch.as_tensor(Xseq, device=self.device, dtype=torch.float32)
        G, B = Xseq.shape[:2]
        if self.calib is None:
            self.calibrate(Xseq[0], self.w0)
        P = self.dense_P(w)
        mbs, kcs = [], []
        for g in range(G):
            kc = self.kc_rates(Xseq[g])
            mu = self.gm * (kc @ P.T)
            if bias_m is not None:
                mu = mu + bias_m[None]
            mbs.append(f_I(mu)); kcs.append(kc.half())
        out = {"MBON": torch.stack(mbs), "KC": torch.stack(kcs) if want_kc else None}
        if stats:
            kcm = torch.stack(kcs).float()
            out["stats"] = {"frac_active": float("nan"), "active_KC": float((kcm > 0.5).float().mean()),
                            "active_MBON_t": float((out["MBON"] > 0.5).float().mean()),
                            "frac_active_MBON_any": float((out["MBON"].amax((0, 1)) > 0.5).float().mean()),
                            "nan": bool(torch.isnan(out["MBON"]).any()), "max_rate": float(out["MBON"].max())}
        return out
