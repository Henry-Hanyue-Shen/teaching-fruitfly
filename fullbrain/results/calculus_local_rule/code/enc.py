import os
"""Calculus-I data + sensory presentation programs (encoders) for the full-brain sprint.

Dataset: the phase-2 / C5 calculus graph dataset, reused read-only (phase2_p1_hl/out/calc_dataset): curves sampled at 33 x
in [-1,1]; splits train 3072 / val 768 / iid, family (held-out exp/logistic/softplus/abs), parameter (held-out amplitude,
shift, frequency ranges), composition (held-out compositions) 768 each.  Half of the samples carry a jump intervention:
the 4 smooth heads are unlabeled (-1) there (exactly as phase 2).

Presentation programs ("gaze programs"; NOTE (Codex M3): dcode/d1code/dcodeP/dcodeB/d1codeB/dcodeN compute spatial differences
in the encoder (labelled); the gaze programs below are values-only unless the name says 'onoff'):
  static          : phase-2 population code, one 400 ms clamp (G=1).            [baseline, identical to phase 2]
  scan_w{w}_s{st} : G gazes; gaze g fixates sample c_g and presents the w samples c_g-(w-1)/2 .. c_g+(w-1)/2 through the SAME
                    ALPN channels at every gaze (slot-major 18-bin Gaussian value code + 2 signed rails per slot), each channel
                    replicated over a fixed random set of ALPNs.  Sweep left->right with stride st.
  fix_w{w}        : fixation program: every gaze at the centre sample (x=0) -- what an attention policy "look at x=0" does.
  onoff_*         : as scan, but each slot ALSO has ON/OFF transient channels = relu(+-(y_t - y_{t-1})) between successive
                    gazes (sensory adaptation).  LABELLED: the encoder then supplies a temporal difference.
An optional question cue (6 ALPNs per head) can be added for task-conditioned trials.
"""
import json, numpy as np, torch

CALC = "/tmp/hshen14_fruitfly_fullbrain_20261231/phase2_p1_hl/out/calc_dataset"
TASKS7 = ['derivative_sign', 'monotonicity', 'extrema_0_1_2plus', 'concavity_sign', 'jump_detection', 'integral_bins',
          'secant_slope_sign']
MAIN4 = ['derivative_sign', 'monotonicity', 'extrema_0_1_2plus', 'concavity_sign']
SPLITS = ['train', 'val', 'iid', 'family', 'parameter', 'composition']
EVAL = ['val', 'valood', 'iid', 'family', 'parameter', 'composition']
SELECT = ['val', 'valood']   # selection splits (never the sealed tests)
BINS = np.linspace(-1, 1, 18, dtype=np.float32)


def load(tasks=MAIN4):
    arr = dict(np.load(f"{CALC}/dataset.npz")); info = json.load(open(f"{CALC}/dataset.json"))
    idx = [TASKS7.index(t) for t in tasks]
    curves, Y = arr["curves"].astype(np.float32), arr["targets"][:, idx].astype(np.int64)
    split = {k: slice(*v) for k, v in info["ranges"].items()}
    if tasks == MAIN4:   # append the OOD-VALIDATION split (code/valood.py; selection only, disjoint families)
        import valood
        Cv, Yv = valood.make(); n0 = len(curves)
        curves = np.concatenate([curves, Cv]); Y = np.concatenate([Y, Yv]); split["valood"] = slice(n0, n0 + len(Cv))
    return {"curves": curves, "Y": Y, "n_classes": [info["n_classes"][i] for i in idx], "tasks": tasks,
            "split": split, "meta": info["metadata"]}


def diff_code(curves, floor=8.0, span=7.0, rep=5):
    """EXTRA-SPRINT ENCODER (LABELLED: the sensory front-end supplies local spatial differences).
    Retina/lamina-like front end: lateral inhibition gives first (edge) and second (centre-surround) spatial differences of
    the sampled curve; each is split into ON/OFF half-wave channels with logarithmic (Weber-like) contrast compression
    r = clip((log10|d| + floor)/span, 0, 1).  No value code.  32 d1 ON/OFF + 31 d2 ON/OFF = 126 channels, each replicated
    on `rep` contiguous ALPNs (630 of 685), 200 Hz max."""
    d1 = np.diff(curves, axis=1); d2 = curves[:, :-2] - 2 * curves[:, 1:-1] + curves[:, 2:]
    def lc(v):
        return np.clip((np.log10(np.maximum(v, 1e-30)) + floor) / span, 0, 1)
    ch = np.concatenate([lc(d1), lc(-d1), lc(d2), lc(-d2)], 1).astype(np.float32)   # [n,126]
    rates = np.zeros((len(curves), 685), np.float32)
    rates[:, :126 * rep] = 200 * np.repeat(ch, rep, axis=1)
    return rates


def d1_code(curves, floor=8.0, span=7.0, rep=10, linear=None):
    """10h-sprint ablation (LABELLED: front end supplies ONLY the first spatial difference; no d2, no value code).
    32 d1 ON/OFF = 64 channels x `rep` contiguous ALPNs (640 of 685).  linear=s -> linear contrast clip(|d1|/s,0,1) instead of log."""
    d1 = np.diff(curves, axis=1)
    if linear:
        lc = lambda v: np.clip(v / linear, 0, 1)
    else:
        lc = lambda v: np.clip((np.log10(np.maximum(v, 1e-30)) + floor) / span, 0, 1)
    ch = np.concatenate([lc(d1), lc(-d1)], 1).astype(np.float32)
    rates = np.zeros((len(curves), 685), np.float32)
    rates[:, :64 * rep] = 200 * np.repeat(ch, rep, axis=1)
    return rates


def permute_alpn(rates, seed):
    """CONTROL: fixed random permutation of which ALPN carries which channel replica (same rates, different glomeruli)."""
    p = np.random.default_rng(31337 + seed).permutation(685)
    return rates[:, p]


_BAL = {}


def balanced_map(nch):
    """Connectome-aware sensory PORT assignment (idea: Antigravity worker G1; implementation: lead).  Uses ONLY the connectome
    (no data): ALPNs with >0 excitatory synapses onto KCs are split by hemisphere, sorted by excitatory ALPN->KC synapse count,
    and greedily (LPT) assigned to the channel with the smallest load within each hemisphere -> every channel gets >=1 left and
    >=1 right KC-connected excitatory ALPN, with balanced synapse totals.  Topology unchanged: only WHICH ALPNs carry WHICH channel."""
    if nch in _BAL:
        return _BAL[nch]
    _bal_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bal126.json")
    use_json = nch == 126   # 10:15 resume: G1's better-balanced 126-ch map (Gini .18 vs .45 for this LPT); chosen before any run
    import sys as _s; _s.path.insert(0, "/tmp/hshen14_fruitfly_fullbrain_20261231/pyexp")
    from fb_core import load_meta, old_mb_sets, DER
    meta = load_meta(); mb, _, _ = old_mb_sets(meta); e = np.load(f"{DER}/edges.npz")
    N = len(meta["root_id"]); isk = np.zeros(N, bool); isk[mb["kc"]] = True
    apos = -np.ones(N, np.int64); apos[mb["alpn"]] = np.arange(len(mb["alpn"]))
    m = (apos[e["pre"]] >= 0) & isk[e["post"]] & (e["sgn"] > 0)
    syn = np.bincount(apos[e["pre"][m]], weights=e["cnt"][m], minlength=685)
    side = np.array([meta["side"][i] for i in mb["alpn"]])
    chans = [[] for _ in range(nch)]
    for sd in ("left", "right"):
        idx = [i for i in np.argsort(-syn) if syn[i] > 0 and side[i] == sd]
        load = np.zeros(nch)
        assert len(idx) >= nch, (sd, len(idx))
        for j, i in enumerate(idx):
            c = j if j < nch else int(np.argmin(load))   # first pass: one ALPN per channel; then LPT
            chans[c].append(int(i)); load[c] += syn[i]
    if use_json:
        import json as _j
        cm = _j.load(open(_bal_json))["chan_to_alpn_pos"]
        chans = [list(map(int, cm[str(c)] if isinstance(cm, dict) else cm[c])) for c in range(nch)]
    tot = np.array([syn[c].sum() for c in chans])
    _BAL[nch] = (chans, {"syn_min": float(tot.min()), "syn_max": float(tot.max()), "n_alpn": int(sum(map(len, chans))),
                         "gini": float(np.abs(tot[:, None] - tot[None]).mean() / (2 * tot.mean()))})
    return _BAL[nch]


def to_ports(ch, nch):
    chans, _ = balanced_map(nch)
    rates = np.zeros((len(ch), 685), np.float32)
    for c, al in enumerate(chans):
        rates[:, al] = 200 * ch[:, c:c + 1]
    return rates


def diff_channels(curves, floor=8.0, span=7.0, d2=True):
    d1 = np.diff(curves, axis=1); lc = lambda v: np.clip((np.log10(np.maximum(v, 1e-30)) + floor) / span, 0, 1)
    parts = [lc(d1), lc(-d1)]
    if d2:
        dd = curves[:, :-2] - 2 * curves[:, 1:-1] + curves[:, 2:]; parts += [lc(dd), lc(-dd)]
    return np.concatenate(parts, 1).astype(np.float32)


def dcode_nod2(curves):
    """Codex M3: layout-preserving d1-only ablation = dcode with the d2 ALPN slots (320:630) silent."""
    r = diff_code(curves); r[:, 320:630] = 0; return r


D1LIN_SCALE = 0.25   # ~|d1| 99.9th pct on train (logs/enc_stats.txt)


def static_code(curves):  # identical to pyexp/calculus/data_encoders.population_code
    n, v = curves.shape
    bumps = np.exp(-.5 * ((curves[:, :, None] - BINS) / .105) ** 2).reshape(n, -1)
    rates = np.zeros((n, 685), np.float32)
    rates[:, :594] = 200 * bumps; rates[:, 594:627] = 200 * np.maximum(curves, 0); rates[:, 627:660] = 200 * np.maximum(-curves, 0)
    return rates


class Program:
    def __init__(self, name, n_alpn=685, seed=0, cue_heads=0):
        self.name = name; self.cue_heads = cue_heads
        p = name.split("_"); self.kind = p[0]
        self.seed = seed
        if self.kind in ("static", "dcode", "d1code", "dcodeP", "d1codeP", "d1lin", "dcodeB", "d1codeB", "dcodeN"):
            self.G = 1; return
        kv = {q[0]: int(q[1:]) for q in p[1:] if q[0] in "wsgcd"}
        self.w = kv.get("w", 3); st = kv.get("s", 2); self.d = d = kv.get("d", 1)   # d = dilation ("zoom" of the gaze window)
        half = (self.w - 1) // 2 * d
        self.pos = self.kind.endswith("p")            # 'scanp'/'onoffp': + gaze-position efference copy (9-bin place code)
        if self.pos:
            self.kind = self.kind[:-1]
        if self.kind == "onoffc":      # active sensing: short micro-sweep THROUGH x=0 (g gazes, stride st) with ON/OFF transients
            g = kv.get("g", 5); self.kind = "onoff"
            self.centres = [16 + (i - g // 2) * st for i in range(g)]
        elif self.kind in ("scan", "onoff"):
            self.centres = list(range(half, 33 - half, st))
        elif self.kind == "fix":
            self.centres = [16] * kv.get("g", 8)
        elif self.kind == "cout":      # centre-out: 16, then alternating outward
            c = [16]
            for dd in range(st, 17, st):
                c += [16 - dd, 16 + dd]
            self.centres = [max(half, min(32 - half, x)) for x in c]
        else:
            raise ValueError(name)
        assert all(half <= x <= 32 - half for x in self.centres)
        self.G = len(self.centres)
        per_slot = 20 + (2 if self.kind == "onoff" else 0)
        self.C = per_slot * self.w + (9 if self.pos else 0); self.per_slot = per_slot
        n_cue = 6 * cue_heads
        rep = (n_alpn - n_cue) // self.C
        rng = np.random.default_rng(1000 + seed)
        perm = rng.permutation(n_alpn)
        self.cue_of = -np.ones(n_alpn, np.int64)
        if n_cue:   # A1-C3 fix: cue ALPNs are a GLOBAL fixed set (independent of the program), excluded from value channels
            cue_set = np.random.default_rng(999).permutation(n_alpn)[:n_cue]
            self.cue_of[cue_set] = np.repeat(np.arange(cue_heads), 6)
            perm = np.array([p for p in perm if p not in set(cue_set.tolist())])
        self.chan_of = -np.ones(n_alpn, np.int64)          # ALPN position -> channel id (-1 silent)
        self.chan_of[perm[:self.C * rep]] = np.repeat(np.arange(self.C), rep)
        self.rep = rep

    def encode(self, curves, cue=None, device="cuda"):
        """curves [B,33] numpy -> Xseq [G,B,685] torch (Hz)."""
        if self.kind == "dcode":
            return torch.tensor(diff_code(curves), device=device)[None]
        if self.kind == "dcodeP":
            return torch.tensor(permute_alpn(diff_code(curves), self.seed), device=device)[None]
        if self.kind == "d1code":
            return torch.tensor(d1_code(curves), device=device)[None]
        if self.kind == "d1codeP":
            return torch.tensor(permute_alpn(d1_code(curves), self.seed), device=device)[None]
        if self.kind == "dcodeB":
            return torch.tensor(to_ports(diff_channels(curves), 126), device=device)[None]
        if self.kind == "d1codeB":
            return torch.tensor(to_ports(diff_channels(curves, d2=False), 64), device=device)[None]
        if self.kind == "dcodeN":
            return torch.tensor(dcode_nod2(curves), device=device)[None]
        if self.kind == "d1lin":
            return torch.tensor(d1_code(curves, linear=D1LIN_SCALE), device=device)[None]
        if self.kind == "static":
            X = torch.tensor(static_code(curves), device=device)
            if cue is not None and self.cue_heads:   # static uses ALPNs 0..659; cue on the free ALPNs 660+6q .. 665+6q
                X[:, 660 + 6 * cue:666 + 6 * cue] = 150.0
            return X[None]
        c = torch.tensor(curves, device=device)
        B = c.shape[0]; half = (self.w - 1) // 2
        offs = torch.arange(-half, half + 1, device=device) * self.d
        bins = torch.tensor(BINS, device=device)
        chan_of = torch.tensor(self.chan_of, device=device)
        out = torch.zeros(self.G, B, 685, device=device)
        prev = None
        for g, cen in enumerate(self.centres):
            v = c[:, cen + offs]                                           # [B, w]
            bump = torch.exp(-.5 * ((v[:, :, None] - bins) / .105) ** 2)  # [B,w,18]
            feats = [bump, torch.relu(v)[:, :, None], torch.relu(-v)[:, :, None]]
            if self.kind == "onoff":
                dv = torch.zeros_like(v) if prev is None else v - prev
                feats += [torch.relu(dv * 8).clamp(max=1)[:, :, None], torch.relu(-dv * 8).clamp(max=1)[:, :, None]]
            prev = v
            ch = 200.0 * torch.cat(feats, 2).reshape(B, -1)              # [B, C] slot-major
            if self.pos:   # efference copy of gaze position (independent of the curve)
                pc = torch.exp(-.5 * ((torch.linspace(0, 32, 9, device=device) - cen) / 2.0) ** 2)
                ch = torch.cat([ch, 200.0 * pc[None].expand(B, 9)], 1)
            Xg = torch.zeros(B, 685, device=device)
            m = chan_of >= 0
            Xg[:, m] = ch[:, chan_of[m]]
            if cue is not None and self.cue_heads:
                cm = torch.tensor(self.cue_of == cue, device=device)
                Xg[:, cm] = 150.0
            out[g] = Xg
        return out
