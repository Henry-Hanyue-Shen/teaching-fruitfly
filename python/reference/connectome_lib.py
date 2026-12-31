"""Fruitfly MNIST: shared library.

- Loads MNIST + fixed split from $FRUITFLY_DATA (default: <repo>/data/local)
- Loads FlyWire v783 mushroom-body connectivity from $FRUITFLY_DATA/mb_graph.npz, or, if that
  file is absent, from the committed CSV edge lists in <repo>/data/flywire_mb_v783/
- Deterministic image encoders -> 685 ALPN drive vectors
- Shiu-et-al. LIF mean-field (f-I curve) rate model on the real connectome
- Ridge / logistic readouts on KC (or MBON) activity
"""
import json, os, time
import numpy as np
import torch
import torch.nn.functional as F

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("FRUITFLY_DATA", os.path.join(_REPO, "data", "local"))
DATA = WORK
CSV_DIR = os.path.join(_REPO, "data", "flywire_mb_v783")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

# Shiu et al. 2024 LIF constants (mV, ms)
V0, VRST, VTH = -52.0, -52.0, -45.0
THETA = VTH - V0            # 7 mV rheobase
TAU_M, TAU_SYN, T_RFC = 20.0, 5.0, 2.2
W_SYN = 0.275               # mV per signed synapse
RMAX = 220.0                # Hz at pixel value 1.0 in hae reader (COURSES.suji.hz)


def load_mnist():
    d = np.load(f"{WORK}/mnist.npz")
    s = np.load(f"{WORK}/split.npz")
    Xtr = torch.from_numpy(d["Xtr"])            # (60000,28,28) uint8
    ytr = torch.from_numpy(d["ytr"]).long()
    Xte = torch.from_numpy(d["Xte"])            # (10000,28,28)
    yte = torch.from_numpy(d["yte"]).long()
    return Xtr, ytr, Xte, yte, s["train_idx"], s["val_idx"]


def _csv_dense(name, n_post, n_pre):
    e = np.loadtxt(f"{CSV_DIR}/{name}.csv", delimiter=",", skiprows=1, dtype=np.int64).reshape(-1, 3)
    W = np.zeros((n_post, n_pre), dtype=np.float32)
    np.add.at(W, (e[:, 1], e[:, 0]), e[:, 2].astype(np.float32))
    return torch.from_numpy(W)


def alpn_cell_type_ids():
    """FlyWire cell-type id of every ALPN, in local ALPN order (npz if present, else committed CSV)."""
    if os.path.exists(f"{WORK}/mb_graph.npz"):
        d = np.load(f"{WORK}/mb_graph.npz", allow_pickle=True)
        return d["sub_group"][d["sub_kind"] == 1]
    rows = [l.split(",") for l in open(f"{CSV_DIR}/neurons.csv").read().splitlines()[1:]]
    return np.array([int(r[3]) for r in rows if r[0] == "alpn"])


def load_mb():
    if not os.path.exists(f"{WORK}/mb_graph.npz"):   # committed compact export (ALPN/KC/MBON only)
        return dict(W_pn_kc=_csv_dense("alpn_to_kc", 5177, 685), W_kc_mbon=_csv_dense("kc_to_mbon", 96, 5177),
                    W_mbon_kc=_csv_dense("mbon_to_kc", 5177, 96), W_mbon_mbon=_csv_dense("mbon_to_mbon", 96, 96))
    """Return dense connectivity matrices between MB cell classes (local subgraph numbering)."""
    d = np.load(f"{WORK}/mb_graph.npz", allow_pickle=True)
    kind = d["sub_kind"]
    idx = {k: np.where(kind == v)[0] for k, v in dict(alpn=1, kc=2, mbon=3, dan=4, mbin=5).items()}
    def dense(name, post_kind, pre_kind):
        pre = d[name + "_pre"]; post = d[name + "_post"]; w = d[name + "_w"].astype(np.float32)
        W = np.zeros((len(idx[post_kind]), len(idx[pre_kind])), dtype=np.float32)
        pm = {v: i for i, v in enumerate(idx[pre_kind])}
        qm = {v: i for i, v in enumerate(idx[post_kind])}
        for a, b, c in zip(pre, post, w):
            W[qm[b], pm[a]] += c
        return torch.from_numpy(W)
    return dict(
        W_pn_kc=dense("alpn_kc", "kc", "alpn"),      # (5177,685)
        W_kc_mbon=dense("kc_mbon", "mbon", "kc"),    # (96,5177)
        W_kc_kc=dense("kc_kc", "kc", "kc"),          # (5177,5177)
        W_mbin_kc=dense("mbin_kc", "kc", "mbin"),    # (5177,4)
        W_kc_mbin=dense("kc_mbin", "mbin", "kc"),    # (4,5177)
        W_dan_kc=dense("dan_kc", "kc", "dan"),
        W_dan_mbon=dense("dan_mbon", "mbon", "dan"),
        W_alpn_mbon=dense("alpn_mbon", "mbon", "alpn"),
        W_alpn_kc_signed=dense("alpn_kc", "kc", "alpn"),
        idx=idx,
    )


# ------------------------------------------------------------------ readout
def ridge_fit_solve(H, Y, lam, bias=True):
    """Ridge regression on features H (N,D) -> one-hot Y (N,C). Returns W (D(+1),C)."""
    if bias:
        H = torch.cat([H, torch.ones(H.shape[0], 1, device=H.device, dtype=H.dtype)], dim=1)
    D = H.shape[1]
    A = H.T @ H
    A.diagonal().add_(lam)
    b = H.T @ Y
    return torch.linalg.solve(A, b)


def ridge_accumulate(H, Y, A=None, b=None, bias=True):
    if bias:
        H = torch.cat([H, torch.ones(H.shape[0], 1, device=H.device, dtype=H.dtype)], dim=1)
    if A is None:
        A = torch.zeros(H.shape[1], H.shape[1], device=H.device, dtype=torch.float32)
        b = torch.zeros(H.shape[1], Y.shape[1], device=H.device, dtype=torch.float32)
    A.add_(H.T @ H)
    b.add_(H.T @ Y)
    return A, b


def ridge_eval(H, y, W, bias=True):
    if bias:
        H = torch.cat([H, torch.ones(H.shape[0], 1, device=H.device, dtype=H.dtype)], dim=1)
    pred = (H @ W).argmax(1)
    return (pred == y).float().mean().item()


# ------------------------------------------------------------------ encoders
def center_by_com(x):
    """Integer center-of-mass shift so the intensity COM sits at (13.5,13.5)."""
    B = x.shape[0]
    s = x.sum(dim=(1, 2)).clamp_min(1e-6)
    yy = torch.arange(28, device=x.device, dtype=x.dtype)
    my = (x.sum(2) * yy).sum(1) / s
    mx = (x.sum(1) * yy).sum(1) / s
    dy = torch.round(13.5 - my).long()
    dx = torch.round(13.5 - mx).long()
    out = torch.empty_like(x)
    pairs = torch.stack([dy, dx], 1)
    uniq = torch.unique(pairs, dim=0)
    for k in range(uniq.shape[0]):
        a, b = int(uniq[k, 0]), int(uniq[k, 1])
        m = (dy == a) & (dx == b)
        out[m] = torch.roll(x[m], shifts=(a, b), dims=(1, 2))
    return out


def deskew_com(x, shear_strength=1.0):
    """Center-of-mass centering + moment-based shear deskew (deterministic per image).

    x: (B,28,28) float in [0,1]. Computes the intensity COM and the covariance
    C = [[mu20, mu11],[mu11, mu02]] around it, then shears so the x-y covariance
    vanishes: x' = x - c*(y - cy), c = mu11/mu02. Uses bilinear sampling.
    shear_strength=0 gives pure COM centering.
    """
    B = x.shape[0]
    dev = x.device
    yy, xx = torch.meshgrid(torch.arange(28, device=dev, dtype=x.dtype),
                            torch.arange(28, device=dev, dtype=x.dtype), indexing="ij")
    s = x.sum(dim=(1, 2)).clamp_min(1e-6)
    cy = (x * yy).sum(dim=(1, 2)) / s
    cx = (x * xx).sum(dim=(1, 2)) / s
    dy = yy[None] - cy[:, None, None]
    dx = xx[None] - cx[:, None, None]
    mu11 = (x * dx * dy).sum(dim=(1, 2)) / s
    mu02 = (x * dy * dy).sum(dim=(1, 2)) / s
    c = shear_strength * mu11 / (mu02 + 1e-6)          # pixel units
    c = c.clamp(-1.5, 1.5)
    # normalized coords: x_norm = x_px/14 - 1; we want input x_px = out_x_px + c*(out_y_px-cy)
    cy_n = cy / 14.0 - 1.0
    theta = torch.zeros(B, 2, 3, device=dev, dtype=x.dtype)
    theta[:, 0, 0] = 1.0
    theta[:, 0, 1] = c
    theta[:, 0, 2] = -c * cy_n + (13.5 - cx) / 14.0
    theta[:, 1, 1] = 1.0
    theta[:, 1, 2] = (13.5 - cy) / 14.0
    gap = 2.0 / 28.0
    grid = F.affine_grid(theta, (B, 1, 28, 28), align_corners=False)
    out = F.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0]
    return out


def com_shift_from_ref(x, ref_y=13.5, ref_x=13.5):
    """COM centering only (bilinear)."""
    B = x.shape[0]; dev = x.device
    yy, xx = torch.meshgrid(torch.arange(28, device=dev, dtype=x.dtype),
                            torch.arange(28, device=dev, dtype=x.dtype), indexing="ij")
    s = x.sum(dim=(1, 2)).clamp_min(1e-6)
    cy = (x * yy).sum(dim=(1, 2)) / s
    cx = (x * xx).sum(dim=(1, 2)) / s
    theta = torch.zeros(B, 2, 3, device=dev, dtype=x.dtype)
    theta[:, 0, 0] = 1.0; theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = (cx - ref_x) / 14.0
    theta[:, 1, 2] = (cy - ref_y) / 14.0
    grid = F.affine_grid(theta, (B, 1, 28, 28), align_corners=False)
    return F.grid_sample(x[:, None], grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0]


_sx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
_sy = _sx.t()
_KX = (_sx / 8.0)[None, None]
_KY = (_sy / 8.0)[None, None]


def gradients(x):
    """x (B,28,28) -> gx, gy (B,28,28)."""
    x4 = x[:, None]
    gx = F.conv2d(x4, _KX.to(x.device), padding=1)[:, 0]
    gy = F.conv2d(x4, _KY.to(x.device), padding=1)[:, 0]
    return gx, gy


def hog(x, nb=9, cell=4, block=2, eps=1e-4, norm="block"):
    """HOG features of x (B,28,28) in [0,1]. Returns (B, D) float."""
    B, H, Wd = x.shape
    gx, gy = gradients(x)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-12)
    ang = torch.atan2(gy, gx) % np.pi
    binw = np.pi / nb
    b = ang / binw
    b0 = torch.floor(b).long() % nb
    frac = b - torch.floor(b)
    b1 = (b0 + 1) % nb
    contrib = torch.zeros(B, H, Wd, nb, device=x.device, dtype=x.dtype)
    contrib.scatter_add_(3, b0[..., None], (mag * (1 - frac))[..., None])
    contrib.scatter_add_(3, b1[..., None], (mag * frac)[..., None])
    nc = H // cell
    hist = contrib.reshape(B, nc, cell, Wd // cell, cell, nb).sum(dim=(2, 4))  # (B,nc,nc,nb)
    if norm == "cell":
        hist = hist / (hist.norm(dim=-1, keepdim=True) + eps)
        return hist.reshape(B, -1)
    # block normalization (2x2 cells, stride 1)
    blocks = []
    for i in range(nc - block + 1):
        for j in range(nc - block + 1):
            blk = hist[:, i:i + block, j:j + block, :].reshape(B, -1)
            blocks.append(blk / (blk.norm(dim=-1, keepdim=True) + eps))
    out = torch.cat(blocks, 1)
    return out


def _gabor_bank(device):
    """Fixed bank: 8 orientations x 3 scales, even+odd cosine/sine Gabor; returns (F,1,k,k)."""
    ks = []
    specs = [(1.0, 3.0), (1.5, 4.5), (2.5, 7.5)]
    rmax = max(int(np.ceil(3 * s)) for s, _ in specs)
    for sigma, lam in specs:
        r = int(np.ceil(3 * sigma))
        y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
        for o in range(8):
            th = np.pi * o / 8
            xr = x * np.cos(th) + y * np.sin(th)
            yr = -x * np.sin(th) + y * np.cos(th)
            env = np.exp(-(xr ** 2 + (0.5 * yr) ** 2) / (2 * sigma ** 2))
            kc = env * np.cos(2 * np.pi * xr / lam)
            ks_ = env * np.sin(2 * np.pi * xr / lam)
            for k in (kc, ks_):
                k = k - k.mean()
                k = k / (np.abs(k).sum() + 1e-8)
                if r < rmax:
                    k = np.pad(k, rmax - r)
                ks.append(k)
    K = torch.from_numpy(np.stack(ks)).float()
    return K[:, None].to(device)


def gabor_features(x, device, pool=4):
    """Phase-invariant Gabor energy (even/odd quadrature) pooled to 7x7. (B,24*49)."""
    K = _gabor_bank(device)
    n_pairs = K.shape[0] // 2
    outs = []
    x4 = x[:, None]
    # group to limit memory: pairs are adjacent (even, odd)
    e = F.conv2d(x4, K, padding=K.shape[-1] // 2)
    even = e[:, 0::2]; odd = e[:, 1::2]
    en = torch.sqrt(even * even + odd * odd + 1e-12)                 # (B,24,28,28)
    en = F.avg_pool2d(en, pool, stride=pool)                          # (B,24,7,7)
    return en.reshape(x.shape[0], -1)


def dog_features(x, device, sigmas=(0.8, 1.6, 3.2)):
    """Center-surround (Laplacian-of-Gaussian approx) ON/OFF rectified energy, pooled 4x4."""
    out = []
    for s in sigmas:
        r = max(1, int(np.ceil(3 * s)))
        y, xg = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
        g = np.exp(-(xg ** 2 + y ** 2) / (2 * s * s)); g /= g.sum()
        k = g - g.mean()
        Kt = torch.from_numpy(k)[None, None].to(device)
        resp = F.conv2d(x[:, None], Kt, padding=r)[:, 0]
        out += [F.avg_pool2d(F.relu(resp)[:, None], 4), F.avg_pool2d(F.relu(-resp)[:, None], 4)]
    return torch.cat(out, 1).reshape(x.shape[0], -1)


def raw_features(x, size=14):
    """Low-pass raw pixels: adaptive average pool to size x size."""
    return F.adaptive_avg_pool2d(x[:, None], (size, size)).reshape(x.shape[0], -1)


def random_project(f, out_dim, seed, mode="gauss", scale=None):
    """Fixed deterministic random projection f (B,d) -> (B,out_dim), float32 on same device."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    d = f.shape[1]
    if mode == "gauss":
        P = torch.randn(d, out_dim, generator=g) / np.sqrt(d)
    elif mode == "pos":
        P = torch.rand(d, out_dim, generator=g) / np.sqrt(d) * 1.73
    elif mode == "orth":
        q = min(d, out_dim)
        a = torch.randn(d, q, generator=g)
        Q, _ = torch.linalg.qr(a)
        P = Q[:, :out_dim] if out_dim <= q else torch.cat([Q, torch.zeros(d, out_dim - q)], 1)
        P = P * np.sqrt(d / out_dim) if out_dim <= q else P
    return f @ P.to(f.device)


def to_pn_drive(z, method="sigmoid"):
    """Map projected features (B,685) -> nonnegative ALPN drive in [0,1]-ish."""
    if method == "sigmoid":
        # robust per-feature? no: use global scale so encoding is deterministic per image
        sd = z.std().clamp_min(1e-6)
        return torch.sigmoid(z / sd)
    if method == "relu":
        return F.relu(z)
    if method == "affine":
        lo = z.min(); hi = z.max()
        return (z - lo) / (hi - lo + 1e-8)
    raise ValueError(method)


# ------------------------------------------------------------------ fly circuit
def lif_rate(g, theta=THETA, tau_m=TAU_M, t_rfc=T_RFC):
    """Steady-state firing rate (Hz) of the Shiu LIF for constant synaptic drive g (mV).

    dv/dt = (v0 - v + g)/tau_m, reset v0, threshold v0+theta, refractory t_rfc:
        f = 1 / (t_rfc + tau_m * ln(g/(g-theta)))   for g > theta.
    """
    gp = g.clamp_min(theta + 1e-4)
    T = t_rfc + tau_m * torch.log(gp / (gp - theta))
    # T is in ms -> firing rate in Hz is 1000/T
    return torch.where(g > theta, 1000.0 / T, torch.zeros_like(g))


def kc_rate_from_pn(x, W, gain):
    """x (B,685) ALPN drive in [0,1] -> KC steady-state rates (B,5177) in Hz.

    gain = w_syn * tau_syn * Rmax_HZ * (optional encoder scale).
    With gain = 0.275*0.005*220 = 0.3025 this equals the hae reader's scale when x is
    the 12x12 pixel value (220 Hz * pixel).
    """
    g = gain * (x @ W.T)          # (B,5177) mV
    return lif_rate(g), g
