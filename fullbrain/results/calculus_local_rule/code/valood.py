"""OOD-VALIDATION split for selection (never a test): families disjoint from train (affine/quadratic/cubic/sin/cos) AND from all
sealed test splits (family: exp/logistic/softplus/abs; composition: sin_quadratic/square_sin/cube_sin/sin_cubic):
  quartic  (z^4 - c z^2 mix), gauss (Gaussian bump), tanh3 (tanh of a cubic), sinplus (sin + linear drift), parameters drawn from a
  band BETWEEN the train and the parameter-test ranges (amp 0.65-0.70, |h| 0.35-0.5, k 0.85-0.9) half of the time, else train range.
Labels exactly as data_encoders.make_split (derivative/concavity sign at x=0, monotonicity and extrema from the dense derivative
on 1025 points), derivatives by central finite differences of the analytic function (h=1e-5). No jump probes (all labelled).
"""
import numpy as np, sys
sys.path.insert(0, "/tmp/hshen14_fruitfly_fullbrain_20261231/pyexp/calculus")
import data_encoders as de  # noqa

FAM = ["quartic", "gauss", "tanh3", "sinplus"]


def f(kind, x, h, k, m):
    z = (x - h) / 2
    if kind == "quartic": return 4 * z ** 4 - m * z * z
    if kind == "gauss": return np.exp(-(z / (0.25 + 0.2 * k)) ** 2)
    if kind == "tanh3": return np.tanh(3 * (z ** 3 + 0.3 * m * z))
    if kind == "sinplus": return 0.6 * np.sin(k * np.pi * (x - h)) + 0.4 * m * z
    raise ValueError(kind)


def make(n=768, seed=777):
    rng = np.random.default_rng(seed); C, Y = [], []
    for i in range(n):
        kind = FAM[i % 4]
        if rng.random() < 0.5:
            amp = rng.uniform(.65, .70); h = rng.uniform(.35, .5) * rng.choice([-1, 1]); k = rng.uniform(.85, .9)
        else:
            amp = rng.uniform(.3, .65); h = rng.uniform(-.35, .35); k = rng.uniform(.45, .85)
        amp *= rng.choice([-1, 1]); m = rng.uniform(-1, 1)
        if rng.random() < .3: h = 0.
        off = rng.uniform(-.1, .1); e = 1e-5
        g = lambda x: (amp * f(kind, x, h, k, m) + off) / 1.4  # noqa
        y = g(de.X); yd = (g(de.XD + e) - g(de.XD - e)) / (2 * e)
        d0 = (g(e) - g(-e)) / (2 * e); dd0 = (g(e) - 2 * g(0.) + g(-e)) / e ** 2 if False else (g(1e-3) - 2 * g(0.) + g(-1e-3)) / 1e-6
        y = np.clip(y, -0.99, 0.99)
        der = de.sgn(d0, 1e-6); conc = de.sgn(dd0, 1e-4)
        mono = 2 if yd.min() >= -1e-6 and yd.max() > 1e-6 else 0 if yd.max() <= 1e-6 and yd.min() < -1e-6 else 1
        s = np.sign(yd[np.abs(yd) > 1e-6]); ext = min(2, int(np.sum(s[1:] != s[:-1])))
        C.append(y.astype(np.float32)); Y.append([der, mono, ext, conc])
    return np.array(C, np.float32), np.array(Y, np.int64)


if __name__ == "__main__":
    C, Y = make()
    for h in range(4):
        print(h, np.bincount(Y[:, h], minlength=3))
