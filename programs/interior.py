#!/usr/bin/env python3
"""Mean effect h(z) of one added point, for z in the middle of a slab of a static closed universe
of radius 1 (scalar curvature R = 6). Floating point; no theorem depends on it.

python3 interior.py           four layers; h must follow the expansion by hand
                                  sigma^(1/2) h = -3/2 + 2.994 sigma^(-1/2) + (s log sigma + const)/sigma
python3 interior.py control   first layer coefficient -9.01 in place of -9, so that the integral of
                              s^(-1/2) f(s) is not 0; then h must grow like sigma^(1/2)

Space is RP^3 (slab longer than pi) or S^3 (slab longer than 2 pi, so that all light from a point
meets again at the antipode inside the slab). Up to exponentially small terms
    h = c0 + c1 * integral over x >= z of [2 sigma f(sigma V) + sigma^2 V f'(sigma V)],
and V = V(z,x) has a closed form. The mesh follows the zeros of V: at fixed w = s+d the variable
u = s-d runs from 0 to the point where sigma V = 60. The constant s and the two terms before it are
calculated in rational arithmetic from the Taylor series of V.
"""
import sys
from fractions import Fraction as Fr
from math import comb, gamma, log
import numpy as np

pi = np.pi
b = [1.0, -9.0, 16.0, -8.0]
control = len(sys.argv) > 1 and sys.argv[1] == "control"
if control:
    b[1] = -9.01
c1 = 4 / 6 ** 0.5
c0 = -c1
X = 60.0                                       # sigma V is cut at this value


def phi(sig, V):
    s = sig * V
    f = np.exp(-s) * (b[0] + b[1] * s + b[2] * s ** 2 / 2 + b[3] * s ** 3 / 6)
    fp = np.exp(-s) * (b[1] - b[0] + (b[2] - b[1]) * s + (b[3] - b[2]) * s ** 2 / 2 - b[3] * s ** 3 / 6)
    return 2 * sig * f + sig * s * fp


def gauss(breaks, n):
    x, w = np.polynomial.legendre.leggauss(n)
    br = np.asarray(breaks, float)
    m, h = (br[1:] + br[:-1]) / 2, (br[1:] - br[:-1]) / 2
    return (m[:, None] + h[:, None] * x).ravel(), (h[:, None] * w).ravel()


def V1(u, w):
    """volume of a causal interval of R x S^3, u = s-d >= 0, w = s+d <= 2 pi"""
    d = (w - u) / 2
    return pi / 2 * (u * w - 4 * d * np.sin(u / 2) * np.sin(w / 2) / np.sin(d))


def V2(a, c):
    """R x RP^3 with light from both sides, a = s-d >= 0 and c = s-pi+d >= 0"""
    C = lambda t: t / 2 * np.sin(t / 2)
    S = lambda t: np.sin(t / 2) - t / 2 * np.cos(t / 2)
    overlap = 2 * pi / np.cos((a - c) / 2) * (C(a) * C(c) + S(a) * S(c))
    return V1(a, pi + c) + V1(c, pi + a) - 2 * overlap


def volume(space, s, d):
    if space == "RP3":
        return V1(s - d, s + d) if s + d < pi else V2(s - d, s - pi + d)
    return V1(s - d, s + d) if s + d < 2 * pi else 2 * pi ** 2 * (s - pi)


def sample(space, s, d, N=400000, seed=7):
    """the same volume by random points, with its standard error"""
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(N, 4))
    g /= np.linalg.norm(g, axis=1)[:, None]
    p, q = g[:, 0], g[:, 0] * np.cos(d) + g[:, 1] * np.sin(d)
    if space == "RP3":
        p, q = np.abs(p), np.abs(q)
    t = rng.random(N) * s
    hit = (np.arccos(np.clip(p, -1, 1)) <= t) & (np.arccos(np.clip(q, -1, 1)) <= s - t)
    box = s * (pi ** 2 if space == "RP3" else 2 * pi ** 2)
    return box * hit.mean(), box * hit.std() / N ** 0.5


def one_sheet(sig, w, ww, n):
    """integral over 0 < u < min(w, end of the range of sigma V < 60)"""
    lo, hi = np.zeros_like(w), w * (1 - 1e-12)
    cut = sig * V1(hi, w) > X
    for _ in range(80):
        mid = (lo + hi) / 2
        big = sig * V1(mid, w) > X
        lo, hi = np.where(cut & ~big, mid, lo), np.where(cut & big, mid, hi)
    tau, wt = gauss([0, .02, .06, .12, .2, .3, .45, .7, 1], n)
    u, W = hi[:, None] * tau, np.repeat(w[:, None], len(tau), 1)
    return np.sum(ww[:, None] * wt * hi[:, None] * 2 * pi * np.sin((W - u) / 2) ** 2 * phi(sig, V1(u, W)))


def h(space, sig, n, k):
    """n = nodes for each panel, k = number of panels in the long directions"""
    wc = (24 * X / (pi * sig)) ** 0.25
    near = np.linspace(0, wc, k + 1)
    if wc >= pi:
        raise ValueError("sigma too small")
    total = one_sheet(sig, *gauss(near, n), n) + one_sheet(sig, *gauss(np.geomspace(wc, pi, 2 * k + 1), n), n)
    if space == "RP3":                         # both sheets: 0 < c < a
        a, wa = gauss(np.linspace(0, min((X / sig) ** 0.5, pi / 2), 2 * k + 1), n)
        x, wx = gauss([0, .5, 1], n)
        A, Cc = np.repeat(a[:, None], len(x), 1), a[:, None] * x
        total += np.sum(wa[:, None] * wx * a[:, None] * 2 * pi * np.cos((A - Cc) / 2) ** 2 * phi(sig, V2(A, Cc)))
    else:                                      # up to the antipode, w = 2 pi - g, and behind it
        g = np.concatenate([[0], np.geomspace(X / sig / 100, pi, 4 * k + 1)])
        gg, wg = gauss(g, n)
        total += one_sheet(sig, 2 * pi - gg, wg, n)
        r, wr = gauss(np.linspace(0, X / sig / pi ** 2, 2 * k + 1), n)      # r = g' + u, V = pi^2 r, u from r/2 to r
        x, wx = gauss([.5, 1], n)
        o, u = r[:, None] * (1 - x), r[:, None] * x                          # w = 2 pi + o, d = pi - (u - o)/2
        total += np.sum(wr[:, None] * wx * r[:, None] * 2 * pi * np.sin((u - o) / 2) ** 2 * phi(sig, pi ** 2 * r[:, None]))
    return c0 + c1 * total


# --- the expansion by hand, in rational arithmetic: polynomials in u and w as {(i, j): coefficient} ---
N = 8


def mul(p, q):
    r = {}
    for (i, j), x in p.items():
        for (k, l), y in q.items():
            if i + j + k + l <= N + 2:
                r[i + k, j + l] = r.get((i + k, j + l), 0) + x * y
    return r


def add(p, q, c=Fr(1)):
    r = dict(p)
    for k, y in q.items():
        r[k] = r.get(k, 0) + c * y
    return r


def power(m):                                  # (w - u)^m
    return {(i, m - i): Fr((-1) ** i * comb(m, i)) for i in range(m + 1)}


def log_coefficient(k):
    """coefficient of dw/w * (24 v/pi)^(k/2) in vol{V < v}, divided by 2 pi (Lagrange inversion)"""
    lam = {}                                   # log of sinc(u/2) sinc(w/2) / sinc((w-u)/2)
    for m, c in ((2, Fr(1, 6)), (4, Fr(1, 180)), (6, Fr(1, 2835)), (8, Fr(1, 37800)), (10, Fr(1, 467775))):
        lam = add(lam, add(add(power(m), {(m, 0): Fr(1)}, Fr(-1)), {(0, m): Fr(1)}, Fr(-1)), c / 2 ** m)
    e, term = {}, {(0, 0): Fr(1)}
    for m in range(1, 6):
        term = {key: x / m for key, x in mul(term, lam).items()}
        e = add(e, term, Fr(-1))
    ratio = {(i - 1, j - 1): 12 * x for (i, j), x in e.items() if x}        # V / (pi/24 u^2 w^2)
    assert ratio[0, 0] == 1
    P = {key: x for key, x in ratio.items() if key != (0, 0)}
    out, term, c = {(0, 0): Fr(1)}, {(0, 0): Fr(1)}, Fr(1)
    for m in range(1, 5):
        c *= (Fr(-k, 2) - m + 1) / m
        term = mul(term, P)
        out = add(out, term, c)
    dens = {}                                  # sin^2((w-u)/2)
    for m, x in ((2, Fr(1, 4)), (4, Fr(-1, 48)), (6, Fr(1, 1440)), (8, Fr(-1, 80640))):
        dens = add(dens, power(m), x)
    return mul(dens, out).get((k - 1, k - 1), Fr(0)) / k


ok = True
C = {k: log_coefficient(k) for k in (2, 3, 4, 5)}
print("logarithmic coefficients over 2 pi:", *(f"{C[k]}" for k in C))
ok &= C[2] == Fr(-1, 4) and C[3] == Fr(-1, 16) and C[4] == Fr(-1, 100)
B = {k: -float(C[k]) * 2 * pi / 4 * (24 / pi) ** (k / 2) for k in C}         # v^(k/2) log v in vol{V < v}
first = -c1 * B[3] * pi ** 0.5 / 4
second = 2 * c1 * B[4]
slope = c1 * B[5] * 1.25 * (-4 * gamma(2.5))
print(f"expansion: {first:.6f} + {second:.6f} sigma^(-1/2) + ({slope:.4f} log sigma + const)/sigma")
ok &= abs(first + 1.5) < 1e-12 and abs(c1 * B[2] / 3 - c1) < 1e-12

print("closed form of the volume against random points")
for space, s, d in (("RP3", 1.0, 0.4), ("RP3", 1.9, 1.3), ("RP3", 2.4, 0.9), ("S3", 2.0, 1.2), ("S3", 3.3, 2.6), ("S3", 3.5, 3.0)):
    m, err = sample(space, s, d)
    exact = volume(space, s, d)
    print(f"  {space} s={s} d={d}: {exact:.4f}   sampled {m:.4f} +- {err:.4f}")
    ok &= abs(exact - m) < 4.5 * err
growth = []
for space in ("RP3", "S3"):
    print(f"sigma^(1/2) h in the middle, space {space}: two meshes, the first two terms by hand, rest * sigma")
    rest, size = [], []
    sigmas = (1e3, 1e4, 1e5)
    for sig in sigmas:
        coarse, fine = (h(space, sig, n, k) * sig ** 0.5 for n, k in ((14, 8), (20, 12)))
        hand = first + second * sig ** -0.5
        rest.append(sig * (fine - hand))
        size.append(abs(fine) / sig ** 0.5)
        print(f"  sigma={sig:.0e}: {coarse:.7f} {fine:.7f}   {hand:.5f}   {rest[-1]:.3f}")
        ok &= abs(coarse - fine) * sig < 0.1
    # rest = slope * log sigma + const + O(sigma^(-1/2) log sigma): the defect must shrink with sigma
    defect = [abs(y - x - slope * log(10)) for x, y in zip(rest, rest[1:])]
    print(f"  steps of the last column {rest[1] - rest[0]:.3f} {rest[2] - rest[1]:.3f}, limit by hand {slope * log(10):.3f}")
    ok &= defect[1] < 1 and defect[1] < max(defect[0] / 2, 0.2)
    growth += [y / x for x, y in zip(size, size[1:])]
if control:
    print("growth of |h| when sigma grows by 10:", " ".join(f"{r:.3f}" for r in growth), "  10^(1/2) = 3.162")
    good = (not ok) and all(2.9 < r < 3.5 for r in growth)
    print("RESULT interior control: h grows like sigma^(1/2), as it must" if good else "RESULT interior control FAILED")
    sys.exit(0 if good else 1)
print("RESULT interior the expansion by hand is reproduced" if ok else "RESULT interior FAILED")
sys.exit(0 if ok else 1)
