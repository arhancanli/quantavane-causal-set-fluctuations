"""Numbers behind Theorems 10 and 11: the logarithm of the second-order term, and its coefficient in constant curvature.

Usage: python3 second_term.py            (all tests)
       python3 second_term.py control    (a changed layer coefficient and a wrong power of the conformal factor; must be detected)

No theorem depends on this program.  Units: kappa = pi sigma/24 = 1.  Kernel f(s) = exp(-s) (1 - 9 s + 8 s^2 - 4 s^3/3).
 (a) The function Lambda(xi) = int p^3 f''(p^2) C(xi/p) dp of Section 14, C = overlap of two paraboloids.  Its moments
     int xi^m Lambda dxi vanish for m = 0, 1, 2 and not for m = 3.  This is the reason why the logarithm cannot be absent.
 (b) The coefficient c_2 for the flat interval of volume 1, against the published enclosure of S. Yan,
     zenodo.25523945, .530913969445.
 (c) L_3 = int l^3 over all null chords, for causal intervals of constant curvature 12 h, directly at the entry point of
     the chord, with numerically integrated affine lengths, against the formula of Theorem 11(b); and the volumes against
     the formula in terms of the proper time.
 (d) The slope sqrt(24/pi)/240 in R V^(1/2).
"""
import sys
import numpy as np
from math import pi, sqrt
from scipy.interpolate import CubicSpline

control = sys.argv[1:] == ["control"]
P = np.polynomial.Polynomial
b1 = -9.2 if control else -9.0
f0 = P([1, b1, 8, -4 / 3])
der = lambda q: q.deriv() - q                          # f = exp(-s) q(s)  ->  f' = exp(-s) (q' - q)
f2 = der(der(f0))


def gl(n, a=0.0, b=1.0):
    x, w = np.polynomial.legendre.leggauss(n)
    return a + (b - a) * (x + 1) / 2, (b - a) * w / 2


bad = []


def report(name, got, want, tol):
    ok = abs(got - want) <= tol
    print("%-52s %14.9f  expected %14.9f  tolerance %.0e  %s" % (name, got, want, tol, "ok" if ok else "DIFFERENT"))
    if not ok:
        bad.append(name)


# ---------- the overlap C(beta) = int (1-r^2)_+ (1-|r+sqrt(beta) e|^2)_+ d^2r, exact inner integral
X48, W48 = gl(48)


def C(beta):
    B = np.sqrt(np.minimum(beta, 4.0)) / 2
    lo = np.arcsin(B)
    ph = lo[..., None] + (pi / 2 - lo)[..., None] * X48
    wt = (pi / 2 - lo)[..., None] * W48
    s, m = np.sin(ph), np.cos(ph) ** 2
    M = 1 - (s - 2 * B[..., None]) ** 2
    return (wt * 4 * m * m * (2 * M / 3 - 2 * m / 15)).sum(-1)


TOP = 6.5                                              # exp(-TOP^2) is below 1e-18
g, wg = gl(140)
xi = np.linspace(0, 1, 1100) ** 2 * 4 * TOP
Lam = np.zeros(len(xi))
for i, z in enumerate(xi):
    a = z / 4                                          # C(beta) = 0 for beta >= 4
    q, w = a + (TOP - a) * g, (TOP - a) * wg
    if TOP - a > 1e-12:
        Lam[i] = (w * q ** 3 * np.exp(-q * q) * f2(q * q) * C(z / q)).sum()
spline = CubicSpline(np.sqrt(xi), Lam)
L = lambda z: np.where(z < 4 * TOP, spline(np.sqrt(np.minimum(z, 4 * TOP))), 0.0)

# ---------- (a) moments.  By hand: int xi^m Lambda = int beta^m C(beta) dbeta * (1/2) (m+3)/2 (m+1)/2 M((m+1)/2)
from math import gamma
u, wu = gl(200)
be, wb = 4 * u * u, 8 * u * wu
z, wz = 4 * TOP * u * u, 8 * TOP * u * wu
for m in range(4):
    x = (m + 1) / 2
    M = gamma(x) * (1 - 9 * x + 8 * x * (x + 1) - 4 / 3 * x * (x + 1) * (x + 2))      # exact value for four layers
    cm = (wb * be ** m * C(be)).sum()
    want = cm * 0.5 * (m + 3) / 2 * (m + 1) / 2 * M
    report("moment %d of Lambda (M(%.1f) = %.6f)" % (m, x, M), (wz * z ** m * L(z)).sum(), want, 2e-6 * 10 ** m)

# ---------- (b) c_2 = c_1^2 (pi^2/128) (24/pi)^(9/2) nu L_3,  L_3 = (pi^2/48) (24/pi)^(3/2) for volume 1
t, wt = gl(80)
Y = TOP * t ** 2
wY = TOP * 2 * t * wt
nu = 0.0
for th, wh in zip(t / 2, wt / 2):                      # symmetric in theta -> 1 - theta
    t1, t2 = th * t, th + (1 - th) * t                 # the two pieces of min(theta/th, (1-theta)/(1-th))
    H = (1 - th) * (wt * th * t1 * L(Y[:, None] / (t1 * (1 - t1)))).sum(1)
    H += th * (wt * (1 - th) * (1 - t2) * L(Y[:, None] / (t2 * (1 - t2)))).sum(1)
    nu += 2 * wh * (wY * H * H).sum()
c2 = 8 / 3 * pi ** 2 / 128 * (24 / pi) ** 4.5 * nu * pi ** 2 / 48 * (24 / pi) ** 1.5
report("c_2, flat interval of volume 1", c2, 0.530913969445, 5e-8)

# ---------- (c) causal interval with the ends (-1/2,0), (1/2,0) in Om^2 eta, Om = 1/(1 + h x^2/4), curvature R = 12 h
x1, w1 = gl(70)
x2, w2 = gl(24)


def om(tt, r2, h):
    return 1 / (1 + h * (r2 - tt * tt) / 4)


def chords(h):
    """int l^3 d(flux): entry point y = p + r(1,m), direction k with 1 - m.k = w in [0,2], exit on the light cone of q."""
    A, B = x1[:, None], x1[None, :]
    r, w = (1 - A * A) / 2, 2 * (1 - B * B)
    jac = w1[:, None] * w1[None, :] * A * 4 * B
    l = (1 - 2 * r) / (2 * (1 - r * w))
    c = 1 - w
    om2 = 0.0                                          # int_0^1 Om^2 along the chord, by quadrature
    for v, wv in zip(x2, w2):
        om2 = om2 + wv * om(-0.5 + r + v * l, r * r + 2 * r * v * l * c + (v * l) ** 2, h) ** 2
    oy = om(-0.5 + r, r * r, h)
    affine = l * om2 / oy                              # affine length in a unit frame at y
    return (jac * 4 * pi * r * r * 2 * pi * w * oy ** 3 * affine ** 3).sum()


def volume(h):
    T, wT = x1 / 2, w1 / 2
    R = 0.5 - T
    rr = R[:, None] * x1[None, :]
    return (2 * wT[:, None] * R[:, None] * w1[None, :] * 4 * pi * rr ** 2 * om(T[:, None], rr ** 2, h) ** 4).sum()


POWER = 2 if control else 3


def closed(h):
    """The right side of the formula in Theorem 11(b)."""
    m = h / 16
    integral = (w1 * x1 * (1 - x1) ** 2 / ((1 + m - 2 * m * x1) ** POWER * (1 - m + 2 * m * x1) ** 2)).sum()
    return (pi / 24 / volume(h)) ** 1.5 * 12 / (1 + m) * integral


def volume_closed(h):
    """Volume of the interval from its proper time T: (4 pi/3)(2 log cosh(T/2) - tanh(T/2)^2) for curvature radius 1."""
    if h > 0:
        x = 2 * np.arctanh(sqrt(h) / 4)
        return 4 * pi / 3 * (2 * np.log(np.cosh(x)) - np.tanh(x) ** 2) / h ** 2
    x = 2 * np.arctan(sqrt(-h) / 4)
    return 4 * pi / 3 * (2 * np.log(np.cos(x)) + np.tan(x) ** 2) / h ** 2


C0, V0 = chords(0.0), volume(0.0)
report("L_3 of the flat interval of duration 1", C0, pi ** 2 / 48, 1e-7)
report("volume of the flat interval of duration 1", V0, pi / 24, 1e-12)
for h in (-8.0, -0.8, 0.8, 2.4, 8.0):
    report("volume, h = %4.1f" % h, volume(h), volume_closed(h), 1e-9)
    direct = (chords(h) / C0) / (volume(h) / V0) ** 1.5
    report("ratio, h = %4.1f, R V^(1/2) = %8.4f" % (h, 12 * h * sqrt(volume(h))), direct, closed(h), 1e-6)

# ---------- (d)
e = 1e-3
slope = (closed(e) - closed(-e)) / (12 * e * (sqrt(volume(e)) + sqrt(volume(-e))))
report("slope in R V^(1/2)", slope, sqrt(24 / pi) / 240, 1e-7)

if control:
    if len(bad) >= 5 and any("c_2" in x for x in bad) and any("ratio" in x for x in bad):
        print("RESULT second_term control: the changed layer and the wrong power are detected, as they must be")
        sys.exit(0)
    print("control NOT detected", bad)
    sys.exit(1)
if bad:
    print("FAILED", bad)
    sys.exit(1)
print("RESULT second_term the moments, the constant c_2 and the closed formula are reproduced")
