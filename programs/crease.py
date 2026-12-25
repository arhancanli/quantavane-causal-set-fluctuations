"""The mean effect h of one added point near a crease of a light cone, in the flat model of the remark at the end of Section 15.

Usage: python3 crease.py            (test)
       python3 crease.py control    (weight of the delta term on the light cone 2 per cent too large; must be detected)

No theorem depends on this program.  Units: kappa = pi sigma/24 = 1, four layers.
The pair density G(q) = f(q^2) + sigma int f'(q(x-y)^2) dx over all x in the future of z, q = q(z-y), is integrated
numerically from its definition.  Then the integral of c_1 sigma G over a causal interval I(p,z) with q(z-p) = g must be
c_0 Theta(g), and the integral over a wedge with 2 nu_1 nu_2/|<d nu_1,d nu_2>| = g must be c_0 (g Theta)'(g), where
    Theta(g) = exp(-g^2) - 3 int_0^1 (1-t)^2 exp(-g^2/t^2) dt .
The integral over x is cut at q(x-y) = 6 and G is tabulated; this limits the accuracy to about 1e-3.
"""
import sys
import numpy as np

control = sys.argv[1:] == ["control"]
P = np.polynomial.Polynomial
p = P([1, -9, 8, -4 / 3])
p1 = p.deriv() - p
f = lambda s: np.exp(-s) * p(s)
f1 = lambda s: np.exp(-s) * p1(s)


def gl(n, a, c):
    x, w = np.polynomial.legendre.leggauss(n)
    return (c - a) / 2 * x + (a + c) / 2, (c - a) / 2 * w


c1 = 4 / 6 ** 0.5
c0 = -c1
sg = 24 / np.pi


def G(q, n=220):
    """In the rest frame of z-y: q(x-y) = q + 2 sqrt(q) w0 + s with s = w0^2 - |w|^2, d^4w = 2 pi sqrt(w0^2-s) ds dw0."""
    R = 6.0
    W = (R - q) / (2 * q ** 0.5)
    if W <= 0:
        return f(q * q)
    x, wx = gl(n, 0, 1)
    w0, ww = W * x ** 2, W * 2 * x * wx
    smax = np.maximum(np.minimum(w0 ** 2, R - q - 2 * q ** 0.5 * w0), 0)
    s = smax[:, None] * (1 - (1 - x) ** 2)
    ds = smax[:, None] * 2 * (1 - x) * wx
    X = q + 2 * q ** 0.5 * w0[:, None] + s
    return f(q * q) + sg * 2 * np.pi * (ww[:, None] * ds * np.sqrt(np.maximum(w0[:, None] ** 2 - s, 0)) * f1(X * X)).sum()


t = np.linspace(-9, np.log(5.9), 500)
table = np.array([sg * G(q) for q in np.exp(t)])
low = -sg * sg * np.pi / 4                             # slope of sigma G in log q at q = 0, by hand
print("slope of sigma G in log q at small q: %.4f, by hand %.4f" % ((table[8] - table[0]) / (t[8] - t[0]), low))


def sG(q):
    l = np.log(np.maximum(q, 1e-300))
    return np.where(l < t[0], table[0] + low * (l - t[0]), np.interp(l, t, table))


tt, wt = gl(2000, 0, 1)
Theta = lambda g: np.exp(-g * g) - 3 * (wt * (1 - tt) ** 2 * np.exp(-g * g / tt ** 2)).sum()
dgTheta = lambda g: (1 - 2 * g * g) * np.exp(-g * g) - 3 * (wt * (1 - tt) ** 2 * (1 - 2 * g * g / tt ** 2) * np.exp(-g * g / tt ** 2)).sum()
r, wr = gl(400, 0, 1)
r3, w3 = r ** 3, 3 * r * r * wr
delta = 1.02 if control else 1.0
worst = 0.0
print("   g   Theta, formula  from G     (g Theta)', formula  from G")
for g in (0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0):
    cone = c1 / c0 * (np.pi / 4) * g * g * (w3 * (1 - r3 ** 2 + 2 * r3 * np.log(r3)) * sG(g * r3)).sum() + delta * 3 * np.pi ** 0.5 * g
    wedge = c1 / c0 * (np.pi / 2) * g * g * (w3 * (1 - r3 + r3 * np.log(r3)) * sG(g * r3)).sum() + delta * 6 * np.pi ** 0.5 * g
    print("%5.2f %12.5f %12.5f %14.5f %14.5f" % (g, Theta(g), cone, dgTheta(g), wedge))
    worst = max(worst, abs(Theta(g) - cone), abs(dgTheta(g) - wedge))
print("largest difference %.5f, tolerance 0.005" % worst)
if control:
    good = worst > 0.1
    print("RESULT crease control: the changed weight is detected, as it must be" if good else "control NOT detected")
    sys.exit(0 if good else 1)
print("RESULT crease the two formulas agree with the definition" if worst < 5e-3 else "FAILED")
sys.exit(0 if worst < 5e-3 else 1)
