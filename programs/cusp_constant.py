"""The constant C_f of the cusp term for four layers, from the normal form of a simple cusp pair, without finite parts.

Usage: python3 cusp_constant.py            (test, about a minute)
       python3 cusp_constant.py control    (a kernel with M(1/2) = 0 but M(1) not 0; the test must fail)

No theorem depends on this program.  Let V(tau,A,B) = int (tau - th^4 - A th^2 - B th)_+^(3/2) dth.  By scaling
    int f'(sigma V) V dtau dA dB = E sigma^(-16/7),   E = -(9/7) C_f/c_1 = -(9/49) J M(9/7),
where J = 2.36585 is published in "Light-cone cusps and the continuum limit of the causal set d'Alembertian in four
dimensions", version 1.3 (three other methods).  With (A,B) = lam^2 (-cos phi), lam^3 sin phi, x = lam sigma^(1/7), s = x^7,
    E = int_0^inf x^15 K(x^7) dx,   K(s) = integral over phi and tau of f'(s V) V on lam = 1.

The tolerance is fixed by a rule, before any comparison with the published number:
    tolerance = |upper tail| + |change when every second value of x is dropped| + |change when the number of angles is halved|.
Upper tail: by hand K(s) = k s^-3 (1 + o(1)), because M(1/2) = M(1) = M(3/2) = 0 remove the powers -3/2, -2, -5/2.  So the part
beyond X is k/(5 X^5) with k = s^3 K(s) at s = X^7; it is added, and it is allowed to be wrong by as much as itself.
Lower end: K(s) is a multiple of s^(-11/7) for s -> 0, so the part below x0 is x0^16 K/5; it is added.
The test is void, and counts as failed, if the tolerance is more than one per cent of |E|.
History: a first run with 121 values of x and 2 x 150 angles was void by this rule (tolerance 9.0e-4, difference 4.7e-6).
After it both grids were refined by the factor 2.  The rule was not changed.
"""
import sys
import numpy as np
from math import gamma, pi

control = sys.argv[1:] == ["control"]
b = [1, -6, 4, -8 / 15] if control else [1, -9, 8, -4 / 3]          # f(s) = exp(-s) (b0 + b1 s + b2 s^2 + b3 s^3)
d = [b[1] - b[0], 2 * b[2] - b[1], 3 * b[3] - b[2], -b[3]]
f1 = lambda s: np.exp(-s) * (d[0] + s * (d[1] + s * (d[2] + s * d[3])))
M = lambda z: gamma(z) * (b[0] + b[1] * z + b[2] * z * (z + 1) + b[3] * z * (z + 1) * (z + 2))
target = -9 / 49 * 2.36585 * M(9 / 7)
print("M(1/2), M(1), M(3/2) =", [round(M(z), 12) for z in (0.5, 1.0, 1.5)], "  M(9/7) = %.6f" % M(9 / 7))


def gl(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return (x + 1) / 2, w / 2


# angles: 0 <= phi <= pi (B -> -B is a symmetry).  phi = 0: two equal wells; phi = fold: the second well disappears.
c = np.roots([8, 27, 0, -27])
fold = np.arccos([z.real for z in c if abs(z.imag) < 1e-12 and 0 < z.real < 1][0])


def angles(n):
    y, w = gl(n)
    m, dm = y ** 3 * (4 - 3 * y), 12 * y * y * (1 - y)               # clustered like y^3 at 0 and like (1-y)^2 at the fold
    p1, w1 = fold * m, fold * dm * w
    p2, w2 = fold + (pi - fold) * y * y, (pi - fold) * 2 * y * w
    phi, wt = np.concatenate([p1, p2]), np.concatenate([w1, w2])
    A, B = -np.cos(phi), np.sin(phi)
    return A, B, 2 * wt * (2 * A * A + 3 * B * B)                    # dA dB = lam^4 (2 cos^2 + 3 sin^2) dlam dphi


def heights(a, e):
    """Critical values of th^4 + a th^2 + e th: lowest minimum, second minimum, maximum (inf if they do not exist)."""
    r = np.roots([4, 0, 2 * a, e])
    r = r[abs(r.imag) < 1e-9].real
    v = lambda t: t ** 4 + a * t * t + e * t
    mins, maxs = sorted(v(t) for t in r if 12 * t * t + 2 * a > 0), [v(t) for t in r if 12 * t * t + 2 * a <= 0]
    return mins[0], (mins[1] if len(mins) > 1 else np.inf), (maxs[0] if len(mins) > 1 and maxs else np.inf)


u = np.cos((np.arange(40) + 0.5) * pi / 40)
su = pi / 40 * np.sqrt(1 - u * u)


def volume(tau, a, e):
    n = len(tau)
    C = np.zeros((n, 4, 4))
    C[:, 1, 0] = C[:, 2, 1] = C[:, 3, 2] = 1
    C[:, 0, 3], C[:, 1, 3], C[:, 2, 3] = tau, -e, -a
    z = np.linalg.eigvals(C)
    z = np.sort(np.where(abs(z.imag) < 1e-9 * (1 + abs(z.real)), z.real, np.inf), 1)
    k, out = np.isfinite(z).sum(1), np.zeros(n)
    for i, j, use in ((0, 1, k >= 2), (2, 3, k == 4)):
        if use.any():
            lo, up = z[use, i][:, None], z[use, j][:, None]
            th = (lo + up) / 2 + (up - lo) / 2 * u
            F = np.maximum(tau[use][:, None] - th ** 4 - a[use][:, None] * th * th - e[use][:, None] * th, 0) ** 1.5
            out[use] += (F * su).sum(1) * (up - lo)[:, 0] / 2
    return out


x40, w40 = gl(40)
node, wnode = x40 ** 2 * (3 - 2 * x40), 6 * x40 * (1 - x40) * w40    # clustered at both ends of every panel


def K(s, ang):
    A, B, wt, levels = ang
    T, AA, BB, W = [], [], [], []
    for a, e, m, (v1, v2, v3) in zip(A, B, wt, levels):
        top = v1 + 6 * s ** -0.5 + 6 * s ** (-4 / 7)                  # beyond it f' is below 1e-10 of its maximum
        cuts = [v1] + [v for v in (v2, v3) if v < top] + [top]
        for lo, up in zip(cuts, cuts[1:]):
            T.append(lo + (up - lo) * node)
            W.append(m * (up - lo) * wnode)
            AA.append(np.full(40, a))
            BB.append(np.full(40, e))
    T, W, AA, BB = map(np.concatenate, (T, W, AA, BB))
    V = volume(T, AA, BB)
    return (W * f1(s * V) * V).sum()


x0, X, N = 0.12, 6.0, 241
logx = np.linspace(np.log(x0), np.log(X), N)
result = []
for n in (150, 300):
    A, B, wt = angles(n)
    ang = (A, B, wt, [heights(a, e) for a, e in zip(A, B)])
    Kv = np.array([K(np.exp(7 * l), ang) for l in logx])
    Y = np.exp(16 * logx) * Kv
    k3 = Kv * np.exp(21 * logx)
    full = lambda st: np.trapezoid(Y[::st], logx[::st]) + Y[0] / 5 + k3[-1] / (5 * X ** 5)
    result.append((full(1), full(2), k3))
    print("angles 2 x %3d: E = %.7f, with every second x %.7f, s^3 K at the last five x:" % (n, full(1), full(2)), np.round(k3[-5:], 4))
E, half, k3 = result[1]
tail = k3[-1] / (5 * X ** 5)
tol = abs(tail) + abs(E - half) + abs(E - result[0][0])
print("upper tail %.2e, dropping every second x %.2e, halving the angles %.2e: tolerance %.2e" % (tail, E - half, E - result[0][0], tol))
print("E = %.6f, published %.6f, difference %.2e;  C_f = %.5f, published %.5f"
      % (E, target, E - target, -7 / 9 * 4 / 6 ** 0.5 * E, -7 / 9 * 4 / 6 ** 0.5 * target))
ok = tol < 0.01 * abs(E) and abs(E - target) <= tol
if control:
    good = not ok and abs(E - target) > 0.1 * abs(target)
    print("RESULT cusp_constant control: the test fails, as it must" if good else "control NOT detected")
    sys.exit(0 if good else 1)
print("RESULT cusp_constant the published constant is reproduced within the tolerance" if ok else "FAILED")
sys.exit(0 if ok else 1)
