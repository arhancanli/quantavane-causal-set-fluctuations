"""First-order term of the variance of the smeared causal set action, flat causal interval, four layers (Section 8 of the paper).

h(z) is the mean effect of one added point z, E D_z A = -(sigma^(1/2)/rho) h(z); the first-order term of the variance is
(sigma/rho) int h^2. The program tests the exact formula for h and the asymptotic formula for int h^2 of Theorem 5.
  1. rational arithmetic: the reduction to two dimensions against moments, the determinant formula, the nine rows,
     the special values and the integrals of S;
  2. floating point: h from the closed form against random sampling of the eight-dimensional integral that defines it;
  3. floating point: sigma^(1/2) int h^2 = 16 J log(sigma) + const + o(1).
Nothing is proved here.

usage: python3 first_term.py             ends with a RESULT line; a few seconds
       python3 first_term.py control     one row has a wrong sign; the tests 1 and 3 must fail
"""
import math
import random
import sys
from fractions import Fraction as Q
import numpy as np
from scipy.special import erfc, exp1

control = sys.argv[1:] == ['control']
C1 = 4 / math.sqrt(6)
failed = []


def chk(name, ok, text=''):
    print('%-5s %s %s' % ('ok' if ok else 'FAILS', name, text))
    if not ok:
        failed.append(name)


def rows(u, v):
    """The nine terms (r, p0, p1, p2) with D_n = sum (p0 + p1 n + p2 n^2) r^(n+1)."""
    d, m, f, X, Y, o = u - v, u * v, (1 - u) * (1 - v), u * (1 - v), v * (1 - u), 0 * u
    last = X if control else -X
    return [(o + 1, d, o, o), (m, d, o, o), (f, d, o, o), (1 - v, -m - d, -m, o), (v, f - d, f, o),
            (u, -f - d, -f, o), (1 - u, m - d, m, o), (X, 1 - Y, 1 - d, Y), (Y, X - 1, -1 - d, last)]


# 1. exact part ------------------------------------------------------------------------------------------------
def K(p, q, r):
    """int_0^p int_0^q s (p-s)(q-t)(s+t)^r dt ds"""
    return sum(Q(math.comb(r, j)) * p ** (j + 3) * q ** (r - j + 2) / ((j + 2) * (j + 3) * (r - j + 1) * (r - j + 2))
               for j in range(r + 1))


def T(P, R, r):
    """pi^(-2) int int q(u+v)^r over the causal intervals [0,P], [0,R]; null coordinates (minus, plus)"""
    return (K(P[1], R[1], r) * K(R[0], P[0], r) - K(P[0], R[0], r) * K(R[1], P[1], r)) / (4 * (P[1] * R[0] - P[0] * R[1]))


def moments(P, R, r):
    """the same from the moments of the uniform distribution on a causal interval"""
    a, b, pr = P[0] * P[1], R[0] * R[1], (P[1] * R[0] + P[0] * R[1]) / 2
    al, be = Q(3, 10), Q(-1, 30)                     # mean of u^i u^j = al P^i P^j + be q(P) eta^ij
    mean = [Q(1), a / 6 + b / 6 + pr / 2,
            (a * a + b * b) / 20 + a * b / 18 + 4 * (al ** 2 * pr ** 2 + 2 * al * be * a * b + 4 * be ** 2 * a * b)
            + (a + b) * pr / 5][r]
    return a ** 2 * b ** 2 / 576 * mean


def An(n, x):
    return x - (1 + n * (1 - x)) * x ** (n + 1) - x * (1 - x) ** (n + 1)


def Dn(n, u, v):
    return An(n, u) * An(n, 1 - v) - An(n, v) * An(n, 1 - u)


rnd = random.Random(3)
ok = dict.fromkeys(('reduction to two dimensions, powers 0, 1, 2', 'one-dimensional integrals', 'determinant formula', 'nine rows',
                    'special values of D_n', 'integrals of S'), True)
for _ in range(12):
    P, R = [(Q(rnd.randint(1, 9), 7), Q(rnd.randint(10, 19), 7)) for _ in range(2)]
    if P[1] * R[0] != P[0] * R[1]:
        ok['reduction to two dimensions, powers 0, 1, 2'] &= all(T(P, R, r) == moments(P, R, r) for r in range(3))
    v, u = sorted(rnd.sample([Q(j, 23) for j in range(1, 23)], 2))
    d, m, f = u - v, u * v, (1 - u) * (1 - v)
    for n in range(3, 10):
        c = (n - 2) * (n - 1) * n * (n + 1) * (n + 2)
        ok['one-dimensional integrals'] &= c * K(u, 1 - u, n - 3) == n * An(n, u) - 2 * An(n, 1 - u)
        ok['determinant formula'] &= T((v, u), (1 - v, 1 - u), n - 3) == (n * n - 4) * Dn(n, u, v) / (4 * d * c ** 2)
        s = sum(-r ** (n + 1) * (3 * p0 / Q(n) - 6 * (p0 + p1 + p2) / Q(n - 1) + 3 * (p0 + 2 * p1 + 4 * p2) / Q(n - 2)) / (n + 1)
                for r, p0, p1, p2 in rows(u, v))
        ok['integrals of S'] &= s == -6 * Dn(n, u, v) / ((n + 1) * n * (n - 1) * (n - 2))
    ok['nine rows'] &= all(sum((p0 + p1 * n + p2 * n * n) * r ** (n + 1) for r, p0, p1, p2 in rows(u, v)) == Dn(n, u, v)
                           for n in range(-1, 10))
    ok['special values of D_n'] &= [Dn(n, u, v) for n in (-1, 0, 1, 2, 3)] == [d, 0, 0, 0, 20 * d * m * m * f * f]
for name, val in ok.items():
    chk(name, val, '(exact)')


# 2. closed form against sampling ------------------------------------------------------------------------------
def dh(u, v, L):
    """d h / c_0 for null coordinates 0 < v < u < 1 of z, d = u - v; L = sigma times the volume of the interval"""
    d, m, f = u - v, u * v, (1 - u) * (1 - v)
    s = d * (np.exp(-L * m * m) + np.exp(-L * f * f))
    for r, p0, p1, p2 in rows(u, v):
        x = math.sqrt(L) * r
        e, i1 = np.exp(-x * x), math.sqrt(math.pi) * x * erfc(x)
        i2, i3 = x * x * exp1(np.maximum(x * x, 1e-300)), 2 * x * x * (e - i1)
        s = s - p0 * (e - 3 * i1 + 3 * i2 - i3) + p1 * (e - 3 * i2 + 2 * i3) - p2 * (e + 3 * i2 - 4 * i3)
    return s


def layers(s):
    return np.exp(-s) * (1 - 9 * s + 8 * s ** 2 - 4 / 3 * s ** 3)


def layers1(s):
    return np.exp(-s) * (-10 + 25 * s - 12 * s ** 2 + 4 / 3 * s ** 3)


def interval(g, n, P):
    """uniform points in the causal interval [0,P]: null coordinates and the two transverse ones"""
    t = 0.5 * g.random(n) ** 0.25
    r = t * g.random(n) ** (1 / 3)
    t = np.where(g.random(n) < 0.5, t, 1 - t)
    c, w = 2 * g.random(n) - 1, 2 * math.pi * g.random(n)
    q = r * np.sqrt(1 - c * c) * math.sqrt(P[0] * P[1])
    return P[0] * (t - r * c), P[1] * (t + r * c), q * np.cos(w), q * np.sin(w)


def sampled(u, v, L, n, g):
    """h from its definition, with standard error"""
    m, f = u * v, (1 - u) * (1 - v)
    a, b = interval(g, n, (v, u)), interval(g, n, (1 - v, 1 - u))
    x = [p + q for p, q in zip(a, b)]
    q2 = (x[0] * x[1] - x[2] ** 2 - x[3] ** 2) ** 2
    pa, pb = [(p[0] * p[1] - p[2] ** 2 - p[3] ** 2) ** 2 for p in (a, b)]
    s = -C1 + C1 * L * (m * m * layers(L * pa) + f * f * layers(L * pb)) + C1 * L ** 2 * m * m * f * f * layers1(L * q2)
    return s.mean(), s.std() / math.sqrt(n)


g = np.random.default_rng(11)
for u, v, L in ((0.8, 0.25, 60.0), (0.9, 0.12, 300.0), (0.65, 0.4, 40.0), (0.7, 0.05, 150.0)):
    val, err = sampled(u, v, L, 400000, g)
    ex = -C1 * float(dh(np.float64(u), np.float64(v), L)) / (u - v)
    chk('h at u=%.2f v=%.2f L=%g' % (u, v, L), abs(val - ex) < 5 * err and err < 0.05, 'sampling %.4f +- %.4f, closed form %.4f' % (val, err, ex))

# 3. the integral of h^2 ---------------------------------------------------------------------------------------
GX, GW = np.polynomial.legendre.leggauss(12)


def nodes(lo, hi, step=0.5):
    """[0,lo] and [lo,hi], the second part in logarithmic cells"""
    n = math.ceil(math.log(hi / lo) / step)
    e = np.linspace(math.log(lo), math.log(hi), n + 1)
    half = (e[1] - e[0]) / 2
    t = np.exp(((e[1:] + e[:-1])[:, None] / 2 + half * GX).ravel())
    return np.concatenate([(GX + 1) * lo / 2, t]), np.concatenate([GW * lo / 2, np.tile(GW * half, n) * t])


def int_h2(L):
    t, w = nodes(1e-3 / math.sqrt(L), 0.5)
    tot = 0.0
    for a in (t, 1 - t):
        for b in (t, 1 - t):
            u, v = np.meshgrid(a, b, indexing='ij')
            tot += w @ dh(u, v, L) ** 2 @ w
    return 16 * tot                                   # 12 c_0^2 = 32 for v < u, half of it for the square


gg, wg = nodes(1e-6, 7.0)
Phi = (1 + 16 * gg ** 2) * np.exp(-gg ** 2) - 9 * gg ** 2 * exp1(gg ** 2) - 16 * math.sqrt(math.pi) * gg ** 3 * erfc(gg)
J = 36 * math.sqrt(math.pi) * (2 * (2 - math.sqrt(2)) / 21 - (math.sqrt(2) - math.asinh(1)) / 10)
chk('J', abs(wg @ Phi ** 2 - J) < 1e-8, 'quadrature %.9f, closed form %.9f, 16 J = %.5f' % (wg @ Phi ** 2, J, 16 * J))
prev = slope = None
for L in (1e3, 6.4e3, 1e5, 1e7, 1e9, 1e11):
    val = int_h2(L)
    s = math.sqrt(L) * val
    if prev:
        slope = (s - prev[1]) / math.log(L / prev[0])
    print('      sigma=%.1e  int h^2 = %.5e  sigma^(1/2) int h^2 = %8.4f  minus 16 J log sigma: %9.4f  slope %s'
          % (L, val, s, s - 16 * J * math.log(L), '' if slope is None else '%.5f' % slope))
    prev = (L, s)
chk('slope in log sigma', abs(slope - 16 * J) < 0.003, '%.5f' % slope)

if control:
    good = {'nine rows', 'integrals of S', 'slope in log sigma'} <= set(failed) and 'determinant formula' not in failed
    print('RESULT first_term control: the changed row is detected, as it must be' if good else 'RESULT first_term control FAILED')
    sys.exit(0 if good else 1)
print('RESULT first_term the exact formula and the logarithm are reproduced' if not failed else 'RESULT first_term FAILED: ' + ', '.join(failed))
sys.exit(1 if failed else 0)
