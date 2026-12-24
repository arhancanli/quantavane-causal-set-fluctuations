"""Scatter of the causal set d'Alembertian and of the causal set action over random sprinklings, flat space, d = 4.

The region K is the causal interval between two points p << q of Minkowski space, scaled to volume 1. A sprinkling is
a Poisson process in K; its density rho is the mean number of points. Four layers, coefficients 1, -9, 16, -8.
  OP    = sum over all points y of b(n(y,q)), n = number of points strictly between y and q. This is the sum in the
          d'Alembertian at the upper end q for the field 1. Its exact mean is 1 - exp(-rho).
  ACT   = (4/sqrt 6) rho^(-1/2) [ N - sum over pairs y < x of b(n(y,x)) ], the action without smearing.
  ACT4  = the same action, smeared with sigma = rho/4.
Everything is floating point and random sampling; nothing is proved here.
Method: exact radial sampling (no rejection), order relation as rows of bits, intervals counted with bitwise operations.
The program mc.py uses rejection sampling and a matrix product instead.

usage: python3 scatter.py                          short test, a few seconds, ends with a RESULT line
       python3 scatter.py control                  the same with -6 in place of -8; the test must fail
       python3 scatter.py run SEED RHO SAMPLES [RHO SAMPLES ...]     table for the given densities
"""
import math
import sys
import numpy as np

B = [1.0, -9.0, 16.0, -8.0]
A0 = 4 / math.sqrt(6)


def sprinkle(n, g):
    """n independent uniform points in the interval of volume 1 (height T, volume pi T^4/24), sorted by time"""
    T = (24 / math.pi) ** 0.25
    s = T / 2 * g.random(n) ** 0.25                      # distance in time from the nearer end: density ~ s^3
    r = s * g.random(n) ** (1 / 3)                       # uniform in the ball of radius s
    e = g.standard_normal((n, 3))
    e /= np.sqrt((e * e).sum(1))[:, None]
    t = np.where(g.random(n) < 0.5, s, T - s)
    k = np.argsort(t)
    return t[k], (r[:, None] * e)[k]


def relation(t, x):
    """boolean matrix C[i, j] = (point i is in the past of point j)"""
    n = len(t)
    C = np.zeros((n, n), bool)
    for a in range(0, n, 512):
        dt = t[None, :] - t[a:a + 512, None]
        d2 = ((x[a:a + 512, None, :] - x[None, :, :]) ** 2).sum(2)
        C[a:a + 512] = (dt > 0) & (dt * dt > d2)
    return C


def words(M):
    """the rows of a boolean matrix as rows of 64-bit words"""
    p = np.packbits(M, axis=1)
    q = np.zeros((p.shape[0], -(-p.shape[1] // 8) * 8), np.uint8)
    q[:, :p.shape[1]] = p
    return np.ascontiguousarray(q).view(np.uint64)


def interval_counts(C):
    """c[n] = number of related pairs with exactly n points strictly between them"""
    i, j = np.nonzero(C)
    up, down = words(C), words(C.T)
    c = np.zeros(C.shape[0] + 1)
    for a in range(0, len(i), 40000):
        m = np.bitwise_count(up[i[a:a + 40000]] & down[j[a:a + 40000]]).sum(1)
        c += np.bincount(m, minlength=len(c))
    return c


def weights(n, eps):
    """sum_j b_j binom(n,j) eps^j (1-eps)^(n-j) for all numbers 0, 1, ..., n-1 of points between"""
    k = np.arange(n, dtype=float)
    w = B[0] * (1 - eps) ** k
    choose = np.ones(n)
    for j in range(1, 4):
        choose = choose * np.maximum(k - j + 1, 0) / j
        w += B[j] * choose * eps ** j * (1 - eps) ** np.maximum(k - j, 0)
    return w


def one(rho, g):
    n = g.poisson(rho)
    C = relation(*sprinkle(n, g))
    layer = np.bincount(C.sum(1), minlength=4)[:4]       # all points are below q, so n(y,q) = points above y
    c = interval_counts(C)
    act = A0 * rho ** -0.5 * (n - np.dot(B, c[:4]))
    eps = 0.25
    act4 = A0 * (math.sqrt(eps * rho) * n / rho - (eps * rho) ** 1.5 / rho ** 2 * np.dot(weights(len(c), eps), c))
    return np.dot(B, layer), act, act4, c.sum()


def summary(x):
    """mean, its error, variance, its error (from the fourth moment)"""
    n, m, v = len(x), x.mean(), x.var(ddof=1)
    return m, math.sqrt(v / n), v, math.sqrt(max(((x - m) ** 4).mean() - v * v * (n - 3) / (n - 1), 0) / n)


def table(rho, samples, g):
    d = np.array([one(rho, g) for _ in range(samples)])
    out = [summary(d[:, k]) for k in range(4)]
    print('rho %6g samples %5d' % (rho, samples), end='')
    for name, (m, dm, v, dv) in zip(('OP  ', 'ACT ', 'ACT4'), out):
        print(' | %s mean %.3f +- %.3f var %.4g +- %.2g' % (name, m, dm, v, dv), end='')
    print(' | ACT > 0: %.3f | var OP/rho^.5 %.1f, var ACT/rho^.5 %.2f' % ((d[:, 1] > 0).mean(), out[0][2] / rho ** .5, out[1][2] / rho ** .5), flush=True)
    return out


def exponent(a, b, ra, rb):
    """local exponent of the variance between two densities, with its error"""
    return math.log(b[2] / a[2]) / math.log(rb / ra), math.hypot(a[3] / a[2], b[3] / b[2]) / math.log(rb / ra)


if __name__ == '__main__':
    arg = sys.argv[1:]
    if arg[:1] == ['run']:
        g = np.random.default_rng(int(arg[1]))
        plan = [(float(arg[k]), int(arg[k + 1])) for k in range(2, len(arg) - 1, 2)]
        res = [table(r, s, g) for r, s in plan]
        for k in range(1, len(plan)):
            for name, q in (('OP', 0), ('ACT', 1), ('ACT4', 2)):
                print('exponent of the variance of %-4s from rho = %g to %g: %.2f +- %.2f' % ((name, plan[k - 1][0], plan[k][0]) + exponent(res[k - 1][q], res[k][q], plan[k - 1][0], plan[k][0])))
        sys.exit(0)
    control = arg[:1] == ['control']
    if control:
        B[3] = -6.0
    g = np.random.default_rng(5)
    good = True
    for rho, s in ((50, 4000), (200, 1500)):
        o, a, a4, pairs = table(rho, s, g)
        tests = {'mean of OP is 1 - exp(-rho)': abs(o[0] - 1 + math.exp(-rho)) < 4 * o[1],
                 'mean number of related pairs is rho^2/20': abs(pairs[0] - rho ** 2 / 20) < 4 * pairs[1]}
        for t, ok in tests.items():
            print('  %-42s %s' % (t, 'yes' if ok else 'NO'))
            good &= ok
    if control:
        print('RESULT scatter control: the changed coefficient is detected, as it must be' if not good else 'RESULT scatter control FAILED')
        sys.exit(0 if not good else 1)
    print('RESULT scatter the exact means are reproduced' if good else 'RESULT scatter FAILED')
    sys.exit(0 if good else 1)
