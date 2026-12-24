"""Scatter of the causal set action over random sprinklings, in flat space and in a region with focused light, d = 4.

K is a causal interval, scaled to volume 1. A sprinkling is a Poisson process in K; its density rho is the mean number
of points. Four layers, coefficients 1, -9, 16, -8. The program prints mean and variance of
  A = (4/sqrt 6) rho^(-1/2) [ N - N1 + 9 N2 - 16 N3 + 8 N4 ],   N1..N4 = pairs with 0..3 points between,
and of the action smeared with sigma = rho/4.
  flat : the interval between two points of Minkowski space
  lens : the metric 2 du dv + delta(u) h(z) du^2 + dz^2 + dw^2 with h = -3 z^2 + 2 z^4 (a thin lens at u = 0 that focuses
         light in the direction z; it is not a vacuum spacetime). The interval between p (u = -0.65) and q (u = 1.15)
         contains pairs of points that are conjugate with a simple cusp.
Everything is floating point and random sampling; nothing is proved here. Intervals are counted with a matrix product.
The program scatter.py counts them in another way.

usage: python3 mc.py flat|lens RHO SAMPLES SEED     one row of numbers
       python3 mc.py check                          short test of the lens code with the lens switched off
       python3 mc.py control                        the same test with the lens on; it must fail
"""
import math
import sys
import numpy as np

B = [1.0, -9.0, 16.0, -8.0]
A0 = 4 / math.sqrt(6)
Z = np.linspace(-1.6, 1.6, 129)                    # grid for the point of passage through the lens
PROFILE = 0.5 * (-3 * Z ** 2 + 2 * Z ** 4)
UP, UQ, VP = -0.65, 1.15, 0.22                     # p = (UP, VP, 0, 0), q = (UQ, 0, 0, 0) in the coordinates u, v, z, w
BOX = np.array([[UP, UQ], [-0.9, 1.1], [-1.3, 1.3], [-0.75, 0.75]])


def flat(n, g):
    """order relation of n uniform points in the flat interval, by rejection from a box"""
    T = (24 / math.pi) ** 0.25
    out = np.empty((0, 4))
    while len(out) < n:
        p = g.random((4 * n + 100, 4))
        p = np.c_[p[:, 0] * T, (p[:, 1:] - 0.5) * T]
        r = np.sqrt((p[:, 1:] ** 2).sum(1))
        out = np.r_[out, p[r < np.minimum(p[:, 0], T - p[:, 0])]]
    p = out[:n]
    p = p[np.argsort(p[:, 0])]
    d2 = ((p[:, None, 1:] - p[None, :, 1:]) ** 2).sum(2)
    dt = p[None, :, 0] - p[:, None, 0]
    return ((dt > 0) & (dt * dt > d2)).astype(np.float32)


def through(a, za, b, zb, h):
    """minimum over the point z of passage of (z-za)^2/2a + (z-zb)^2/2b + h(z)/2: grid, then a parabola"""
    out = np.empty(len(a), np.float32)
    for i in range(0, len(a), 30000):
        s = slice(i, i + 30000)
        e = ((Z - za[s, None]) ** 2 / (2 * a[s, None]) + (Z - zb[s, None]) ** 2 / (2 * b[s, None]) + h).astype(np.float32)
        k = np.clip(e.argmin(1), 1, len(Z) - 2)
        r = np.arange(len(k))
        lo, mi, hi = e[r, k - 1], e[r, k], e[r, k + 1]
        out[s] = mi - (hi - lo) ** 2 / (8 * np.maximum(lo + hi - 2 * mi, 1e-9))
    return out


def slack(P, Q, h):
    """v1 - v2 - (least v that light needs from P to Q); P is in the past of Q if this is >= 0 (for u1 < u2)"""
    (u1, v1, z1, w1), (u2, v2, z2, w2) = P, Q
    r = np.full(len(u1), -1.0, np.float32)
    du = u2 - u1
    same, ok = (u1 > 0) | (u2 < 0), du > 1e-12
    s = same & ok
    r[s] = (v1 - v2)[s] - ((z1 - z2)[s] ** 2 + (w1 - w2)[s] ** 2) / (2 * du[s])
    c = ~same & ok
    r[c] = (v1 - v2)[c] - (w1 - w2)[c] ** 2 / (2 * du[c]) - through(-u1[c], z1[c], u2[c], z2[c], h)
    return r


def lens_points(n, g, h):
    """at least n uniform points of the interval between p and q, and its volume with the relative error"""
    out, tried = np.empty((0, 4)), 0
    while len(out) < n:
        p = BOX[:, 0] + g.random((400000, 4)) * (BOX[:, 1] - BOX[:, 0])
        tried += len(p)
        for past in (True, False):
            o = np.ones(len(p))
            end = (UP * o, VP * o, 0 * o, 0 * o) if past else (UQ * o, 0 * o, 0 * o, 0 * o)
            p = p[(slack(end, p.T, h) if past else slack(p.T, end, h)) >= 0]
        out = np.r_[out, p]
    return out, len(out) / tried * np.prod(BOX[:, 1] - BOX[:, 0]), len(out) ** -0.5


def lens(n, g, pool, h):
    p = pool[g.choice(len(pool), n, replace=False)]
    p = p[np.argsort(p[:, 0])]
    i, j = np.triu_indices(n, 1)
    C = np.zeros((n, n), np.float32)
    C[i, j] = slack(p[i].T, p[j].T, h) > 0
    return C


def smeared(n, eps):
    """sum_j b_j binom(n,j) eps^j (1-eps)^(n-j)"""
    return sum(B[j] * np.array([math.comb(int(k), j) for k in n]) * eps ** j * (1 - eps) ** np.maximum(n - j, 0) for j in range(4))


def row(kind, rho, samples, seed):
    g = np.random.default_rng(seed)
    if kind == 'lens':
        pool, vol, err = lens_points(max(20000, int(12 * rho)), g, PROFILE)
        print('lens: volume of K before scaling %.5f (relative error %.3f), %d points' % (vol, err, len(pool)), flush=True)
    act, act4, eps = [], [], 0.25
    for _ in range(samples):
        n = g.poisson(rho)
        C = flat(n, g) if kind == 'flat' else lens(n, g, pool, PROFILE)
        c = np.bincount(np.rint((C @ C)[C > 0]).astype(int), minlength=4).astype(float)
        act.append(A0 * rho ** -0.5 * (n - np.dot(B, c[:4])))
        act4.append(A0 * ((eps * rho) ** 0.5 * n / rho - (eps * rho) ** 1.5 / rho ** 2 * np.dot(smeared(np.arange(len(c)), eps), c)))
    for name, x in (('no smearing', np.array(act)), ('sigma = rho/4', np.array(act4))):
        n, m, v = len(x), x.mean(), x.var(ddof=1)
        dv = math.sqrt(max(((x - m) ** 4).mean() - v * v * (n - 3) / (n - 1), 0) / n)
        print('%s, %-13s rho %g, samples %d: mean %.3f +- %.3f, variance %.4g +- %.2g, share of positive values %.3f' % (kind, name, rho, n, m, math.sqrt(v / n), v, dv, (x > 0).mean()), flush=True)


def check(control):
    """With the lens off, K is a flat interval: volume pi tau^4/24 with tau^2 = 2 (UQ-UP) VP, and rho^2/20 related pairs."""
    h = PROFILE if control else 0 * PROFILE
    g = np.random.default_rng(3)
    pool, vol, err = lens_points(40000, g, h)
    exact = math.pi / 24 * (2 * (UQ - UP) * VP) ** 2
    x = np.array([lens(g.poisson(100), g, pool, h).sum() for _ in range(600)])
    a = abs(vol - exact) < 4 * err * vol
    b = abs(x.mean() - 100 ** 2 / 20) < 4 * x.std() / len(x) ** 0.5
    print('volume %.5f, flat interval %.5f: %s' % (vol, exact, 'agree' if a else 'DIFFER'))
    print('related pairs at rho = 100: %.1f +- %.1f, flat interval 500: %s' % (x.mean(), x.std() / len(x) ** 0.5, 'agree' if b else 'DIFFER'))
    good = a and b
    if control:
        print('RESULT mc control: the lens is seen, as it must be' if not good else 'RESULT mc control FAILED')
        return not good
    print('RESULT mc with the lens off the flat values are reproduced' if good else 'RESULT mc FAILED')
    return good


if __name__ == '__main__':
    if sys.argv[1:2] in (['check'], ['control']):
        sys.exit(0 if check(sys.argv[1] == 'control') else 1)
    if len(sys.argv) != 5 or sys.argv[1] not in ('flat', 'lens'):
        sys.exit(__doc__)
    row(sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
