"""Exact checks (rational arithmetic) of the exponents, units and algebraic identities used in the paper.

usage: python3 exact.py            all identities must hold
       python3 exact.py wrong      control: changed exponents and one wrong sign; these must fail
"""
import random
import sys
from fractions import Fraction as Q

wrong = sys.argv[1:] == ['wrong']
bad = 0


def chk(text, a, b):
    global bad
    bad += a != b
    print('%-5s %s: %s' % ('ok' if a == b else 'FAILS', text, a))


m = Q(3, 14)                                                     # exponent of the mean at cusps
op, up, low = Q(5, 2), Q(2), Q(5, 2)                             # variance: sigma^op/rho; between sigma^low/rho^2 and sigma^up/rho
if wrong:
    op, up, low = Q(3), Q(9, 4), Q(3)
chk('d\'Alembertian at a cusp: sigma^x << rho with x', op - 2 * m, Q(29, 14))
chk('action at cusps, sufficient: sigma^x << rho with x', up - 2 * m, Q(11, 7))
chk('action at cusps, necessary: sigma^x << rho with x', (low - 2 * m) / 2, Q(29, 28))
chk('no smearing: exponent of the scatter', (low - 2) / 2, Q(1, 4))
chk('no smearing: scatter / mean = rho^x with x', (low - 2) / 2 - m, Q(1, 28))
chk('averages over rho^x sprinklings, necessary x', low - 2 - 2 * m, Q(1, 14))
chk('averages over rho^x sprinklings, sufficient x', up - 1 - 2 * m, Q(4, 7))
# units: sigma and rho are length^(-4); phi has no unit
chk('unit of sigma^(5/2)/rho times length^2 (variance of the d\'Alembertian)', -4 * op + 4 + 2, Q(-4))
chk('unit of sigma^(5/2)/rho^2 times length^6 (variance of the action)', -4 * low + 8 + 6, Q(4))
chk('unit of sigma^2/rho times length^8 (variance of the action)', -4 * up + 4 + 8, Q(4))
# lengths: with rho = l^(-4), sigma = lk^(-4) and size 1, sigma^x << rho means lk >> l^(1/x)
chk('lk >> l^x L^(1-x), d\'Alembertian without cusps', 1 / op, Q(2, 5))
chk('lk >> l^x L^(1-x), d\'Alembertian at a cusp', 1 / (op - 2 * m), Q(14, 29))
chk('lk >> l^x L^(1-x), action at cusps', 1 / (up - 2 * m), Q(7, 11))
# the identities for signed squared distances in flat space; signature (-,+,+,+)
random.seed(5)


def R():
    return Q(random.randint(-9, 9), random.randint(1, 9))


def dot(p, q):
    return sum(x * y for x, y in zip(p, q))


def sq(X):
    return -X[0] ** 2 + dot(X[1:], X[1:])


def minus(p, q):
    return [x - y for x, y in zip(p, q)]


ok = [True] * 3
s = -1 if wrong else 1
for _ in range(300):
    a, l, b = abs(R()) + 1, abs(R()) + 1, abs(R()) + 1
    k, kd, kp = [[R() for _ in range(3)] for _ in range(3)]
    e, h, ep = 1 - dot(k, k), dot(kd, kd) - 1, 1 - dot(kp, kp)
    A2, B2, D2 = (dot(minus(p, q), minus(p, q)) for p, q in ((k, kd), (kp, kd), (k, kp)))
    y, v, x = [-a] + [-a * c for c in k], [-l] + [-l * c for c in kd], [b] + [b * c for c in kp]
    ok[0] &= sq(minus(y, v)) == -(a - s * l) * (a * e + l * h) + a * l * A2
    ok[1] &= sq(minus(x, v)) == (b + s * l) * (l * h - b * ep) - b * l * B2
    ok[2] &= -sq(minus(x, y)) == a * a * e + b * b * ep + s * a * b * (e + ep + D2)
for t, o in zip(('distance of y and v', 'distance of x and v', 'distance of y and x'), ok):
    chk('identity for the ' + t, o, True)
if wrong:
    print('RESULT exact control: the changed identities fail, as they must' if bad == 16 else 'RESULT exact control FAILED')
    sys.exit(0 if bad == 16 else 1)
print('RESULT exact all identities hold' if not bad else 'RESULT exact FAILED')
sys.exit(0 if not bad else 1)
