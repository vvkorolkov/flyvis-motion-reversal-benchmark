"""Verify the general two-delay lower bound and an attaining waveform (A1)."""
import json
import math
from fractions import Fraction as F


def weight(angle):
    a, b = math.sin(3 * angle), math.sin(4 * angle)
    if a + b <= 0:
        raise ValueError("Constant control must be positive")
    return a / (a + b)


def check(label, floor, mean, angles):
    if not (0 <= floor <= mean <= (3 + 4*floor)/7 and mean > 0):
        raise ValueError("Seven-frame construction is outside its domain")
    p, q = map(weight, angles)
    if min(p, q) > 1 or max(p, q) < 0:
        raise ValueError("Convex hull misses [0,1]")
    high = (7*mean-4*floor)/3
    gain = [high]*3+[floor]*4
    products = [sum(x*gain[(t-lag)%7] for t, x in enumerate(gain))/7 for lag in (3,4)]
    lower = 2*floor*mean-floor**2
    ratio = lower/mean**2
    if not (floor <= high <= 1 and sum(gain)/7 == mean and products == [lower]*2
            and ratio == 1-(1-floor/mean)**2):
        raise ArithmeticError(label)
    return dict(case=label, floor=str(floor), mean=str(mean), weights=[p,q],
                high=str(high), r3=str(products[0]), r4=str(products[1]),
                minimum=str(ratio), decimal=float(ratio))


def main():
    speeds = (math.acos(2/3), math.acos(-1/3))
    original = (F(1,8), F(11,32))
    cases = [('reference',*original,speeds), ('larger floor',F(1,4),F(7,16),speeds),
             ('smaller floor',F(1,20),F(23,80),speeds), ('zero floor, mean 1/4',F(0),F(1,4),speeds),
             ('zero floor, reference mean',F(0),F(11,32),speeds),
             ('speed pair 2',*original,(0.80,1.95)), ('speed pair 3',*original,(0.88,2.00)),
             ('constant input',F(1,4),F(1,4),speeds),
             ('attainment endpoint',F(1,8),F(1,2),speeds),
             ('both weights inside',*original,(0.20,0.40))]
    print(json.dumps([check(*args) for args in cases],indent=2))


if __name__ == '__main__':
    main()
