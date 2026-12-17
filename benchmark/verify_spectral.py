#!/usr/bin/env python3
"""Exact finite certificates for the period-seven/eight contrast-energy comparison.

Run with Python 3.10 or later. Checks use fractions and exact quadratic radicals.
Decimal displays are illustrative only. The analytic link to real gains is
Parseval's identity on each finite cyclic group. No input files are required.
"""
import json
import math
from dataclasses import dataclass
from fractions import Fraction as F


def require(claim, label):
    if not claim:
        raise ArithmeticError(label)


def score_coefficients():
    mean = F(11, 32)
    mean_square = F(67, 256)
    variance = mean_square - mean**2
    control = 13 * mean**2
    return mean, variance, ((21 / control, -8 / control),
                            (-15 / control, 28 / control))


def eight_point_certificate(mean, variance, score_coeffs):
    """All real eight-periodic gains with this mean and at most this energy."""
    lambdas = (F(211, 288), F(77, 288))
    require(sum(lambdas) == 1 and min(lambdas) > 0, "convex weights")
    for lag_index, coefficient in enumerate((F(7, 8), F(1, 8))):
        combined = sum(lambdas[s] * score_coeffs[s][lag_index] for s in (0, 1))
        require(combined == coefficient / mean**2, "lag coefficient identity")

    # Values of 8 times the spectral symbol at j=0,...,4. Values at 5,6,7
    # are those at 3,2,1 by cosine symmetry. Each pair means a + b*sqrt(2).
    # The symbol is (7*cos(3*theta) + cos(4*theta))/8, theta=2*pi*j/8.
    values = [(8, 0), (-1, F(-7, 2)), (1, 0), (-1, F(7, 2)), (-6, 0)]
    for a, b in values:
        offset = a + 6
        require(offset >= 0, "rational part of symbol minus floor")
        if b < 0:
            require(offset**2 >= 2 * b**2, "negative radical comparison")
    require(values[4] == (-6, 0), "spectral minimum occurs at pi")
    floor = F(-6, 8)
    lower = (mean**2 + floor * variance) / mean**2
    require(lower == F(43, 484) and lower > 0, "matched-energy lower bound")
    return {
        "period": 8, "mean_square_cap": str(mean**2 + variance),
        "weights_S_A_S_B": [str(x) for x in lambdas],
        "minimum_spectral_symbol": str(floor),
        "maximum_of_scores_lower_bound": str(lower),
        "lower_bound_decimal": float(lower),
        "claim": "All real period-eight schedules subject to the mean and energy bounds.",
    }


@dataclass(frozen=True)
class Quadratic:
    """Exact a + b sqrt(2). Coefficients are rational throughout."""
    a: F
    b: F = F(0)

    def __add__(self, other):
        return Quadratic(self.a + other.a, self.b + other.b)

    def __sub__(self, other):
        return Quadratic(self.a - other.a, self.b - other.b)

    def __mul__(self, other):
        return Quadratic(self.a*other.a + 2*self.b*other.b,
                         self.a*other.b + self.b*other.a)

    def nonnegative(self):
        if self.b == 0:
            return self.a >= 0
        if self.a >= 0 and self.b > 0:
            return True
        if self.a < 0 and self.b < 0:
            return False
        # Opposite signs: compare absolute values by rational squaring.
        difference = self.a**2 - 2*self.b**2
        return difference >= 0 if self.a >= 0 else difference <= 0


def sharp_eight_point_certificate(mean, variance, score_coeffs):
    """Check matching dual and primal bounds and the pointwise amplitude cap."""
    one = Quadratic(1)
    zero = Quadratic(0)
    v = Quadratic(variance)
    weight = Quadratic(F(411, 612), F(26, 612))
    share = Quadratic(F(5, 17), F(-2, 17))
    target = Quadratic(F(1028, 2057), F(-588, 2057))
    for p in (weight, share):
        require(p.nonnegative() and (one-p).nonnegative(), "probability bound")

    # Each entry gives (cos(3 theta), cos(4 theta)) with theta=2*pi*j/8.
    # DC is fixed by the mean; combine conjugate DFT bins for j=1,2,3.
    cosines = [(Quadratic(0, F(-1, 2)), Quadratic(-1)),
               (zero, one), (Quadratic(0, F(1, 2)), Quadratic(-1)),
               (Quadratic(-1), one)]
    slopes = []
    for c3, c4 in score_coeffs:
        require((c3+c4)*mean**2 == 1, "clean control")
        slopes.append([Quadratic(c3)*x + Quadratic(c4)*y for x,y in cosines])
    # Dual: every unit of non-DC variance costs at least the smallest
    # weighted slope. The minimizing allocation may use the full budget.
    mixed = [weight*a + (one-weight)*b for a,b in zip(*slopes)]
    floor = mixed[0]
    require(floor == mixed[3] and floor != zero and (zero-floor).nonnegative(),
            "active slopes and sign")
    require(all((s-floor).nonnegative() for s in mixed), "global spectral floor")
    require(one + v*floor == target, "dual score bound")

    # Primal: cos(pi*t/4) has variance 1/2 and (-1)^t has variance 1.
    # Put fraction share of the budget at pi, and the rest at pi/4.
    for s in slopes:
        require(one + v*((one-share)*s[0] + share*s[3]) == target,
                "primal reaches the bound on each scene")
    amp1_sq = Quadratic(2)*v*(one-share)
    amp4_sq = v*share
    # sqrt(amp1_sq)+sqrt(amp4_sq) <= 1-mean. Both radicands
    # are nonnegative, so squaring twice after the sign check is exact.
    margin = Quadratic((1-mean)**2) - amp1_sq - amp4_sq
    require(margin.nonnegative() and
            (margin*margin - Quadratic(4)*amp1_sq*amp4_sq).nonnegative(),
            "pointwise bound |gain| <= 1 for the attaining signal")
    return {
        "period": 8, "mean_square_cap": str(mean**2 + variance),
        "maximum_of_scores_sharp_minimax": "(1028-588*sqrt(2))/2057",
        "minimax_decimal": float(target.a) + float(target.b)*math.sqrt(2),
        "dual_weight_S_A": "(411+26*sqrt(2))/612",
        "variance_share_at_pi": "(5-2*sqrt(2))/17",
        "gain": "mean+sqrt(2*V*(1-share))*cos(pi*t/4)+sqrt(V*share)*(-1)^t",
        "claim": "Sharp even with the pointwise bound |gain[t]| <= 1.",
    }


def seven_point_witness(mean, variance, score_coeffs):
    """g[t]=mean+amplitude*cos(2*pi*t/7) at exactly matched mean square."""
    amplitude_sq = 2 * variance
    require(amplitude_sq == F(49 * 6, 32**2), "amplitude squared")
    # With |cos|<=1, this proves |g[t]|<=1, even at the largest value.
    require(0 < amplitude_sq < (1 - mean)**2, "amplitude bound")
    for c3, c4 in score_coeffs:
        require(c3 + c4 == 1/mean**2, "when r3=r4 both scores equal r3/mean^2")
    # The seven equally spaced cosine samples have mean zero and mean square
    # 1/2 (orthogonality on Z/7Z). The lag-3 and lag-4 cosines are both
    # -cos(pi/7). Since pi/7 < pi/6, cos(pi/7)>sqrt(3)/2.
    threshold = mean**2 / variance
    require(threshold == F(121, 147) and threshold > 0, "correlation sign threshold")
    require(threshold**2 < F(3, 4), "cos(pi/7) exceeds sign threshold")
    # The gain itself takes a negative value at t=3; positive at t=0.
    require(amplitude_sq * F(3, 4) > mean**2, "negative third frame")
    score = 1 - float(variance / mean**2) * math.cos(math.pi / 7)
    return {
        "period": 7, "mean_square": str(mean**2 + variance),
        "gain": "(11 + 7*sqrt(6)*cos(2*pi*t/7))/32",
        "r3_equals_r4": "(121 - 147*cos(pi/7))/1024",
        "S_A_equals_S_B": "1 - (147/121)*cos(pi/7)",
        "common_score_decimal": score,
        "claim": "This bounded signed schedule reverses both scores at exactly matched energy.",
    }


def main():
    mean, variance, coeffs = score_coefficients()
    eight = eight_point_certificate(mean, variance, coeffs)
    sharp_eight = sharp_eight_point_certificate(mean, variance, coeffs)
    seven = seven_point_witness(mean, variance, coeffs)
    print(json.dumps({"status": "passed", "mean": str(mean),
                      "period_eight_certificate": eight,
                      "period_eight_sharp_minimax": sharp_eight,
                      "period_seven_witness": seven}, indent=2))


if __name__ == "__main__":
    main()
