#!/usr/bin/env python3
"""Verify gain transfer and delay-weight phase boundaries using rational arithmetic.

The ratio is r4/r3. Weight h multiplies the fourth-delay branch, and the
third-delay weight is fixed to one. All scene scores use their own constant
control at the same h. The manuscript proves the all-period claims; this
script checks the certificates, envelopes and explicit finite witnesses.
Run: python3 verify_transfer.py
"""
from fractions import Fraction as F
from itertools import product
import json

LOW = F(1, 8)
MU = F(11, 32)
L = 2 * LOW * MU - LOW**2
U = (1 + LOW) * MU - LOW
TARGET = L / MU**2


def require(condition, message):
    if not condition:
        raise ArithmeticError(message)


def correlations(gain):
    period = len(gain)
    require(sum(gain) == period * MU, "Unexpected mean gain")
    require(all(LOW <= v <= 1 for v in gain), "Gain outside positive domain")
    return tuple(sum(v * gain[(t-lag) % period] for t, v in enumerate(gain)) / period
                 for lag in (3, 4))


def scores(h, r3, r4):
    return ((21*r3 - 8*h*r4) / ((21-8*h) * MU**2),
            (-15*r3 + 28*h*r4) / ((-15+28*h) * MU**2))


def high_frames(period, indices):
    return tuple(F(1) if i in indices else LOW for i in range(period))


def check_envelopes():
    # The nonnegative adjacent products and the variance identity imply
    # L <= r_lag <= mean(g^2) <= U for every period. Check the expanded
    # pointwise identities on an inclusive rational grid.
    grid = [F(k, 64) for k in range(8, 65)]
    for x, y in product(grid, repeat=2):
        require(x*y - LOW*(x+y) + LOW**2 == (x-LOW)*(y-LOW) >= 0,
                "Lower product envelope")
        require((x*x+y*y)/2-x*y == (x-y)**2/2 >= 0, "Autocorrelation envelope")
        require((1+LOW)*x-LOW-x*x == (x-LOW)*(1-x) >= 0, "Second moment envelope")
    require((L, U, TARGET) == (F(9,128), F(67,256), F(72,121)), "Constants")
    return len(grid)**2


def check_weight_certificate(h):
    d_a, d_b = 21-8*h, 28*h-15
    w_a, w_b = 15*d_a/(468*h), 21*d_b/(468*h)
    require(w_a > 0 and w_b > 0 and w_a+w_b == 1, "Convex weights")
    require(w_a*21/d_a - w_b*15/d_b == 0, "Third-delay cancellation")
    require(-w_a*8*h/d_a + w_b*28*h/d_b == 1, "Fourth-delay coefficient")
    require(scores(h, L, L) == (TARGET, TARGET), "Attaining schedule")


def main():
    grid_count = check_envelopes()
    pair_a = correlations(high_frames(8, {0, 4}))
    pair_b = correlations(high_frames(8, {0, 3}))
    pair_star = correlations(high_frames(8, {0, 1}))
    require(pair_a == (L, U) and pair_star == (L, L), "Eight-frame correlations")
    q_b = pair_b[1]/pair_b[0]
    require(q_b == F(36, 85), "Ratio for the individual B witness")

    # q is bounded by [L/U, U/L]. A reverses iff h*q > 21/8,
    # and B reverses iff h*q < 15/28 when both controls are positive.
    h_min = F(21, 8) / (U/L)
    h_fixed_max = F(15, 28) / q_b
    h_all_max = F(15, 28) / (L/U)
    require((h_min, h_fixed_max, h_all_max) == (F(189,268), F(425,336), F(335,168)),
            "Phase boundaries")
    require(scores(h_min, *pair_a)[0] == 0 and scores(h_fixed_max, *pair_b)[1] == 0,
            "Strict endpoint for fixed schedules")
    require(scores(h_all_max, U, L)[1] == 0, "Strict endpoint for the limiting ratio")
    for h in [F(15,28)+F(1,1000), h_min, F(1), h_fixed_max, F(3,2),
              h_all_max, F(21,8)-F(1,1000)]:
        check_weight_certificate(h)

    # One cluster of 3N high pulses at spacing three, followed by a gap:
    # 3N-1 ordered high/high matches at lag 3 and none at lag 4.
    for n in range(1, 33):
        r3, r4 = correlations(high_frames(12*n, {3*i for i in range(3*n)}))
        require(r3 == U-(1-LOW)**2/(12*n) and r4 == L, "Long-period construction")
    h = F(3,2)
    long_scores = scores(h, *correlations(high_frames(12, {0,3,6})))
    require(scores(h, *pair_b)[1] > 0 and long_scores[1] == -F(16,3267),
            "Period-12 witness at h=3/2")

    print(json.dumps({
        "status": "PASS",
        "positive_envelope_grid_pairs": grid_count,
        "clean_correct_open_interval": ["15/28", "21/8"],
        "fixed_witness_open_interval": [str(h_min), str(h_fixed_max)],
        "some_individual_witness_open_interval": [str(h_min), str(h_all_max)],
        "infimum_ratio_r4_over_r3": str(L/U),
        "maximum_ratio_r4_over_r3": str(U/L),
        "common_minimax": str(TARGET),
        "period12_B_score_h_3_over_2": str(long_scores[1]),
        "long_periods_checked": [12*n for n in range(1,33)]
    }, indent=2))


if __name__ == "__main__":
    main()
