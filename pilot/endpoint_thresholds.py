"""Numerical comparison for the pre-C2 amendment, in registered endpoint units."""
import math

EPS = 1e-6
TERMINAL_REASONS = frozenset({
    "nonfinite", "unstable", "unscorable_orientation", "weak_control", "outside_primary_band",
})


def threshold_cmp(value, boundary):
    """Classify a finite number below, inside, or above a closed tolerance band.

    Compare to each end point, allowing four ULPs of the input scale for the
    rounding involved in subtracting two MAEs or fitting a slope. Integer
    denominators, exact stimulus coordinates and raw safety limits are separate.
    """
    if not math.isfinite(value) or not math.isfinite(boundary):
        raise ValueError("threshold comparison requires finite inputs")
    margin = value - boundary
    if abs(margin) <= EPS + 4 * max(math.ulp(value), math.ulp(boundary), math.ulp(EPS)):
        return 0
    return 1 if margin > 0 else -1
