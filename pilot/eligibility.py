"""Fixed eligibility and numerical checks for the prospective FlyVis measurements."""
import numpy as np

from endpoint_thresholds import threshold_cmp

MAX_CONTROL_ACTIVITY = 100.0
MIN_CONTROL_FRACTION = 0.10
MAX_PRIMARY_HZ = 12.0
RELATIVE_SPECTRAL_POWER = 1e-10


def numerical_screen(control_traces):
    """Screen raw subtype means from gray and constant-grating trials before scoring gains."""
    traces = np.asarray(control_traces, dtype=float)
    if traces.size == 0:
        raise ValueError("missing control traces")
    if not np.isfinite(traces).all():
        return False, "nonfinite control trace"
    if np.max(np.abs(traces)) > MAX_CONTROL_ACTIVITY:
        return False, "absolute control activity exceeds limit"
    return True, "passed"


def eligible_control(oriented_phase_controls, peak):
    """A setting enters the primary comparison only if every phase has a strong control."""
    values = np.asarray(oriented_phase_controls, dtype=float)
    if values.size == 0:
        raise ValueError("missing phase controls")
    return bool(np.isfinite(peak) and peak > 0 and np.all(np.isfinite(values))
                and all(threshold_cmp(float(v)/peak, MIN_CONTROL_FRACTION) >= 0 for v in values.flat))


def in_primary_band(carrier_hz, gain, display_hz):
    """Use physical discrete-time frequencies, folded at the actual display rate."""
    gain = np.asarray(gain, dtype=float)
    if gain.ndim != 1 or len(gain) == 0 or not np.isfinite(gain).all():
        raise ValueError("invalid gain")
    if not np.isfinite(carrier_hz) or not np.isfinite(display_hz) or display_hz <= 0:
        raise ValueError("invalid frequency")
    power = np.abs(np.fft.fft(gain)) ** 2
    if power.max() == 0:
        return False
    material = power > RELATIVE_SPECTRAL_POWER * power.max()
    frequencies = carrier_hz + np.fft.fftfreq(len(gain), d=1 / display_hz)
    folded = (frequencies + display_hz / 2) % display_hz - display_hz / 2
    return bool(abs(carrier_hz) <= MAX_PRIMARY_HZ and
                np.all(np.abs(folded[material]) <= MAX_PRIMARY_HZ + 1e-10))
