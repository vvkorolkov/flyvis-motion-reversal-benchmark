"""B2 fixed panel on FlyVis 000 at 50 Hz. Run on the public FlyVis installation."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from eligibility import eligible_control, in_primary_band, RELATIVE_SPECTRAL_POWER
from journal_engine import CELLS, PHASES, MU, SHA, FullNetwork, odd_measurement, grating
from measure_clocks import FREQ_A, FREQ_B
from run_pilot import panel


def trial_set():
    gains = panel()
    specs = []
    for freq in (FREQ_A, FREQ_B, 12.0):
        for name, gain in gains.items():
            if name != "constant":
                window = math.ceil(272 / len(gain)) * len(gain)
                specs.append(("deposited", name, freq, window, 0, None, gain))
    for freq in (3., 5., 7.):
        for theta in (1, 2, 4):
            frames = np.arange(50 // math.gcd(50, theta))
            for depth in (7/64, 7/32):
                gain = MU + depth * np.cos(2*np.pi*theta*frames/50)
                name = f"cosine_{theta}Hz_depth_{depth:g}"
                specs.append(("inband", name, freq, 300, theta, depth, gain))
    return specs


def tuning(clock, dt):
    rows = [r for r in clock["rows"] if r["kind"] == "tuning" and r["dt_ms"] == dt
            and r["mode"] == "50-native"]
    rows.sort(key=lambda r: r["frequency_hz"])
    freq = np.array([r["frequency_hz"] for r in rows])
    phase = np.array([r["D_phase"] for r in rows])
    if len(freq) < 20 or len(set(freq)) != len(freq) or freq[0] != 0 or freq[-1] != 25:
        raise ValueError("Incomplete tuning grid")
    avg = phase.mean(axis=1)
    peak = float(avg.max())
    phase_peaks = phase.max(axis=0).tolist()
    # The odd direction-selective response vanishes at DC and display Nyquist.
    avg[[0, -1]] = 0
    return freq, avg, peak, phase_peaks


def predict(freq, gain, grid, response):
    power = abs(np.fft.fft(gain) / (len(gain) * MU))**2
    if not np.isclose(power.sum(), np.mean((gain / MU)**2), rtol=1e-12):
        raise ArithmeticError("Parseval normalization")
    lines = (freq + np.fft.fftfreq(len(gain), d=1/50) + 25) % 50 - 25
    signed = np.sign(lines) * np.interp(abs(lines), grid, response)
    return float(np.dot(power, signed)), lines[power > RELATIVE_SPECTRAL_POWER*power.max()].tolist()


def measurements(engine, dt, specs, clock):
    archive = {(r["name"],r["frequency_hz"],r["scored_reference_frames"]):r
               for r in clock["rows"] if r["mode"] == "50-native" and r["dt_ms"] == dt
               and r["kind"] == "panel"}
    needed = {}
    for _, name, freq, window, _, _, gain in specs:
        needed[(name,freq,window)] = gain
        needed[("constant",freq,window)] = np.array([MU])
    rows = {k:archive[k] for k in needed if k in archive}
    pending = [k for k in needed if k not in rows]
    for start in range(0,len(pending),6):
        batch = pending[start:start+6]
        window = max(k[2] for k in batch)
        movies = np.stack([grating(engine.cols, freq, needed[(name,freq,scored)], phase, direction,
                                    scored=window) for name,freq,scored in batch
                           for phase in PHASES for direction in (1,-1)])
        traces = engine.run(movies, dt=dt/1000)
        for key, trial in zip(batch, np.split(traces,len(batch))):
            d, cells = odd_measurement(trial[:, :key[2]])
            rows[key] = dict(D=float(d.mean()),D_phase=d.tolist(),mean_cell_activity=cells.tolist(),
                             source="B2 acquisition")
        print(f"{dt} ms: {min(start+6,len(pending))}/{len(pending)} new conditions", flush=True)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--clocks", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    clock = json.loads(args.clocks.read_text())
    if clock["checkpoint_sha256"] != SHA or tuple(clock["phases_turns"]) != PHASES:
        raise ValueError("Unexpected B1 source")
    engine = FullNetwork(threads=args.threads)
    specs = trial_set()
    result = []
    for dt in (20, 10):
        measured = measurements(engine, dt, specs, clock)
        grid, response, peak, phase_peaks = tuning(clock, dt)
        for group, name, freq, window, theta, depth, gain in specs:
            row = measured[(name,freq,window)]
            control = measured[("constant",freq,window)]
            d, d0 = np.array(row["D_phase"]), np.array(control["D_phase"])
            if min(d0) <= 0 or not np.isclose(gain.mean(),MU):
                raise ValueError("Control orientation or waveform mean")
            pred, lines = predict(freq, gain, grid, response)
            t0 = float(response[list(grid).index(freq)])
            strong = eligible_control(d0, peak)
            band = in_primary_band(freq,gain,50)
            result.append(dict(dt_ms=dt, group=group, name=name, frequency_hz=freq, theta_hz=theta,
                               depth=depth, gain_values=gain.tolist(), D=row["D"], D_phase=d.tolist(),
                               mean_cell_activity=row["mean_cell_activity"], D_constant=control["D"],
                               D_constant_phase=d0.tolist(), control_mean_cell_activity=control["mean_cell_activity"],
                               source=row["source"], control_source=control["source"],
                               scored_reference_frames=window, predicted_raw=pred, predicted_ratio=pred/t0,
                               observed_ratio=float(np.mean(d/d0)), phase_scores=(d/d0).tolist(),
                               sign_match_both_phases=bool(np.all(d*pred>0)),
                               material_sidebands_hz=lines, in_band=band, strong_control=strong,
                               eligible=strong and band, tuning_peak=peak, tuning_phase_peaks=phase_peaks,
                               tuning_at_carrier=t0))
    resources = ("measure_spectral_panel.py","measure_clocks.py","journal_engine.py","run_pilot.py","eligibility.py")
    folder = Path(__file__).parent
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    out = dict(model="flow/0000/000", checkpoint_sha256=SHA, display_hz=50, phases_turns=PHASES,
               direction_order=[1,-1], cell_order=CELLS, gray_s=1., adaptation_frames=136,
               tuning_source=args.clocks.name, tuning_source_sha256=digest(args.clocks),
               source_sha256={s:digest(folder/s) for s in resources}, rows=result)
    with args.output.open("x") as fp:
        fp.write(json.dumps(out, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
