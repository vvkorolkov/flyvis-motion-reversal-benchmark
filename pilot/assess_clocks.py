"""Rebuild the B1 clock tables from the recorded full-network measurements.

From the root: python3 pilot/assess_clocks.py
Inference (with FlyVis): python3 pilot/measure_clocks.py --reference pilot/results --output pilot/results/clock-sensitivity.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from clock_effects import render_effects
from eligibility import MAX_PRIMARY_HZ, MIN_CONTROL_FRACTION, eligible_control, in_primary_band

ROOT = Path(__file__).resolve().parents[1]
NATIVE = "50-native"
TRUE = "100-native"
SHAM = "100-duplicate"
NAME = {"delay_A8": "P8 (0,4)", "delay_B8": "P8 (0,3)", "delay_opt8": "P8 (0,1)",
        "memory_A136": "P136", "memory_B3": "P3", "memory_shared13": "P13"}


def validate(data):
    seen = set()
    for row in data["rows"]:
        key = (row["mode"], row["dt_ms"], row["kind"], row["name"], row["frequency_hz"],
               row["scored_reference_frames"], row["theta_hz"])
        if key in seen:
            raise ValueError(f"Duplicate measurement: {key}")
        seen.add(key)
        cells = np.array(row["mean_cell_activity"])
        if data["cell_order"] != ["T4b", "T5b", "T4a", "T5a"] or cells.shape != (2, 2, 4):
            raise ValueError("Unexpected phase, direction or cell order")
        readout = (cells[:, :, 0] + cells[:, :, 1] - cells[:, :, 2] - cells[:, :, 3]) / 2
        estimate = (readout[:, 0] - readout[:, 1]) / 2
        np.testing.assert_allclose(estimate, row["D_phase"], rtol=0, atol=2e-12)
        np.testing.assert_allclose(estimate.mean(), row["D"], rtol=0, atol=2e-12)


def get(rows, **criteria):
    matches = [row for row in rows if all(row[k] == v for k, v in criteria.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {criteria}, got {len(matches)}")
    return matches[0]


def control_for(rows, row):
    same = {k: row[k] for k in ("mode", "dt_ms", "kind", "frequency_hz",
                                 "scored_reference_frames", "theta_hz")}
    return get(rows, **same, name="constant")


def pair_scores(rows, row):
    c = control_for(rows, row)
    phases = np.asarray(row["D_phase"]) / np.asarray(c["D_phase"])
    np.testing.assert_allclose(phases, row["gain_ratio_phases"], rtol=0, atol=1e-10)
    return c, phases


def fnum(x, digits=2):
    return f"\u0024{x:+.{digits}f}\u0024"


def render(data, original, inband_100, refinement, effects):
    rows = data["rows"]
    validate(data)
    validate({**inband_100, "cell_order": data["cell_order"]})
    validate(refinement)
    if not (data["checkpoint_sha256"] == refinement["checkpoint_sha256"] == inband_100["checkpoint_sha256"]):
        raise ValueError("Clock supplements have different checkpoint hashes")
    native_steps = sorted({r["dt_ms"] for r in rows if r["mode"] == NATIVE}, reverse=True)
    true_steps = sorted({r["dt_ms"] for r in rows if r["mode"] == TRUE}, reverse=True)
    if native_steps != [20, 10, 5] or true_steps != [10, 5]:
        raise ValueError("Incomplete step coverage")
    peaks = {}
    for dt in native_steps:
        tune = [r for r in rows if r["mode"] == NATIVE and r["kind"] == "tuning" and r["dt_ms"] == dt]
        # Require the complete uniform native grid in addition to any exact carrier knots.
        if not set(np.arange(0, 25.5, 0.5)).issubset(r["frequency_hz"] for r in tune):
            raise ValueError("Incomplete tuning sweep")
        if min(get(tune, frequency_hz=2.0)["D_phase"]) <= 0:
            raise ValueError("Low-frequency orientation check failed")
        peaks[dt] = max(tune, key=lambda r: r["D"])
    partial_peaks = {}
    for dt in true_steps:
        subset = [r for r in inband_100["rows"] if r["mode"] == TRUE and r["dt_ms"] == dt
                  and r["kind"] == "tuning"]
        if {r["frequency_hz"] for r in subset} != set(np.arange(0.5, 12.5, 0.5)):
            raise ValueError("Incomplete native 100-Hz in-band tuning sweep")
        if min(get(subset, frequency_hz=2.0)["D_phase"]) <= 0:
            raise ValueError("Native 100-Hz low-frequency orientation check failed")
        partial_peaks[dt] = max(r["D"] for r in subset)
    probes = [(p["carrier_hz"], p["theta_hz"]) for p in data["inband_probes"]]
    clocks = [(NATIVE, dt) for dt in native_steps] + [(TRUE, dt) for dt in true_steps]
    book = [r"\subsection{Display and integration clocks}\label{sec:clockcheck}",
            r"We use the 20-ms update as the primary computer-vision setting because the released flow-task "
            r"configuration samples inputs and sets the training integration interval at 20 ms. "
            r"Lappalainen et al.~\cite{flyvis} integrated responses to circular flashes and moving edges "
            r"at 5~ms. For clustering, they computed central-column responses to naturalistic Sintel clips at 10~ms "
            r"(Methods, Model characterization). In the Model training section they report that steps below 20~ms "
            r"yielded no qualitative improvement in task performance or in the realism of tuning predictions. "
            r"Here we ask whether the sign of the directional response to a gray gap is stable across steps "
            r"(Table~\ref{tab:clock-effects}). "
            r"With the weights fixed, a change of step changes the number of Euler updates per display frame "
            r"and can change which time constants the simulator clips. Holding the physical movie fixed "
            r"isolates these effects from display sampling.",
            effects,
            r"\begin{table}[tbp]\centering\small",
            r"\caption{Sinusoidal contrast probes for checkpoint 000. Each carrier $f$ and modulation frequency $m$ produces stimulus lines at $f$ and $f\pm m$. Signed means $D_g$ and $D_\mu$ are in membrane-activity units. The two ratios divide within phase by its duration-matched constant. The final column is the weaker phase's constant as a percentage of the same-clock tuning peak. At 100~Hz, a dagger denotes the maximum sampled over 0.5--12~Hz only.}\label{tab:clock-inband}",
            r"\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}rrrrrrrrr@{}}\toprule",
            r"Display & Step & $f$ & $m$ & $D_g$ & $D_\mu$ & \multicolumn{2}{c}{Phase ratios} & Control\\",
            r"(Hz) & (ms) & (Hz) & (Hz) & & & 0.137 & 0.419 & (\%)\\\midrule"]
    passing = 0
    directions = []
    for pos, (mode, dt) in enumerate(clocks):
        rate = 50 if mode == NATIVE else 100
        if pos:
            book.append(r"\midrule")
        for f, m in probes:
            row = get(rows, mode=mode, dt_ms=dt, kind="inband", name="cosine", frequency_hz=f, theta_hz=m)
            control, ratios = pair_scores(rows, row)
            sample = np.arange(row["scored_reference_frames"] * rate // data["reference_hz"]) / rate
            gain = original["gain_schedules"]["constant"][0] + 7 / 32 * np.cos(2 * np.pi * m * sample)
            if not in_primary_band(f, gain, rate):
                raise ValueError("Cosine probe outside primary band")
            strength = ""
            if mode == NATIVE:
                peak = peaks[dt]["D"]
                strength = f'{100*min(control["D_phase"])/peak:.1f}'
                if eligible_control(control["D_phase"], peak):
                    passing += 1
                    directions.extend(ratios > 0)
            else:
                strength = f'{100*min(control["D_phase"])/partial_peaks[dt]:.1f}' + r"$^\dagger$"
            cells = [str(rate), str(dt), f"{f:g}", f"{m:g}", fnum(row["D"], 4),
                     fnum(control["D"], 4), *(fnum(v, 3) for v in ratios), strength]
            book.append(" & ".join(cells) + r"\\")
    book.extend([r"\bottomrule\end{tabular}\end{table}",
                 rf"At 50\,Hz, {passing} of {len(probes)*len(native_steps)} probe--step pairs cleared the {100*MIN_CONTROL_FRACTION:.0f}\% two-phase control cutoff. Across those pairs {sum(directions)} of {len(directions)} phase ratios were positive. The largest component frequency was {max(f+m for f,m in probes):g}\,Hz. At 100\,Hz the carrier and sinusoidal gain were both resampled at every physical display frame. Their strength percentages use only the sampled in-band maximum. The 100-Hz percentages describe that sampled band only."])
    fast = max(r["frequency_hz"] for r in rows if r["kind"] == "panel")
    book.extend([r"\begin{table}[tbp]\centering\small",
                 r"\caption{Fast-carrier P3 diagnostics. Signed means and ratios follow Table~\ref{tab:clock-inband}. At native 100\,Hz the carrier advances every frame and each gain value still lasts 20\,ms. Replay supplies the identical luminance of each original 50-Hz frame twice. The replay tests the input clock independently of changes in sampled motion. Its dash indicates that no tuning sweep was repeated with duplicated frames. A dagger denotes the restricted 100-Hz reference in Table~\ref{tab:clock-inband}.}\label{tab:clock-fast}",
                 r"\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}lrrrrrr@{}}\toprule",
                 r"Display (Hz) & Step (ms) & $D_g$ & $D_\mu$ & \multicolumn{2}{c}{Phase ratios} & Control\\",
                 r"& & & & 0.137 & 0.419 & (\%)\\\midrule"])
    sham_errors, true_changes = [], []
    for mode, dt in clocks + [(SHAM, dt) for dt in true_steps]:
        row = get(rows, mode=mode, dt_ms=dt, kind="panel", name="memory_B3", frequency_hz=fast)
        c, ratios = pair_scores(rows, row)
        strength = "---" if mode != NATIVE else f'{100*min(c["D_phase"])/peaks[dt]["D"]:.1f}'
        if mode == TRUE:
            strength = f'{100*min(c["D_phase"])/partial_peaks[dt]:.1f}' + r"$^\dagger$"
        label = {NATIVE: "Native 50", TRUE: "Native 100", SHAM: "Replay 100"}[mode]
        book.append(" & ".join([label, str(dt), fnum(row["D"], 4), fnum(c["D"], 4),
                                *(fnum(v, 3) for v in ratios), strength]) + r"\\")
        if mode != NATIVE:
            base = get(rows, mode=NATIVE, dt_ms=dt, kind="panel", name="memory_B3", frequency_hz=fast)
            base_control = control_for(rows, base)
            group = sham_errors if mode == SHAM else true_changes
            group.extend(np.abs(np.array(row["D_phase"]) - base["D_phase"]))
            if mode == SHAM:
                group.extend(np.abs(np.array(c["D_phase"]) - base_control["D_phase"]))
    book.append(r"\bottomrule\end{tabular}\end{table}")
    dt_details = []
    for dt in native_steps:
        candidates = [r for r in rows if r["kind"] == "panel" and r["mode"] == NATIVE and
                      r["dt_ms"] == dt and r["frequency_hz"] == fast and r["name"] != "constant"]
        if set(NAME) != {r["name"] for r in candidates}:
            raise ValueError("Incomplete legacy panel")
        reversals = [NAME[r["name"]] for r in candidates if all(pair_scores(rows, r)[1] < 0)]
        labels = " and ".join(reversals) if reversals else "none"
        dt_details.append(rf"{labels} at {dt}\,ms")
    step_text = ", ".join(dt_details[:-1]) + ", and " + dt_details[-1]
    peak_text = ", ".join(rf'{p["D"]:.4f} at {p["frequency_hz"]:g}\,Hz' for p in peaks.values())
    for name, gain in original["gain_schedules"].items():
        if name != "constant" and in_primary_band(fast, gain, 50):
            raise ValueError("Legacy fast grating unexpectedly passed frequency gate")
    sham_text = format(max(sham_errors), ".1e").split("e")
    sham_tex = rf"\({sham_text[0]}\times 10^{{{int(sham_text[1])}}}\)"
    weak_native = sum(not eligible_control(control_for(rows, get(rows, mode=NATIVE, dt_ms=dt,
        kind="panel", name="memory_B3", frequency_hz=fast))["D_phase"], peaks[dt]["D"])
        for dt in native_steps)
    weak_true = sum(not eligible_control(control_for(rows, get(rows, mode=TRUE, dt_ms=dt,
        kind="panel", name="memory_B3", frequency_hz=fast))["D_phase"], partial_peaks[dt])
        for dt in true_steps)
    book.extend([rf"The {fast:.2f}-Hz diagnostic carrier in Table~\ref{{tab:clock-fast}} exceeds the {MAX_PRIMARY_HZ:g}-Hz primary limit. At the 50-Hz display the tuning peaks for 20, 10 and 5\,ms, respectively, were {peak_text}. The matched fast control fell below the cutoff at {weak_native} of {len(native_steps)} native 50-Hz steps and {weak_true} of {len(true_steps)} native 100-Hz steps. A larger full-band 100-Hz peak could only decrease these percentages. Both phase ratios were negative for {step_text}. The pair after P8 gives its high-frame indices.",
                 rf"For the replay sham, the largest absolute change against native 50\,Hz was {sham_tex} activity units over both phases, both matched steps and both constant and P3 conditions. Updating the drifting grating on every native 100-Hz frame changed P3 phase responses by up to {max(true_changes):.4f} units at the same integration step."])
    twenty = sorted((r["frequency_hz"], r["D"]) for r in rows if r["kind"] == "tuning" and
                    r["dt_ms"] == 20 and 12 < r["frequency_hz"] < 25 and r["frequency_hz"] % 0.5 == 0)
    negative = [f for f, d in twenty if d < 0]
    if negative and negative == [f for f, d in twenty if f >= negative[0]]:
        book.append(rf"At the trained update the signed constant response was negative at every half-hertz grid point from {negative[0]:g} to {negative[-1]:g}\,Hz.")
    fine_rows = refinement["rows"]
    detail = []
    for spec in [("inband", "cosine", f) for f, m in probes] + [("panel", "memory_B3", fast)]:
        kind, name, f = spec
        fine = get(fine_rows, mode=NATIVE, dt_ms=2.5, kind=kind, name=name, frequency_hz=f)
        _, scores = pair_scores(fine_rows, fine)
        changed = []
        for dt in (5, 10):
            coarse = get(rows, mode=NATIVE, dt_ms=dt, kind=kind, name=name, frequency_hz=f)
            changed.append(abs(coarse["D"] - fine["D"]))
        detail.append((f, fine["D"], scores, changed))
    comparisons = [rf"{f:g}\,Hz ({chg[0]:.5f}, {chg[1]:.5f})"
                   for f, _, _, chg in detail[:-1]]
    book.append(r"The 2.5-ms refinement sampled the three smooth gains and the fast P3 condition "
                r"at a 50-Hz display. For the smooth gains the absolute differences in raw phase-mean $D$ "
                r"from this reference, ordered as (5\,ms, 10\,ms), were " + ", ".join(comparisons)
                + rf". At 2.5\,ms, both phases preserved the control sign in "
                rf"{sum(all(pair > 0) for _, _, pair, _ in detail[:-1])} of {len(probes)} smooth probes. "
                rf"Fast P3 had $D={detail[-1][1]:+.5f}$, phase ratios {fnum(detail[-1][2][0], 3)} "
                rf"and {fnum(detail[-1][2][1], 3)}, and corresponding absolute differences "
                rf"({detail[-1][3][0]:.5f}, {detail[-1][3][1]:.5f}). Across these four conditions the "
                r"5-ms responses lay closer to the 2.5-ms measurements than the 10-ms responses.")
    return "\n".join(book) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, default=ROOT/"pilot/results/clock-sensitivity.json")
    parser.add_argument("--run", type=Path, default=ROOT/"pilot/results/run.json")
    parser.add_argument("--inband-100", type=Path, default=ROOT/"pilot/results/clock-inband-100.json")
    parser.add_argument("--refinement", type=Path, default=ROOT/"pilot/results/refinement-2p5ms.json")
    parser.add_argument("--tex", type=Path, default=ROOT/"paper/clock-sensitivity.tex")
    args = parser.parse_args()
    data = json.loads(args.measurements.read_text())
    results = args.measurements.parent
    effects = render_effects(data, results/"probe-contrast.json", results/"probe-brightness.json",
                             results/"probe-components.json")
    content = render(data, *(json.loads(path.read_text()) for path in
                             (args.run, args.inband_100, args.refinement)), effects)
    args.tex.write_text(content)
    print(args.tex)


if __name__ == "__main__":
    main()
