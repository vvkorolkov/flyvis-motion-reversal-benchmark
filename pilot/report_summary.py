"""Recompute the numerical quantities cited in the checkpoint-000 discussion."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from assess_sweep import assemble
from probe_contrast import measurements
from report_components import compute

ROOT = Path(__file__).resolve().parents[1]


def quantities(results):
    def read(name):
        return json.loads((results / (name + ".json")).read_text())

    contrast = read("probe-contrast")
    slopes = measurements(contrast)
    full = [row["full"] for (_, _, hz), row in slopes.items() if hz <= 12 and row["strong"]]
    clocks = read("clock-sensitivity")
    panel = assemble(read("spectral-panel"), read("gain-sweep"), clocks, read("journal-tuning"))
    smooth = [r for r in panel if r["dt_ms"] == 20 and r["group"] == "inband" and r["eligible"]]
    if not all(min(r["measured_by_phase"]) > 0 for r in smooth):
        raise ValueError("Unexpected direction in the smooth panel")
    err = lambda column: mean(abs(r[column] - r["observed"]) / r["peak"] for r in smooth)
    components = compute(read("probe-components"), clocks, contrast)
    tone, = [r for r in components if (r["wavelength"], r["dt_ms"], r["carrier_hz"], r["modulation_hz"])
             == (12, 20, 4, 2)]
    peak = max(r["D"] for r in clocks["rows"] if r["dt_ms"] == 10 and r["mode"] == "50-native"
               and r["kind"] == "tuning" and 0 < r["frequency_hz"] <= 12)
    with (results / "scores.csv").open(newline="") as stream:
        fast = {r["gain"]: r for r in csv.DictReader(stream) if r["scene"] == "B"}

    def percent(gain):
        return 100 * mean(float(fast[gain][key]) for key in ("D_phase1", "D_phase2")) / peak

    return dict(FullSlopeLow=f"{min(full):.2f}", FullSlopeHigh=f"{max(full):.2f}",
                StrongSlopeCount=str(len(full)), SmoothCount=str(len(smooth)),
                SmoothBaselineError=f"{err('control_mean'):.3f}", SmoothSpectralError=f"{err('predicted'):.3f}",
                ComponentResidualPeak=f"{tone['interactions']['CUL']['fraction_of_peak']:.2f}",
                FastControlPercent=f"{percent('constant'):.1f}", FastEightPercent=f"{percent('delay_B8'):.1f}",
                FastThreePercent=f"{percent('memory_B3'):.1f}")


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--results", type=Path, default=ROOT / "pilot/results")
    options.add_argument("--tex", type=Path, default=ROOT / "paper/summary-values.tex")
    args = options.parse_args()
    values = quantities(args.results)
    # A signed value can also appear in prose and figure captions.
    for name, value in values.items():
        if value.startswith("-"):
            values[name] = r"\ensuremath{" + value + "}"
    args.tex.write_text("".join("\\newcommand{\\" + key + "}{" + value + "}\n" for key, value in values.items()))
