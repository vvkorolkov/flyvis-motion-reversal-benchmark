"""Synthesize the clock comparison from the deposited 000 motion and control trials."""
import numpy as np

from preregister_probes import development_calibration, forecasts
from report_components import compute as component_effects


def clock_effects(clocks, contrast, brightness, components, slopes):
    result = []
    for dt in (20, 10, 5):
        p3, = [r for r in clocks["rows"] if r["mode"] == "50-native" and r["kind"] == "panel"
               and r["dt_ms"] == dt and r["name"] == "memory_B3" and r["frequency_hz"] > 12]
        inter, = [r for r in components if (r["dt_ms"], r["wavelength"], r["carrier_hz"], r["modulation_hz"])
                  == (dt, 12, 4, 2)]
        fit, = [r for r in slopes if (r["dt_ms"], r["wavelength"], r["relative_frequency"]) == (dt, 12, 1)]
        out = dict(dt=dt, alpha=fit["predicted_full_range_exponent"],
                   residual=100 * inter["interactions"]["CUL"]["fraction_of_peak"])
        for w in (12, 16):
            tuning = {r["frequency_hz"]: r for r in contrast["tuning"]
                      if (r["dt_ms"], r["wavelength"]) == (dt, w)}
            sign, _, peak = development_calibration(tuning, 2)
            qt = {(r["gap_frames"], r["background"]): np.asarray(r["D_phase"]) * sign
                  for r in brightness["rows"] if r["family"] == "quarter"
                  and (r["dt_ms"], r["wavelength"]) == (dt, w)}
            gray, dark, light, control = (qt[c] for c in [(4, .5), (4, 0.), (4, 1.), (0, .5)])
            if min(control / peak) < .1:
                raise ValueError("Weak phase-specific no-gap reference")
            rel_gray, rel_dark, rel_light = gray / control, dark / control, light / control
            passes = ((rel_gray < -.1 - 1e-6) & (rel_dark > -.1 + 1e-6) & (rel_light > -.1 + 1e-6)
                      & (rel_dark - rel_gray >= .05 - 1e-6) & (rel_light - rel_gray >= .05 - 1e-6))
            out[w] = dict(peak=100 * gray.mean() / peak, nogap=100 * gray.mean() / control.mean(),
                          passed=bool(np.all(passes)))
            if w == 12:
                out["fast"] = 100 * sign * np.mean(p3["D_phase"]) / peak
        result.append(out)
    return result


def render_effects(clocks, contrast_file, brightness_file, component_file):
    import json
    contrast, brightness, components = [json.loads(path.read_text()) for path in
                                       (contrast_file, brightness_file, component_file)]
    if len({s["checkpoint_sha256"] for s in (clocks, contrast, brightness, components)}) != 1:
        raise ValueError("Mismatched checkpoints in clock summary")
    measures = clock_effects(clocks, contrast, brightness, component_effects(components, clocks, contrast),
                             forecasts(contrast_file, brightness_file)["contrast_forecasts"])
    def values(label, entries):
        return label + " & " + " & ".join(entries) + r"\\"
    rows = [
        r"\begin{table}[tbp]\centering\small",
        r"\caption{Effect of the integration step in checkpoint 000 at a fixed 50-Hz display. "
        r"Each peak percentage uses the signed phase mean and the same step and wavelength's "
        r"positive tuning maximum at 0.5--12 Hz. The no-gap percentages divide phase means. "
        r"The criterion is evaluated separately at each of the two measured phases.}\label{tab:clock-effects}",
        r"\begin{tabular}{@{}lrrr@{}}\toprule",
        values("Measurement", [f"{r['dt']} ms" for r in measures]), r"\midrule",
        values(r"Fast P3, diagnostic (\% of peak, $\lambda=12$)", [f"${r['fast']:+.1f}$" for r in measures]),
    ]
    for w in (12, 16):
        for key, unit in [("peak", "peak"), ("nogap", "no gap")]:
            rows.append(values(rf"Gray gap (\% of {unit}, $\lambda={w}$)",
                               [f"${r[w][key]:+.1f}$" for r in measures]))
    rows.extend([
        values("Gray-gap criterion at both wavelengths",
               ["pass" if r[12]["passed"] and r[16]["passed"] else "fail" for r in measures]),
        values(r"Full-range gain exponent at peak carrier, $\lambda=12$",
               [f"{r['alpha']:.2f}" for r in measures]),
        values(r"Three-tone residual (\% of peak, $\lambda=12$)", [f"${r['residual']:+.1f}$" for r in measures]),
        r"\bottomrule\end{tabular}\end{table}",
        r"The fast diagnostic uses the 15.2-Hz grating with one bright frame in three. "
        r"The gray gap lasts 80 ms. The exponent at the peak carrier uses the measured full-range "
        r"log--log slopes, interpolated in frequency when the peak falls between measured carriers. "
        r"The three-tone residual subtracts the three individually measured responses from the "
        r"response to their sum (4-Hz carrier, 2-Hz modulation).",
    ])
    return "\n".join(rows)
