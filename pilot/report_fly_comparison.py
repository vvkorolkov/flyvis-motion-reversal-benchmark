"""Compare published fly turning with measured checkpoint 000 responses.

Wu, Gou & Clark, doi:10.64898/2026.01.19.700413, Figs. 1 and 5.
Only the behavioral column is a literature summary. No amplitude scale is
shared between the two systems. Network percentages use ratios of phase means.
"""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import mean

DATA = Path(__file__).parent / "results/probe-brightness.json"


def render(data):
    if data["model"] != "flow/0000/000" or data["display_hz"] != 50:
        raise ValueError("Wrong network or display rate")
    scores = {}
    for row in data["rows"]:
        if (row["family"], row["dt_ms"], row["wavelength"]) != ("quarter", 20, 12):
            continue
        key = row["gap_frames"], row["background"]
        score = mean(row["D_phase"])
        if key in scores or len(row["D_phase"]) != 2 or not isclose(score, row["D"], abs_tol=1e-10):
            raise ValueError(f"Invalid phase pair for {key}")
        scores[key] = score
    base = scores[0, .5]
    if not base > 0:
        raise ValueError("No positive no-gap response")

    def pct(gap, luminance):
        value = 100 * scores[gap, luminance] / base
        return rf"\({value:+.1f}\%\)"

    duration = ", ".join(f"{k * 1000 // data['display_hz']}~ms ({pct(k, .5)})" for k in (2, 4, 8))
    return "\n".join([
        r"\begin{table}[htbp]\centering\small",
        r"\caption{Sinusoidal grating steps in flies and checkpoint 000. The first three rows compare fly turning at \(8/60\)~s \cite{wu} with model responses at 80~ms. Model entries are phase-mean \(D\) as a signed percentage of the no-gap value at wavelength 12 and a 20-ms update. Negative values indicate reversal.}\label{tab:fly-comparison}",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{.19\linewidth}>{\raggedright\arraybackslash}p{.33\linewidth}>{\raggedright\arraybackslash}p{.40\linewidth}@{}}\toprule",
        r"Interval & Fly turning & FlyVis T4/T5 readout \\\midrule",
        rf"Dark & Reversal abolished & {pct(4, 0)} \\",
        rf"Gray & Reversed & {pct(4, .5)} \\",
        rf"Bright & Stronger reversal than for gray & {pct(4, 1)} \\",
        r"\addlinespace Gray duration & Reversal at the longest tested interval (\(8/60\)~s) & " + duration + r" \\",
        r"\bottomrule\end{tabular}\end{table}", ""
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tex", type=Path, required=True)
    args = parser.parse_args()
    args.tex.write_text(render(json.loads(DATA.read_bytes())))
