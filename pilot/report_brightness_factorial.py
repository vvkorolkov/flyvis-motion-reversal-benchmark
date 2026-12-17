"""Report the within-mean flicker and between-mean steady-level contrasts for B3."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def report(data):
    index = {}
    for row in data["rows"]:
        cells = np.array(row["cell_mean"])
        signed = cells @ np.array([0.5, 0.5, -0.5, -0.5])
        d = (signed[:, 0] - signed[:, 1]) / 2
        np.testing.assert_allclose(d, row["D_phase"], atol=2e-12, rtol=0)
        key = row["step_ms"], row["carrier_hz"], row["mean_luminance"], row["gain"], row["flicker"]
        if key in index:
            raise ValueError("duplicate stimulus")
        index[key] = d
    if len(index) != 24:
        raise ValueError("incomplete control grid")
    lines = [r"\paragraph{Separating mean luminance from uniform flicker.}",
             r"Multiplying the whole frame by its gain changes both the spatial mean and the contrast. "
             r"We independently varied the mean level $u$ and the zero-mean uniform term "
             r"$q(g_n-\mu)/2$, with $q=0$ or $1$. The grating amplitude was $0.185g_n$ in every "
             r"condition, allowing both mean levels and both flicker settings to remain within the "
             r"display range. We used the P3 schedule and a duration-matched constant at both carriers. "
             r"The spatial means are specified over one complete spatial cycle. "
             r"Table~\ref{tab:uniform-factorial} gives the within-level flicker difference and the "
             r"steady-level difference at fixed grating contrast.",
             r"\begin{table}[tbp]\centering\small",
             r"\caption{Mean-luminance and uniform-flicker effects at half the original grating amplitude, "
             r"in raw phase-averaged $D$ units. The two middle columns give $D(q=1)-D(q=0)$ for "
             r"each mean level. The last column gives $D(\mu/2)-D(1/2)$ at $q=0$.}"
             r"\label{tab:uniform-factorial}",
             r"\begin{tabular}{@{}rrrrr@{}}\toprule",
             r"Step (ms) & Carrier (Hz) & Flicker at $u=\mu/2$ & Flicker at $u=1/2$ & Level effect\\\midrule"]
    for step, frequency in sorted({key[:2] for key in index}):
        levels = [11/64, 0.5]
        before = [index[step, frequency, u, "P3", False] for u in levels]
        after = [index[step, frequency, u, "P3", True] for u in levels]
        differences = [(after[i]-before[i]).mean() for i in range(2)]
        differences.append((before[0]-before[1]).mean())
        lines.append(f"{step} & {frequency:.2f} & " +
                     " & ".join(f"${d:+.5f}$" for d in differences) + r"\\")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    step, frequency = 20, min(key[1] for key in index)
    steady = index[step, frequency, 0.5, "P3", False]
    flickering = index[step, frequency, 0.5, "P3", True]
    lines.append(
        rf"At the configured {step}-ms step and the {frequency:.2f}-Hz carrier, "
        rf"adding uniform flicker about mean $1/2$ changed the mean readout from "
        rf"${steady.mean():+.5f}$ to ${flickering.mean():+.5f}$ while leaving "
        r"the moving grating component identical. The observed difference therefore "
        r"falls outside the parameter-free rule based only on the moving grating's frequency components. Uniform--carrier interactions in a finite spatial window are a possible explanation."
    )
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT/"pilot/results/brightness-factorial.json")
    parser.add_argument("--tex", type=Path, default=ROOT/"paper/brightness-factorial.tex")
    args = parser.parse_args()
    args.tex.write_text(report(json.loads(args.input.read_text())))
