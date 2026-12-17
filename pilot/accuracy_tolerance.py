"""B4. Score a joint sign-and-magnitude tolerance across both phases."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def evaluate(rows):
    result = []
    for dt in (20, 10):
        for group in ("inband", "deposited"):
            block = [r for r in rows if r["dt_ms"] == dt and r["group"] == group]
            if len(block) != 18:
                raise ValueError("incomplete two-phase panel")
            hits = np.zeros(5, dtype=int)
            for row in block:
                d = np.array(row["D_phase"])
                predicted = row["predicted_raw"]
                limit = 0.10 * row["tuning_peak"]
                ok_sign = np.all(d * predicted > 0)
                ok_size = np.max(np.abs(d - predicted)) <= limit
                constant = np.asarray(row["D_constant_phase"])
                null = np.all(d * constant > 0) and np.max(np.abs(d - constant)) <= limit
                hits += [np.all(d < 0), ok_sign, ok_size, ok_sign and ok_size, null]
            result.append([group, dt, *hits.tolist()])
    return result


def render(result):
    lines = [r"\paragraph{A joint accuracy criterion.}",
             r"We evaluated a descriptive tolerance on the fixed three-carrier and smooth within-band panels. The prediction must have the correct sign at each phase and each absolute error must be at most $0.10T_{\max}$ for that step and wavelength. This tolerance was chosen retrospectively for checkpoint 000. The spectral rule met both criteria more often than the unchanged control on the pulse panel and less often on the smooth panel at both steps (Table~\ref{tab:accuracy-both}).",
             r"\begin{table}[tbp]\centering\small",
             r"\caption{Sign and amplitude accuracy on the fixed panels (18 conditions per row). The last column applies the same joint criterion to the phase-matched constant as a prediction. Negative counts conditions with negative measurements at both phases.}\label{tab:accuracy-both}",
             r"\begin{tabular}{@{}lrrrrrr@{}}\toprule",
             r"Panel & Step (ms) & Negative & Sign & Amplitude & Joint & Constant joint\\\midrule"]
    for group, *numbers in result:
        name = "Smooth" if group == "inband" else "Pulse"
        lines.append(" & ".join([name, *map(str, numbers)]) + r"\\")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel", type=Path, default=ROOT/"pilot/results/spectral-panel.json")
    cli.add_argument("--tex", type=Path, default=ROOT/"paper/accuracy-tolerance.tex")
    args = cli.parse_args()
    result = evaluate(json.loads(args.panel.read_text())["rows"])
    args.tex.write_text(render(result))
    print(json.dumps(result))
