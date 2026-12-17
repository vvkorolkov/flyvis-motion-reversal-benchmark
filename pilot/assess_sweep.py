"""Render the B2 predictive validation directly from constant-gain and modulated trials.

From the repository root: python3 pilot/assess_sweep.py
Use --summary for a machine-readable per-condition audit (including error cases).
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from eligibility import eligible_control, in_primary_band

ROOT = Path(__file__).resolve().parents[1]
CELLS = ["T4b", "T5b", "T4a", "T5a"]
RATE = 50
DT_SWEEP = 10
REF_PHASES = (0.137, 0.419)


def raw_phases(cells):
    cells = np.asarray(cells, dtype=float)
    if cells.ndim != 3 or cells.shape[1:] != (2, 4) or not np.isfinite(cells).all():
        raise ValueError("Expected finite phase x mirror x subtype means")
    signed = (cells[:, :, 0] + cells[:, :, 1] - cells[:, :, 2] - cells[:, :, 3]) / 2
    return (signed[:, 0] - signed[:, 1]) / 2


def check_close(left, right):
    np.testing.assert_allclose(left, right, atol=2e-10, rtol=2e-10)


def tuning_curves(clocks, tuning):
    curves = {}
    for step in (10, 20):
        rows = [r for r in clocks["rows"] if r["mode"] == "50-native"
                and r["kind"] == "tuning" and r["dt_ms"] == step]
        if step == 10:
            independent = {r["frequency_hz"]: r["D"] for r in tuning["rows"]}
            for r in rows:
                check_close(r["D"], independent[r["frequency_hz"]])
        rows = sorted(rows, key=lambda r: r["frequency_hz"])
        freq = np.array([r["frequency_hz"] for r in rows])
        observed = np.array([r["D"] for r in rows])
        if not set(np.arange(0, 25.5, .5)).issubset(freq) or len(set(freq)) != len(rows):
            raise ValueError("Tuning table contains duplicate or missing knots")
        for r in rows:
            check_close(raw_phases(r["mean_cell_activity"]), r["D_phase"])
            check_close(np.mean(r["D_phase"]), r["D"])
        peak = max(observed)
        observed[[0, -1]] = 0
        curves[step] = (freq, observed, float(peak))
    return curves


def spectral_prediction(gain, carrier, curve):
    freq, response, peak = curve
    gain = np.asarray(gain, dtype=float)
    if not np.isclose(gain.mean(), 11/32):
        raise ValueError("Unexpected gain mean")
    power = abs(np.fft.fft(gain) / (len(gain) * gain.mean()))**2
    check_close(sum(power), np.mean(gain**2)/gain.mean()**2)
    sidebands = carrier + np.fft.fftfreq(len(gain), d=1/RATE)
    folded = (sidebands + RATE / 2) % RATE - RATE / 2
    values = np.sign(folded) * np.interp(abs(folded), freq, response)
    predicted = float(power @ values)
    base = float(np.interp(carrier, freq, response))
    if base <= 0:
        raise ValueError("Nonpositive tuning at analysed carrier")
    return predicted, predicted / base


def audit_row(row, gain, ctrl_cells, curve, group, dt, phase_indices, tested_phases, origin=""):
    f = row["frequency_hz"]
    measured = raw_phases(row["mean_cell_activity"])
    ctrl = raw_phases(ctrl_cells)
    check_close(measured, row["D_phase"])
    check_close(np.mean(measured), row["D"])
    if ctrl.size != 2 or np.any(ctrl <= 0):
        raise ValueError("Nonpositive duration-matched control")
    selected = np.asarray(phase_indices, dtype=int)
    pairs = measured[selected] / ctrl[selected]
    predicted, predicted_ratio = spectral_prediction(gain, f, curve)
    strong = eligible_control(ctrl, curve[2])
    within = in_primary_band(f, gain, RATE)
    if "predicted_raw" in row:
        check_close(predicted, row["predicted_raw"])
        check_close(predicted_ratio, row["predicted_ratio"])
        check_close(pairs.mean(), row["observed_ratio"])
        check_close(pairs, row["phase_scores"])
        if row["sign_match_both_phases"] != bool(np.all(measured*predicted>0)):
            raise ValueError("Mismatch on phase-specific signs")
        for key, val in [("in_band", within), ("strong_control", strong)]:
            if row[key] != val:
                raise ValueError(f"Disagreement on {key}")
    if "gain_ratio_phases" in row:
        check_close(row["gain_ratio_phases"], measured / ctrl[:len(measured)])
    if "D_constant_phase" in row:
        check_close(row["D_constant_phase"], ctrl[:len(row["D_constant_phase"])])
    observed = float(measured[selected].mean())
    if observed == 0 or predicted == 0:
        raise ValueError("A zero needs explicit tie handling")
    return dict(group=group, dt_ms=dt, name=row["name"], origin=origin, frequency_hz=f,
                period=len(gain), phase_count=len(measured), score_phase_count=len(selected),
                control_mean=float(ctrl[selected].mean()), peak=curve[2],
                predicted=predicted, observed=observed, predicted_ratio=predicted_ratio,
                observed_ratio=float(pairs.mean()), control_by_phase=ctrl.tolist(),
                measured_by_phase=measured.tolist(), ratios_by_phase=(measured / ctrl[:len(measured)]).tolist(),
                both_measured_negative=bool(len(measured) == 2 and all(measured < 0)),
                score_sign_agreement_all=bool(np.all(predicted*measured[selected] > 0)),
                two_phase_sign_agreement=bool(len(measured) == 2 and np.all(predicted*measured > 0)),
                in_band=within, strong_control=strong, eligible=bool(within and strong and len(tested_phases) == 2))


def assemble(panel, sweep, clocks, tuning):
    if sweep["dt_ms"] != DT_SWEEP or sweep["display_hz"] != RATE or panel["display_hz"] != RATE:
        raise ValueError("Unexpected display or integration clock")
    if len({v["checkpoint_sha256"] for v in (panel,sweep,clocks,tuning)}) != 1:
        raise ValueError("Different checkpoints")
    if any(v.get("cell_order", CELLS) != CELLS for v in (panel, sweep, clocks, tuning)):
        raise ValueError("Incorrect archived cell order")
    curves = tuning_curves(clocks, tuning)
    rows = []
    for r in panel["rows"]:
        if len(r["D_phase"]) != 2:
            raise ValueError("Incomplete paired phases in panel")
        rows.append(audit_row(r, r["gain_values"], r["control_mean_cell_activity"],
                              curves[r["dt_ms"]], r["group"], r["dt_ms"], [0, 1], REF_PHASES))
    gains = {g["name"]:g for g in sweep["schedules"]}
    canonical = {name:primitive_gain(g["gain"]) for name,g in gains.items()}
    controls = {(c["scene"], c["scored_reference_frames"]):c for c in sweep["controls"]}
    for r in sweep["rows"]:
        g = gains[r["name"]]
        c = controls[r["scene"],r["scored_reference_frames"]]
        check_close(raw_phases(c["mean_cell_activity"]), c["D_phase"])
        if r["phases_turns"][0] != REF_PHASES[0] or c["phases_turns"][:len(r["phases_turns"])] != r["phases_turns"]:
            raise ValueError("Phase alignment in sweep")
        if r["frequency_hz"] != c["frequency_hz"]:
            raise ValueError("Frequency mismatch in sweep control")
        item=audit_row(r, g["gain"], c["mean_cell_activity"], curves[DT_SWEEP], "sweep",
                       DT_SWEEP, [0], r["phases_turns"], g.get("origin", ""))
        if "ranking_prediction_A_B" in g:
            check_close(item["predicted_ratio"],g["ranking_prediction_A_B"][{"A":0,"B":1}[r["scene"]]])
        item["primitive_key"] = canonical[r["name"]]
        rows.append(item)
    if len(set((r["dt_ms"],r["group"],r["frequency_hz"],r["name"]) for r in rows)) != len(rows):
        raise ValueError("Duplicate experiment key")
    if Counter((r["dt_ms"],r["group"]) for r in rows) != {
            (10,"deposited"):18, (20,"deposited"):18, (10,"inband"):18, (20,"inband"):18, (10,"sweep"):580}:
        raise ValueError("Incomplete experiment")
    return rows


def corr(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def metrics(rows):
    x = [r["predicted"] for r in rows]
    y = [r["observed"] for r in rows]
    conf = Counter((np.sign(p), np.sign(o)) for p, o in zip(x, y))
    return dict(n=len(rows), positive_positive=conf[1,1], positive_negative=conf[1,-1],
                negative_positive=conf[-1,1], negative_negative=conf[-1,-1],
                r_raw=corr(x, y), r_normalized=corr([r["predicted_ratio"] for r in rows],
                                                    [r["observed_ratio"] for r in rows]),
                agreement=conf[1,1] + conf[-1,-1], observed_negative=conf[1,-1]+conf[-1,-1],
                eligible=sum(r["eligible"] for r in rows), weak=sum(not r["strong_control"] for r in rows),
                outband=sum(not r["in_band"] for r in rows))


def subset(rows, group, dt, carrier=None):
    return [r for r in rows if r["group"] == group and r["dt_ms"] == dt and
            (carrier is None or r["frequency_hz"] == carrier)]


def scatter(side, rows, letter, title, note, left_ticks, bottom, ox, oy):
    # Coordinates follow a square raw-activity scale per panel, including the origin and identity line.
    values = [0.] + [r[k] for r in rows for k in ("observed", "predicted")]
    span = max(values)-min(values)
    ticks = [x * 10**n for n in range(-5, 2) for x in (1, 2, 2.5, 5)]
    tick = next(t for t in ticks if t >= span / 3.1)
    lo = math.floor(min(values) / tick)*tick
    hi = math.ceil(max(values) / tick)*tick
    if lo >= 0:
        lo = -tick / 4
    scale = lambda x: (x - lo) * side / (hi - lo)
    def xy(x,y): return f"({x:.4f},{y:.4f})"
    out = [rf"\begin{{scope}}[shift={{({ox},{oy})}}]",
           rf"\node[anchor=west,font=\sffamily\small\bfseries] at (0,{side+.47}) {{{letter}\quad {title}}};",
           rf"\node[anchor=west] at (0,{side+.17}) {{{note}}};"]
    for t in np.arange(math.ceil(lo/tick), math.floor(hi/tick+1e-8)+1)*tick:
        a = scale(t)
        tick_label = f"{t:.3f}".rstrip("0").rstrip(".") if t else "0"
        color = "black!50" if np.isclose(t,0) else "black!14"
        out += [rf"\draw[{color},line width=.3pt] {xy(a,0)}--{xy(a,side)};",
                rf"\draw[{color},line width=.3pt] {xy(0,a)}--{xy(side,a)};"]
        out += [rf"\node[anchor=north] at {xy(a,-.06)} {{${tick_label}$}};",
                rf"\node[anchor=east] at {xy(-.08,a)} {{${tick_label}$}};"]
    out += [rf"\draw[black!55,densely dashed] (0,0)--{xy(side,side)};",
            rf"\draw[black!50,line width=.35pt] (0,0) rectangle {xy(side,side)};"]
    for r in sorted(rows, key=lambda r: not r["score_sign_agreement_all"]):
        a,b = scale(r["predicted"]),scale(r["observed"])
        if not r["score_sign_agreement_all"]:
            p = .034
            out.append(rf"\draw[swerr,line width=.65pt] {xy(a-p,b-p)}--{xy(a+p,b+p)} {xy(a-p,b+p)}--{xy(a+p,b-p)};")
        elif r["group"] == "inband":
            out.append(rf"\draw[swblue,line width=.7pt] {xy(a,b)} circle (1.25pt);")
        else:
            out.append(rf"\fill[swgrey,opacity=.65] {xy(a,b)} circle (.95pt);")
    if bottom:
        out.append(rf"\node at {xy(side/2,-.56)} {{Predicted $D$}};")
    if left_ticks:
        out.append(rf"\node[rotate=90] at {xy(-.95,side/2)} {{Measured $D$}};")
    out.append(r"\end{scope}")
    return out


def figure(rows):
    fast_sweep = subset(rows,"sweep",DT_SWEEP)
    carriers = sorted({r["frequency_hz"] for r in fast_sweep})
    groups = [subset(rows,"deposited",k)+subset(rows,"inband",k) for k in (20, 10)]
    groups += [subset(rows,"sweep",DT_SWEEP,c) for c in carriers]
    labels = [("a", "Trained step, 20 ms", "Six pulse schedules and in-band sinusoids"),
              ("b", "Sensitivity step, 10 ms", "Same gains, carriers and scoring windows"),
              ("c", f"Sweep, {carriers[0]:.2f} Hz", "290 schedules at the 10-ms step"),
              ("d", f"Sweep, {carriers[1]:.2f} Hz", "Same schedules and starting phase")]
    lines = [r"\begin{figure}[tbp]\centering",
             r"\resizebox{.94\linewidth}{!}{\begin{tikzpicture}[x=1cm,y=1cm,every node/.style={font=\sffamily\scriptsize}]",
             r"\definecolor{swblue}{RGB}{21,102,115}\definecolor{swgrey}{RGB}{69,77,80}\definecolor{swerr}{RGB}{153,53,22}"]
    for i, (group, (letter,title,note)) in enumerate(zip(groups, labels)):
        lines.extend(scatter(4.1, group, letter, title, note, i%2==0, i>=2, 6.5*(i%2), 6.2*(1-i//2)))
    lines.extend([r"\end{tikzpicture}}",
                  r"\caption{Parameter-free prediction against full-network response for checkpoint 000. Both axes show raw membrane-activity units. The dashed diagonal marks equality. Thin lines intersect at zero. Gray points denote pulse schedules, open circles denote in-band sinusoids and crosses denote a sign disagreement at any plotted phase. Panels (a,b) use the two-phase mean. Panels (c,d) use the common first phase and have separate axis limits. Overlapping points can represent distinct schedules.}\label{fig:sweep-scatter}\end{figure}"])
    return lines


def tables(rows):
    book=[r"\begin{table}[tbp]\centering\small",
          r"\caption{Sign confusion and Pearson correlations for checkpoint 000. Within each sign pair the predicted sign comes first. Correlations use raw $D$ or ratios to the matched carrier control (norm.). The panel rows score phase means and the sweep scores its common first phase. The strength and frequency gates both apply to the eligible count.}\label{tab:sweep-prediction}",
          r"\setlength{\tabcolsep}{3.4pt}\begin{tabular}{@{}llrrrrrrrr@{}}\toprule",
          r"Design & Step & Carrier & \multicolumn{4}{c}{Sign counts} & $r$ raw & $r$ norm. & Eligible\\",
          r"& (ms) & (Hz) & $++$ & $+-$ & $-+$ & $--$ & & &\\\midrule"]
    for group,dt in [("deposited",20),("inband",20),("deposited",10),("inband",10),("sweep",10)]:
        grp=subset(rows,group,dt)
        carriers = sorted({r["frequency_hz"] for r in grp})
        scopes = carriers+[None] if group!="sweep" else carriers
        for f in scopes:
            selected = grp if f is None else [r for r in grp if r["frequency_hz"]==f]
            m=metrics(selected)
            fields=[{"deposited":"Pulse","inband":"Sinusoid","sweep":"Sweep"}[group],str(dt),
                    "Pooled" if f is None else f"{f:.2f}"]
            fields.extend(str(m[k]) for k in ("positive_positive","positive_negative","negative_positive","negative_negative"))
            fields.extend("---" if m[k] is None else f"${m[k]:.3f}$" for k in ("r_raw","r_normalized"))
            fields.append(f'{m["eligible"]}/{m["n"]}')
            book.append(" & ".join(fields)+r"\\")
        book.append(r"\addlinespace[2pt]")
    book.append(r"\bottomrule\end{tabular}\end{table}")
    return book


def primitive_gain(gain):
    """Canonical cyclic rotation of the minimal exact period; gains are binary fractions."""
    word = tuple(gain)
    for n in range(1,len(word)+1):
        if len(word) % n == 0 and word == word[:n]*(len(word)//n):
            primitive = word[:n]
            return min(primitive[k:]+primitive[:k] for k in range(n))
    raise ValueError("Empty gain")


def escaped(label):
    return label.replace("_",r"\_")


def error_summary(rows):
    result = []
    phases_text = []
    for f in sorted({r["frequency_hz"] for r in rows if r["group"] == "sweep"}):
        screening = subset(rows, "sweep", DT_SWEEP, f)
        mistakes = [r for r in screening if r["predicted"]*r["observed"] < 0]
        extra = [r for r in screening if r["phase_count"] == 2]
        inversions = sum(r["both_measured_negative"] for r in extra)
        phase_switches = sum(r["measured_by_phase"][0]*r["measured_by_phase"][1] < 0 for r in extra)
        phases_text.append(rf"at {f:.2f}\,Hz, {inversions}/{len(extra)} had two negative responses and "
                           rf"{phase_switches}/{len(extra)} changed sign between phases")
        if mistakes:
            for expr in (1, -1):
                candidates=[r for r in mistakes if expr*r["predicted"] > 0]
                if not candidates:
                    continue
                r=max(candidates,key=lambda r: abs(r["observed"]))
                result.append(rf"At {f:.2f}\,Hz, \texttt{{{escaped(r['name'])}}} "
                              rf"had predicted $D={r['predicted']:+.4f}$ and measured "
                              rf"$D={r['observed']:+.4f}$.")
            mags=[abs(r["predicted"]) for r in mistakes]
            right=[abs(r["predicted"]) for r in screening if r["predicted"]*r["observed"] > 0]
            result.append(rf"The median absolute predicted response at this carrier was {np.median(mags):.4f} "
                          rf"among the {len(mags)} disagreements and {np.median(right):.4f} "
                          rf"among the {len(right)} agreements.")
    return " ".join(result), ". ".join(phase[:1].upper()+phase[1:] for phase in phases_text)+"."


def render(rows):
    all_sweep = subset(rows,"sweep",DT_SWEEP)
    labels = {r["name"]:r["origin"] for r in all_sweep}
    extra = sum(s!="exhaustive" for s in labels.values())
    exhaustive_periods=sorted({r["period"] for r in all_sweep if r["origin"]=="exhaustive"})
    total = len(labels)
    fundamental = len({tuple(r["primitive_key"]) for r in all_sweep})
    n_2ph = len({r["name"] for r in all_sweep if r["phase_count"]==2})
    errors, coverage = error_summary(rows)
    training_panel = subset(rows,"deposited",20)
    misses = [r for r in training_panel if r["observed"]*r["predicted"] < 0]
    examples = " ".join(rf"At 20\,ms the deposited gain \texttt{{{escaped(r['name'])}}} on the "
                        rf"{r['frequency_hz']:.2f}-Hz carrier gave predicted $D={r['predicted']:+.4f}$ "
                        rf"and measured $D={r['observed']:+.4f}$." for r in misses)
    pulse_outband = {dt:sum(not r["in_band"] for r in subset(rows,"deposited",dt)) for dt in (20,10)}
    pulse_weak = {dt:sum(not r["strong_control"] for r in subset(rows,"deposited",dt)) for dt in (20,10)}
    pulse_metrics = ", ".join(rf"{dt}\,ms ({sum(r['two_phase_sign_agreement'] for r in subset(rows,'deposited',dt))}"
                              rf"/{len(subset(rows,'deposited',dt))})" for dt in (20,10))
    band = {dt:subset(rows,"inband",dt) for dt in (20,10)}
    band_r = {dt:metrics(group) for dt,group in band.items()}
    comparator = {}
    for dt, group in band.items():
        amplitude_errors = np.array([[abs(r["observed"]-r[k])/r["peak"] for k in ("predicted","control_mean")]
                           for r in group])
        comparator[dt] = (*amplitude_errors.mean(axis=0), int(sum(amplitude_errors[:,0] < amplitude_errors[:,1])))
    observed_rev = {dt:sum(r["both_measured_negative"] for r in group) for dt,group in band.items()}
    eligible_n = {dt:sum(r["eligible"] for r in group) for dt,group in band.items()}
    correct_n = {dt:sum(r["two_phase_sign_agreement"] for r in group) for dt,group in band.items()}
    agreed_tie = [r for r in rows if r["score_phase_count"]==2 and r["observed"]*r["predicted"] > 0
                  and not r["score_sign_agreement_all"]]
    max_weak = sum(not r["strong_control"] for r in all_sweep)
    max_outband = sum(not r["in_band"] for r in all_sweep)
    text = [r"\subsection{Predicting the sign from constant-contrast tuning}\label{sec:sweep-figure}",
            r"For each integration step we estimated the signed tuning $T$ from the constant-gain phase means, set its DC and Nyquist values to zero, and extended the linear interpolant by oddness and display-periodicity. For a gain sampled over $P$ frames we used the normalized power in each discrete Fourier component,",
            r"\[ \widehat D(f,g)=\sum_{j=0}^{P-1}\left|\frac{\widehat g_j}{\mu}\right|^2 T(f+50j/P),\qquad \widehat g_j=P^{-1}\sum_{n=0}^{P-1}g_n e^{-2\pi i jn/P}.\]",
            r"This adds the predicted responses to independent sidebands. It has no fitted amplitude or sign threshold. We evaluated the six original pulse schedules at three carriers. For the primary band we crossed three carriers, three smooth gain frequencies and two modulation depths at each of two integration steps. The additional 10-ms screen compared "
            +rf"{total-extra} representatives of the rotation classes of fixed-mean gain-polytope vertices at periods {exhaustive_periods[0]}--{exhaustive_periods[-2]} and {exhaustive_periods[-1]}, and {extra} additional schedules ranked by the spectral prediction. The {total} nominal entries represent {fundamental} periodic sequences up to cyclic rotation and repetition. Each entry was tested on two carriers at the same starting phase ({REF_PHASES[0]:.3f} turns). Another phase was measured for {n_2ph} schedules. We use the common phase for all sweep correlations and sign counts. Figure~\ref{{fig:sweep-scatter}} compares predicted and measured responses. Table~\ref{{tab:sweep-prediction}} separates sign errors by carrier and reports correlations before and after normalization.",
            rf"The number of pulse conditions with correct signs at both phases varied by step, {pulse_metrics}. The frequency gate excluded {pulse_outband[20]}/{len(training_panel)} pulse conditions at 20~ms and {pulse_outband[10]}/{len(training_panel)} at 10~ms, including {pulse_weak[20]} and {pulse_weak[10]} weak controls, respectively. For the in-band sinusoidal probes, {eligible_n[20]}/{len(band[20])} at 20\,ms and {eligible_n[10]}/{len(band[10])} at 10\,ms passed both gates. The predictor matched both phases in {correct_n[20]} and {correct_n[10]} cases, respectively, with {observed_rev[20]} and {observed_rev[10]} measured two-phase reversals. Of the {len(all_sweep)} sweep measurements, {max_outband} included a carrier or sideband above the primary limit and {max_weak} had a weak control. The counts overlap.",
            rf"Across the in-band probes, pooling the raw activity values at 20 and 10\,ms separately gave correlations ${band_r[20]['r_raw']:.3f}$ and ${band_r[10]['r_raw']:.3f}$. After carrier normalization these fell to ${band_r[20]['r_normalized']:.3f}$ and ${band_r[10]['r_normalized']:.3f}$. Agreement on positive signs therefore did not imply accurate prediction of the small relative amplitude changes among these gains.",
            rf"For the {len(band[20])} sinusoidal conditions per step we also predicted an unchanged response, $D_g=D_\mu$, using the same-duration, same-phase control. Mean absolute error divided by the tuning peak was {comparator[20][0]:.5f} for the spectral rule versus {comparator[20][1]:.5f} for the unchanged response at 20\,ms, and {comparator[10][0]:.5f} versus {comparator[10][1]:.5f} at 10\,ms. The spectral rule was closer in {comparator[20][2]}/{len(band[20])} and {comparator[10][2]}/{len(band[10])} conditions, respectively."]
    text += figure(rows)+tables(rows)
    text += [r"\paragraph{Prediction errors.} " + examples + " " + errors,
             coverage + rf" Across the two-phase pulse and sinusoidal panels, {len(agreed_tie)} cases had a matching phase-mean sign but disagreement at an individual phase. "
             r"The sweep counts describe the chosen waveform set in a single checkpoint."]
    return "\n".join(text)+"\n"


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,default=ROOT/"pilot/results")
    cli.add_argument("--tex",type=Path,default=ROOT/"paper/sweep-figure.tex")
    cli.add_argument("--summary",type=Path)
    args=cli.parse_args()
    names=("spectral-panel.json","gain-sweep.json","clock-sensitivity.json","journal-tuning.json")
    rows=assemble(*(json.loads((args.results/n).read_text()) for n in names))
    print("Distinct primitive sequences in sweep:",len({tuple(r["primitive_key"]) for r in rows if r["group"]=="sweep"}))
    output=render(rows)
    args.tex.write_text(output)
    if args.summary:
        args.summary.write_text(json.dumps(rows,indent=1,allow_nan=False)+"\n")
    for group,dt in (("deposited",20),("deposited",10),("inband",20),("inband",10),("sweep",10)):
        grp=subset(rows,group,dt)
        for freq in sorted({r["frequency_hz"] for r in grp})+[None]:
            selected=grp if freq is None else [r for r in grp if r["frequency_hz"]==freq]
            print(group,dt,round(freq,3) if freq is not None else "pooled",json.dumps(metrics(selected)))


if __name__=="__main__":
    main()
