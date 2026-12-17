"""Write the C3 forecasts from the two fixed checkpoint-000 development files, offline."""
import argparse
import bisect
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, NormalDist
from math import fsum

from endpoint_thresholds import EPS, threshold_cmp

PHASES = [.137,.419,.631,.883]
FACTORS = [.5,1.,1.5]
GAINS = [1/32,1/16,1/8,11/64,11/32,1/2,3/4,1.]
NEAR_LINEAR = (0.7, 1.3)
POINT_TOLERANCE = 0.3
GAP_FRAMES = (2, 4, 8)
CLOCK_OUTCOMES = {
    "both": "The same trained weights pass the endpoint at 20 and 5 ms.",
    "20_only": "The endpoint is specific to the configured 20-ms map among these two updates.",
    "5_only": "The endpoint occurs with the 5-ms update alone.",
    "neither": "The endpoint does not reproduce at either tested update.",
    "unscorable": "One or both steps are unscorable; give the reason and retain the member in the denominator.",
}
GRID = {j/2 for j in range(25)} | set(range(13,26))
PEAK_GRID = sorted(f for f in GRID if 0 < f <= 12)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def wilson(n,N):
    """Two-sided 95% Wilson score interval, with no continuity adjustment."""
    if not (0<=n<=N) or N<=0:
        raise ValueError("Invalid counts")
    z=NormalDist().inv_cdf(.975)
    p=n/N
    den=1+z*z/N
    mid=(p+z*z/(2*N))/den
    half=z*math.sqrt(p*(1-p)/N+z*z/(4*N*N))/den
    return [max(0.,mid-half),min(1.,mid+half)]


def development_calibration(tuning, phase_count):
    for frequency in PEAK_GRID:
        values = tuning[frequency]["D_phase"]
        if len(values) != phase_count or not all(math.isfinite(v) for v in values):
            raise ValueError("Incomplete in-band development calibration")
    anchor = tuning[2]["D_phase"]
    if all(v > 0 for v in anchor):
        orientation = 1
    elif all(v < 0 for v in anchor):
        orientation = -1
    else:
        raise ValueError("No common sign at the 2-Hz development anchor")
    oriented = {f: orientation * mean(tuning[f]["D_phase"]) for f in PEAK_GRID}
    peak_frequency = max(PEAK_GRID, key=oriented.__getitem__)
    peak = oriented[peak_frequency]
    if peak <= 0 or any(threshold_cmp(orientation * v / peak, 0) <= 0 for v in anchor):
        raise ValueError("Unresolved 2-Hz development orientation")
    return orientation, peak_frequency, peak


def slope(data, orientation, peak):
    responses = [[orientation * v for v in row["D_phase"]] for row in data]
    if any(not math.isfinite(v) or threshold_cmp(v / peak, 0) <= 0 for row in responses for v in row):
        raise ValueError("Ineligible oriented power-law fit")
    x=[math.log(r["gain"]) for r in data]
    y=[math.log(mean(row)) for row in responses]
    return fsum((a-mean(x))*(b-mean(y)) for a,b in zip(x,y))/fsum((a-mean(x))**2 for a in x)


def interpolate(points, frequency):
    freq=sorted(points)
    i=bisect.bisect_left(freq,frequency)
    if i<len(freq) and freq[i]==frequency:
        return points[freq[i]], [freq[i]]
    if i==0 or i>=len(freq):
        raise ValueError("Calibration cannot support extrapolation")
    l,u=freq[i-1:i+1]
    return points[l]+(points[u]-points[l])*(frequency-l)/(u-l),[l,u]


def forecasts(contrast_path,brightness_path):
    c=json.loads(contrast_path.read_text())
    b=json.loads(brightness_path.read_text())
    if c["model"]!=b["model"] or c["model"]!="flow/0000/000" or c["checkpoint_sha256"]!=b["checkpoint_sha256"]:
        raise ValueError("Development checkpoint mismatch")
    if c["phases_turns"]!=b["phases_turns"] or c["phases_turns"]!=PHASES[:2] or c["gains"]!=GAINS:
        raise ValueError("Unexpected development phases or contrasts")
    slope_predictions=[]
    gap_predictions=[]
    reference_exponents=[]
    for dt in (20,10,5):
        for w in (12,16):
            tuning={r["frequency_hz"]:r for r in c["tuning"] if
                    r["dt_ms"]==dt and r["wavelength"]==w and r["frequency_hz"] in GRID}
            if set(tuning)!=GRID:raise ValueError("Missing common-grid development tuning")
            orientation, peak_f, peak = development_calibration(tuning, len(c["phases_turns"]))
            groups={}
            for r in c["rows"]:
                if (r["dt_ms"],r["wavelength"])==(dt,w):
                    groups.setdefault(r["frequency_hz"],[]).append(r)
            exponent={}
            for f,rr in groups.items():
                if f>12:continue
                if sorted(r["gain"] for r in rr)!=GAINS:raise ValueError("Missing gains")
                ctrl=next(r for r in rr if r["gain"]==11/32)
                if all(threshold_cmp(orientation * v / peak, .1) >= 0 for v in ctrl["D_phase"]):
                    exponent[f]=slope(rr, orientation, peak)
                    reference_exponents.append(exponent[f])
            for factor in FACTORS:
                f=peak_f*factor
                val,bracket=interpolate(exponent,f)
                slope_predictions.append(dict(dt_ms=dt,wavelength=w,relative_frequency=factor,
                    reference_peak_hz=peak_f,reference_carrier_hz=f,reference_peak_raw=peak,
                    reference_slope_source_hz=bracket,predicted_full_range_exponent=val,
                    point_accuracy_lower=val-POINT_TOLERANCE,point_accuracy_upper=val+POINT_TOLERANCE))
            qt={(r["gap_frames"],r["background"]):r for r in b["rows"]
                if r["family"]=="quarter" and r["dt_ms"]==dt and r["wavelength"]==w}
            nod=qt[0,.5]["D_phase"]
            if any(threshold_cmp(orientation * v / peak, .1) < 0 for v in nod):
                raise ValueError("Weak oriented no-gap development reference")
            for k in GAP_FRAMES:
                period_frames = 4 * (2 + k)
                expected_window = period_frames * math.ceil(272 / period_frames)
                for label,level in (("dark",0.),("gray",.5),("light",1.)):
                    row = qt[k,level]
                    if row["scored_frames"] != expected_window or qt[0,.5]["scored_frames"] != 272:
                        raise ValueError("Unexpected development scoring window")
                    gap = row["D_phase"]
                    if len(gap) != len(nod) or len(gap) != len(PHASES[:2]):
                        raise ValueError("Missing development phase")
                    ratios=[v/v0 for v,v0 in zip(gap,nod)]
                    shared=mean(ratios)
                    gap_predictions.append(dict(dt_ms=dt,wavelength=w,level=label,
                        gap_frames=k,gap_ms=1000*k/b["display_hz"],scored_frames=expected_window,
                        role="primary" if k==4 else "secondary",
                        reference_peak_raw=peak,reference_no_gap_D=mean(nod),
                        reference_gap_D=mean(gap),reference_gap_D_phase=gap,
                        reference_no_gap_D_phase=nod,reference_fraction_peak=orientation*mean(gap)/peak,
                        reference_phase_ratios=ratios,predicted_gap_to_no_gap_by_phase=[shared]*len(PHASES)))
    return dict(version=3,development_model=c["model"],development_checkpoint_sha256=c["checkpoint_sha256"],
                input_sha256={p.name:digest(p) for p in (contrast_path,brightness_path)},
                independent_model_ids=[f"{n:03d}" for n in range(1,50)],descriptive_model_ids=[f"{n:03d}" for n in range(50)],
                development_phases_turns=PHASES[:2],prospective_phases_turns=PHASES,
                gains=GAINS,relative_carriers=FACTORS,primary={"dt_ms":20,"wavelength":12},
                paired_interpretation_steps_ms=[20,5],sensitivity_steps_ms=[10],replication_wavelength=16,
                paired_endpoints=["subquadratic","approximately_linear","gray_gap_80ms"],
                paired_clock_outcomes=CLOCK_OUTCOMES,
                paired_clock_accounting="Apply the outcome categories to each member at wavelength 12; also tabulate wavelength 16 separately. Missing, weak or unstable at either step is unscorable for pairing. Report the five counts, each step's successes and their intersection, all over the same 49 independent members, with eligible counts and 95% Wilson intervals. A majority for any specific two-clock interpretation requires at least 25 members in that same paired category. Marginal majorities on both steps do not establish a paired majority. Conclusions concern these two discrete implementations with fixed weights.",
                endpoint_rule={"executable":"pilot/c3_endpoint.py","tests":"pilot/test_c3_endpoint.py",
                    "precedence":"The scoring code in the final pre-acquisition protocol amendment governs a disagreement with the prose.",
                    "epsilon":EPS,"boundary_policy":"Compare in peak-normalized response, matched no-gap ratio or exponent units as applicable. Values within the closed epsilon band have boundary status. Inclusive inequalities accept them; strict inequalities reject them. Record each member's distance to its closest applicable threshold. Frequencies, registered schedule coordinates and integer counts are exact design values."},
                acquisition_failures="Acquire with FlyVis 1.2.0 NetworkView/Network.simulate on CPU. Log every attempt and its count. Retry a technical interruption with identical inputs until completion. A deterministic out-of-band, weak-control, invalid-orientation, nonfinite or unstable result is final and unscorable even if a trial mean is finite. Preserve its reason.",
                approximate_linearity_endpoint={"inclusive_exponent_bounds":list(NEAR_LINEAR),
                    "all_three_carriers_required":True,"development_eligible_measured_count":len(reference_exponents),
                    "development_measured_full_range_min":min(reference_exponents),
                    "development_measured_full_range_max":max(reference_exponents),
                    "point_forecast_absolute_tolerance":POINT_TOLERANCE,
                    "distinction":"Evaluate closeness to 1 and agreement with each unrounded point prediction separately. All three slopes must be in [0.70, 1.30] for approximate linearity; all three must independently lie within +/-0.30 of the corresponding forecast to count as point-accurate. Apply the same control, eligibility and denominator rules to each score."},
                registered_gap_frames=list(GAP_FRAMES),primary_gap_frames=4,secondary_gap_frames=[2,8],
                secondary_gap_protocol="Report phase-specific D, D/tuning peak and D divided by matched-phase K=0 for every gap, wavelength, step and background, plus descriptive sign and size counts. All use the original 272-frame no-gap anchor. Scored gap windows are whole four-position cycles covering at least 272 frames. Only K=4 enters the primary endpoint; report every secondary gap even if it gives a stronger reversal.",
                no_gap_window_frames=272,k4_gap_window_frames=288,gap_frames=4,on_frames=2,
                adaptation_frames=136,display_hz=50,gray_pre_s=1,
                calibration_grid_hz=sorted(GRID),peak_grid_hz=PEAK_GRID,
                peak_rule="Use only sampled 0 < f <= 12 Hz, including 12 Hz. Orient each setting by the common 2-Hz control sign, requiring every oriented anchor phase divided by the positive in-band peak to exceed the zero band. Select the largest phase-mean oriented constant-gain response, choosing the lowest frequency in an exact tie. Knots above 12 Hz remain available for calibration interpolation.",
                contrast_protocol="Same .37 maximum amplitude and fixed .5 background, eight positive gains, fixed wavelength and frequency. Fit OLS of ln(phase-mean oriented D) against ln(gain). Apply the setting-specific 2-Hz orientation multiplier to every phase before checking positivity and taking the phase mean. Every oriented D must be finite and positive beyond the zero band in tuning-peak units. Window nearest integer frame to the first complete carrier-cycle count covering at least 272 frames.",
                contrast_endpoint="All three slopes strictly below 1.5; each carrier and gain-11/32 control must pass gates. Out-of-band or failed conditions cannot count as positive.",
                gap_endpoint="At all four phases gray ratio < -0.10, dark and light each > -0.10, and each exceeds gray ratio by at least 0.05. A ratio within epsilon of the strict -0.10 boundary is a scored failure for the relevant background. A difference within epsilon of the inclusive +0.05 separation passes that comparison. The denominator is the oriented same-phase no-gap control, the same physical movie for all three colors. Orient the numerator with the same sign. Report each raw signed D, peak-scaled D, phase ratio and sign separately.",
                control_rule="Finite stable calibration and oriented reference (gain 11/32 at each fitted carrier, or no-gap for gap probe) strictly positive and at least 0.10 of the positive tuning peak at all four phases. Scaled contrast carriers above 12 Hz are diagnostic and prevent success on the all-three primary contrast endpoint. Candidate failures remain in accounting. Quarter-step pulses are targeted mechanistic diagnostics with broad spectra.",
                nuisance="Hold background 0.5, spatial phase, central readout, scored window, adaptation and mirror pairing fixed within each contrast series. For gap conditions change only uniform intermediate-frame level; report dark/gray/light and no-gap regardless of outcome. Raw membrane T4b/T5b minus T4a/T5a opponent is primary; subtypes and secondary readouts descriptive.",
                forecast_scope="Same point forecast for each independent member at a matched relative carrier; the gap ratio multiplies that member's measured no-gap control at the same phase. Reference raw values are descriptive for 000 only. Compare errors, signs and effects on each held-out member separately.",
                majority_criterion="For each endpoint separately more than half of all 49 independent identifiers at primary step/wavelength. Report overlap separately, per-eligible fractions, and the full n/50 including development as descriptive. Report successes S, scored failures and unavailable U with reasons. The possible success range is [S,S+U]. A majority requires S >= 25. Non-reproduction in a majority requires S+U <= 24. Otherwise majority status is unresolved.",
                majority_threshold=25,wilson_rule="Two-sided 95% Wilson score intervals. Use the lower limit at S and the upper limit at S+U, both with denominator 49. The majority criterion requires the lower limit to exceed 0.5; a minority requires the upper limit to fall below 0.5 even if every unavailable member passes. Otherwise the interval result is inconclusive. Finite released ensemble is descriptive; no neuron, phase or trial is an independent network.",
                minimum_count_with_wilson_lower_above_half=min(n for n in range(50) if wilson(n,49)[0]>.5),
                maximum_count_with_wilson_upper_below_half=max(n for n in range(50) if wilson(n,49)[1]<.5),
                contrast_forecasts=slope_predictions,gap_forecasts=gap_predictions)


def latex(d):
    ct=d["contrast_forecasts"]
    gp=d["gap_forecasts"]
    bounds=d["approximate_linearity_endpoint"]
    sec=[r"\section{Prospective ensemble predictions}\label{sec:prospective}",
         r"Checkpoint 000 supplied the stimulus choices and numerical reference values. The independent evaluation set consists of the other 49 released checkpoints, 001 through 049. We count each model once per endpoint. We fix 20~ms and wavelength 12 as the primary setting, wavelength 16 as a replication, 5~ms as a registered paired comparison and 10~ms as a sensitivity setting. The spatial phases are 0.137, 0.419, 0.631 and 0.883 turns, each presented in both directions.",
         r"\paragraph{Contrast dependence.} At each wavelength and integration step, use the oriented phase-mean opponent response to a constant-gain grating to select its maximum over sampled frequencies $0<f\leq12$~Hz, including 12~Hz. The lowest-frequency maximizer wins a tie. Set three carriers at $0.5$, $1$ and $1.5$ times that peak. For each, fit ordinary least squares to the logarithm of the phase-mean oriented opponent response against the logarithm of gain across all eight fixed positive amplitudes. Multiply every phase response by the common sign of the 2-Hz controls before testing positivity or taking the mean. Require a positive oriented response at every amplitude and phase, and a matched gain-$11/32$ control of at least $10\%$ of the positive tuning peak at every phase. A carrier above 12~Hz is diagnostic. Our primary subquadratic prediction requires a slope strictly below 1.5 at each of the three eligible carriers. We use an absolute boundary tolerance of $10^{-6}$ in the units of each score: tuning-peak fractions, same-phase no-gap ratios or exponents. Values within this distance of a boundary take its classification, including both ends of the tolerance band. Thus the strict 1.5 threshold fails at the boundary.",
         fr"The distinct two-sided endpoint for approximate linearity requires all three eligible slopes in $[{NEAR_LINEAR[0]:.2f},{NEAR_LINEAR[1]:.2f}]$, including the limits. In development, {bounds['development_eligible_measured_count']} eligible full-range slopes lay between {bounds['development_measured_full_range_min']:.3f} and {bounds['development_measured_full_range_max']:.3f}. The fixed band allows differences among checkpoints while ruling out slopes far from unity in either direction. To score the numerical predictions separately, require all three absolute differences from the unrounded point forecasts to be at most {POINT_TOLERANCE:.2f} exponent units. Record a missing or ineligible slope as unscorable.",
         r"\paragraph{Gap dependence.} Keep the display at 50~Hz and hold each grating position for two frames before advancing a quarter cycle. Insert four uniform frames at level 0, $1/2$ or 1. Let $q_b=D_{K=4,b}/D_{K=0}$ at each phase, using the oriented responses for both numerator and denominator. The oriented no-gap control must be positive and reach at least $10\%$ of the peak at each phase. Also present two and eight intervening frames (40 and 160~ms) as secondary conditions at each wavelength and all three update steps. All intervals use the same phase-matched no-gap anchor. Score complete four-position cycles covering at least 272 display frames. The 80-ms endpoint alone determines the primary result. Our predicted gray-gap reversal requires $q_{\rm gray}<-0.10$, both extreme-background ratios above $-0.10$, and each extreme ratio at least 0.05 greater than the gray ratio, at all four phases. At the strict $-0.10$ boundary the endpoint fails. The inclusive 0.05 separation accepts its boundary. We also report dark and light signs, raw responses and responses relative to the tuning peak. The stepped movies have broad temporal spectra and constitute a separate test of the effect of background luminance.",
         r"\paragraph{Frozen numerical forecasts.} We linearly interpolate checkpoint 000's eligible full-range exponents in physical carrier frequency, then assign those predictions at the corresponding peak-relative frequencies of each target model. For the gap, we apply the reference phase-mean ratio at each target phase, multiplying it by that target model's measured no-gap response. This gives a testable raw prediction conditional on one control. Checkpoint 000 measured two of the four target phases. The constant-ratio projection makes an explicit prediction for the two additional phases.",
         r"\begin{table}[htbp]\centering\small",
         r"\caption{Development-derived point forecasts for each independent checkpoint. Slope columns use the specified multiples of its own tuning peak. Each numerical slope has an inclusive absolute tolerance of $0.30$ in exponent units; comparison uses its unrounded value. Gap columns give percentages of the matched no-gap response. The development peaks and interpolation brackets are deposited.}\label{tab:prospective-probe}",
         r"\begin{tabular}{rr rrr rrr}\toprule",
         r" & & \multicolumn{3}{c}{Contrast exponent} & \multicolumn{3}{c}{80-ms gap (\% of no gap)} \\",
         r"Step (ms)&Wavelength&$0.5\times$&$1\times$&$1.5\times$&Dark&Gray&Light\\\midrule"]
    for dt in (20,10,5):
        for w in (12,16):
            cs=[r["predicted_full_range_exponent"] for r in ct if r["dt_ms"]==dt and r["wavelength"]==w]
            gs=[100*r["predicted_gap_to_no_gap_by_phase"][0] for r in gp if r["dt_ms"]==dt and r["wavelength"]==w and r["gap_frames"]==4]
            sec.append(f"{dt} & {w} & "+" & ".join(f"{s:.2f}" for s in cs)+" & "+
                       " & ".join(f"\u0024{s:+.1f}\u0024" for s in gs)+r" \\")
    sec += [r"\bottomrule\end{tabular}\end{table}",
            r"\paragraph{Paired model steps.} Classify each independent checkpoint at the two registered steps (20 and 5~ms) for each of the two contrast criteria and the 80-ms gray-gap criterion. Passing both supports persistence with those weights across the two tested updates. Passing only at 20~ms identifies a property confined to the configured map in this comparison. Passing only at 5~ms identifies a property confined to the finer update. Two scorable failures show absence at both tested steps. A missing or ineligible step is reported separately. Tabulate paired counts on the fixed denominator of 49, including the same-member intersection. A majority claim for a particular paired outcome requires 25 members with that outcome. The analysis makes no continuous-time or physiological convergence claim.",
            r"\paragraph{Network denominators.} We predict a majority of the 49 independent models for each primary endpoint separately. A numerical majority requires at least 25. We report their overlap, the eligible denominator for each probe, and the descriptive result over all 50 models including 000. With $S$ observed successes and $U$ unavailable networks, the possible count ranges from $S$ to $S+U$. We conclude that the endpoint fails to reproduce in a majority only if $S+U\leq24$. For each member, report the reason for an unavailable endpoint and the distance to the nearest applicable threshold where measurable. Replication and sensitivity settings receive separate counts.",
            f"Two-sided 95\\% Wilson score intervals describe the released model set. With 49 independent identifiers, a lower bound above one half requires at least {d['minimum_count_with_wilson_lower_above_half']} successes. We evaluate the upper bound at $S+U$ successes; it falls below one half only when $S+U$ is at most {d['maximum_count_with_wilson_upper_below_half']}. An interval crossing one half leaves the majority claim unresolved by that criterion. Phase presentations and neurons do not enter the network denominator.",
            r"The versioned file \texttt{pilot/predictions/probe-forecasts.json} records the numerical predictions, expected phases, denominators, conditions and development-file digests. The frozen scorer \texttt{pilot/c3\_endpoint.py} specifies boundary outcomes and reports per-member results. The release protocol identifies the commit containing these forecasts before ensemble acquisition. The evaluation records the original C1 commit, the subsequent protocol amendment and its externally dated receipt as specified in the release status."]
    return "\n\n".join(sec[:6])+"\n\n"+"\n".join(sec[6:-4])+"\n\n"+"\n\n".join(sec[-4:])+"\n"


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contrast",type=Path,default=root/"pilot/results/probe-contrast.json")
    p.add_argument("--brightness",type=Path,default=root/"pilot/results/probe-brightness.json")
    p.add_argument("--json",type=Path,default=root/"pilot/predictions/probe-forecasts.json")
    p.add_argument("--tex",type=Path,default=root/"paper/prospective.tex")
    args=p.parse_args()
    d=forecasts(args.contrast,args.brightness)
    args.json.parent.mkdir(exist_ok=True)
    args.json.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
    args.tex.write_text(latex(d))


if __name__=="__main__":
    main()
