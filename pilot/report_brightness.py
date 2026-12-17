"""Extend the B3 uniform-frame report with phase signs and effects relative to no gap."""
import argparse
import hashlib
import json
from pathlib import Path

import math

LEVELS = (0., .5, 1.)
SETTINGS = [(step, wave) for step in (20, 10, 5, 2.5, 1.25) for wave in (12, 16)]


def refinement_rows(archived, refinement, reference, public, step):
    for key in ("model", "checkpoint_sha256", "display_hz", "adaptation_frames", "gray_s",
                "directions", "phases_turns", "cell_order", "amplitude"):
        if archived[key] != refinement[key]:
            raise ValueError(f"Different quarter-step metadata at {key}")
    if (public["model"] != refinement["model"] or refinement["dt_ms"] != step
            or public["dt_ms"] != step or not public["passed"]
            or public["checkpoint_sha256"] != refinement["checkpoint_sha256"]
            or public["backend"]["simulator"] != "flyvis.network.Network.simulate"
            or public["reference_sha256"] != hashlib.sha256(reference.read_bytes()).hexdigest()):
        raise ValueError("Public-API verification disagrees with the new measurement file")
    gaps = [(0,.5), (4,.5)]
    if step == 2.5:
        gaps.extend([(4,0.), (4,1.)])
    expected = {(w,k,b) for w in (12,16) for k,b in gaps}
    replay = {(r["wavelength"], r["gap_frames"]):r for r in public["rows"]}
    if len(public["rows"]) != 4 or set(replay) != {(w,k) for w,k,b in expected if b == .5}:
        raise ValueError("Incomplete public replay")
    rows = refinement["rows"]
    if len(rows) != len(expected) or {(r["wavelength"],r["gap_frames"],r["background"]) for r in rows} != expected:
        raise ValueError("Invalid quarter-step refinement coverage")
    for r in rows:
        if (r["dt_ms"] != step or r["family"] != "quarter" or
                r["scored_frames"] != (272 if r["gap_frames"] == 0 else 288)):
            raise ValueError("Unexpected condition or scoring window")
        if r["background"] == .5:
            check = replay[r["wavelength"], r["gap_frames"]]
            if check["scored_updates"] != r["scored_frames"] * round(1000 / (step * archived["display_hz"])):
                raise ValueError("Inconsistent replay duration")
            error = max(abs(a-b) for a,b in zip(check["D_phase"], r["D_phase"]))
            if len(check["D_phase"]) != 2 or not error <= 2e-5 or error != check["max_opponent_error"]:
                raise ValueError("Inconsistent public-API readout")
        for i, (right, left) in enumerate(r["mean_cell_activity"]):
            d = sum(a * (b-c) for a,b,c in zip((.25,.25,-.25,-.25), right, left))
            if not math.isclose(d, r["D_phase"][i], rel_tol=0, abs_tol=2e-12):
                raise ValueError("Inconsistent mirror-odd subtype readout")
        if not math.isclose(r["D"], sum(r["D_phase"])/2, rel_tol=0, abs_tol=2e-12):
            raise ValueError("Inconsistent phase-average readout")
    return rows


def extend(data, tex, refinement_path, public_path, fine_path, fine_public_path):
    obj = json.loads(data.read_text())
    refinement = json.loads(refinement_path.read_text())
    public = json.loads(public_path.read_text())
    fine = json.loads(fine_path.read_text())
    fine_public = json.loads(fine_public_path.read_text())
    rows = obj["rows"] + refinement_rows(obj, refinement, refinement_path, public, 2.5)
    rows += refinement_rows(obj, fine, fine_path, fine_public, 1.25)
    qt = {(r["dt_ms"],r["wavelength"],r["gap_frames"],r["background"]):r
          for r in rows if r["family"]=="quarter"}
    for r in fine["rows"]:
        coarser = qt[2.5, r["wavelength"], r["gap_frames"], r["background"]]
        if r["input_sha256"] != coarser["input_sha256"]:
            raise ValueError("Different movies across the two refinements")
    if obj["display_hz"] != 50 or len(obj["phases_turns"]) != 2:
        raise ValueError("Unexpected display rate or number of phases")
    for dt, wave in SETTINGS:
        expected_levels = (.5,) if dt == 1.25 else LEVELS
        if any((dt,wave,4,b) not in qt for b in expected_levels):
            raise ValueError("Missing quarter-step condition")
    paragraphs = [
        r"\subsection{Uniform luminance and apparent motion}\label{sec:brightness-probe}",
        r"For each deposited gain we compared contrast modulation $I=1/2+0.37g_n\cos\theta$ with whole-frame modulation $I=g_n(1/2+0.37\cos\theta)$. The moving harmonic is identical. The spatially uniform term changes from $1/2$ to $g_n/2$, whose time average is $11/64$. These trials change both the background level and its time course. Each gain has a constant control under the same convention and scoring duration."
    ]
    for dt in (10,20):
        a={(r["family"],r["scene"],r["gain_name"]):r for r in rows
           if r["dt_ms"]==dt and r["wavelength"]==12 and r["gain_name"]!="constant"}
        pairs=[(r,a["luminance",scene,name]) for (family,scene,name),r in a.items() if family=="contrast"]
        count=sum(all(x*y>0 for x,y in zip(p["D_phase"],q["D_phase"])) for p,q in pairs)
        ratios=[abs(q["D"]/p["D"]) for p,q in pairs]
        paragraphs.append(f"At {dt}~ms and wavelength 12, both phase-specific signs agreed between the luminance conventions in {count} of {len(pairs)} conditions. The ratio of absolute phase-averaged directional responses ranged from {min(ratios):.3g} to {max(ratios):.3g}.")
    paragraphs.append(r"In a full strobe, a drifting grating appeared for one frame in every two, three or six. All intervening frames had uniform luminance 0, $1/2$ or 1. For apparent motion we held each grating position for two frames, inserted $K$ uniform frames, and advanced its spatial phase by a quarter cycle. The scoring window covered whole cycles of each periodic envelope or stepped pattern. Table~\ref{tab:quarter-brightness} gives the signed quarter-step responses. The released data include the two mirror presentations, two phases and four central subtype means for each condition.")
    raw = [r"\begin{table}[htbp]\centering\small",
           r"\caption{Raw signed quarter-step responses on checkpoint 000. Each entry is the phase mean of the opponent mirror difference $D$. Wavelength is in projected column steps. With no gap the backgrounds generate the same movie. The last three columns use four intervening frames (80~ms). Dashes mark unmeasured conditions.}\label{tab:quarter-brightness}",
           r"\begin{tabular}{rrrrrr}\toprule",
           r"Step (ms) & Wavelength & No gap & Dark & Gray & Light \\\midrule"]
    for dt,wave in SETTINGS:
        values = [qt[dt,wave,0,.5]] + [qt.get((dt,wave,4,b)) for b in LEVELS]
        entries = ["---" if row is None else f"\u0024{row['D']:+.4f}\u0024" for row in values]
        raw.append(f"{dt} & {wave} & "+" & ".join(entries)+r" \\")
    raw.append(r"\bottomrule\end{tabular}\end{table}")
    paragraphs.append("\n".join(raw))
    q=qt[10,12,4,.5]
    types=obj["cell_order"]
    cells=[math.fsum(seq)/len(seq) for seq in zip(*q["subtype_mirror_phase"])]
    paragraphs.append(r"At 10~ms and wavelength 12, the gray-gap mirror differences before the opponent subtraction were "
                      +", ".join(rf"$\mathrm{{{c}}}$ " + f"\u0024{s:+.4f}\u0024" for c,s in zip(types,cells))
                      +". These are directional activity differences averaged across the central cells of each subtype.")
    first="\n\n".join(paragraphs)
    note = ("The uniform frames change the response while preserving the moving spatial harmonic. "
            "This tests the predictor based on directional tuning and harmonic power. "
            "Spatial averaging over a finite region and sampling two phases can leave cross terms "
            "between the uniform and grating components in a more general second-order model.")
    extra = [r"\paragraph{Effect relative to a quarter step with no gap.}",
             "We divided the phase-averaged signed response with an 80-ms gap by its no-gap counterpart "
             "at the same wavelength and integration step. The accompanying phase counts retain small negative "
             "responses that would otherwise look similar to zero after rounding.",
             r"\begin{table}[htbp]\centering\small",
             r"\caption{Eighty-millisecond quarter-step gap. The entries give the raw signed readout as a percentage of the no-gap response. Parentheses give the number of phases with a negative mirror difference, out of two. Dashes mark unmeasured conditions.}\label{tab:quarter-brightness-fraction}",
             r"\begin{tabular}{rr rrr}\toprule",
             r"Step (ms) & Wavelength & Dark & Gray & Light \\\midrule"]
    for dt, wave in SETTINGS:
        control = qt[dt,wave,0,.5]["D"]
        if control <= 0:
            raise ValueError("No-gap orientation required for relative comparison")
        vals=[]
        for level in LEVELS:
            if dt == 1.25 and level != .5:
                vals.append("---")
                continue
            r=qt[dt,wave,4,level]
            vals.append(f"\u0024{100*r['D']/control:+.1f}\u0024 ({sum(x<0 for x in r['D_phase'])})")
        extra.append(f"{dt} & {wave} & "+" & ".join(vals)+r" \\")
    extra += [r"\bottomrule\end{tabular}\end{table}",note]
    changes, limits = [], []
    for w in (12, 16):
        steps = (10, 5, 2.5, 1.25)
        for dt in steps:
            if min(qt[dt,w,0,.5]["D_phase"]) <= 0:
                raise ValueError("Nonpositive phase-specific no-gap reference")
            if not all(x < 0 if dt >= 5 else x > 0 for x in qt[dt,w,4,.5]["D_phase"]):
                raise ValueError("Gray-gap responses have unexpected signs")
        ratios = [100*qt[dt,w,4,.5]["D"]/qt[dt,w,0,.5]["D"] for dt in steps]
        delta = [b-a for a,b in zip(ratios, ratios[1:])]
        changes.append(f"{delta[0]:.1f}, {delta[1]:.1f} and {delta[2]:.1f}")
        limits.append(2*ratios[-1] - ratios[-2])
    updates = [round(1000 / (obj["display_hz"] * f["dt_ms"])) for f in (refinement, fine)]
    max_error = max(r["max_opponent_error"] for check in (public, fine_public) for r in check["rows"])
    exponent = math.floor(math.log10(max_error)) if max_error else 0
    extra.append(r"At both phases and wavelengths the gray-gap response changed from negative at 5~ms to positive at 2.5~ms "
                 r"and remained positive at 1.25~ms. "
                 rf"The two refinements used the same 50-Hz movies with {updates[0]} and {updates[1]} Euler updates "
                 r"per frame, respectively. Replaying the gray and no-gap movies with the public FlyVis "
                 r"simulator at both steps gave a maximum phase-specific discrepancy of "
                 + rf"${max_error/10**exponent:.2f}\times 10^{{{exponent}}}$ activity units.")
    extra.append(r"Let $R_h$ be the gray-gap percentage in Table~\ref{tab:quarter-brightness-fraction} "
                 r"for step $h$ in milliseconds. As we halved the step from 10 to 1.25~ms, "
                 + f"successive increases were {changes[0]} percentage points at wavelength 12 "
                 + f"and {changes[1]} at wavelength 16. "
                 + r"This approximate halving is consistent with first-order convergence. "
                 + r"Linear extrapolation $2R_{1.25}-R_{2.5}$ suggests a positive small-step limit "
                 + rf"(${limits[0]:+.1f}\%$ and ${limits[1]:+.1f}\%$, respectively). "
                 + "The finite sequence alone cannot establish the limiting sign.")
    ref = {(r["scene"],r["period"],r["background"]):r for r in rows if r["dt_ms"]==10 and
           r["wavelength"]==12 and r["family"]=="strobe"}
    extra.append("For the out-of-band fast diagnostic at 10 ms and wavelength 12, "
                 + f"{sum(all(v<0 for v in ref['B',p,b]['D_phase']) for p in (2,3) for b in LEVELS)} "
                 "of 6 combinations of strobe periods two and three with a uniform gap gave negative responses at both phases. "
                 "For period six, the corresponding phase-averaged mirror differences were "
                 +", ".join(f"\u0024{ref['B',6,b]['D']:+.4f}\u0024" for b in LEVELS)
                 +" for dark, gray and light frames, respectively.")
    tex.write_text(first+"\n"+"\n".join(extra)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--tex",required=True,type=Path)
    results = Path(__file__).parent/"results"
    parser.add_argument("--refinement", type=Path, default=results/"quarter-refinement-2p5ms.json")
    parser.add_argument("--public-api", type=Path, default=results/"quarter-refinement-public-api.json")
    parser.add_argument("--fine-refinement", type=Path, default=results/"quarter-refinement-1p25ms.json")
    parser.add_argument("--fine-public-api", type=Path, default=results/"quarter-refinement-1p25ms-public-api.json")
    args=parser.parse_args()
    extend(args.data, args.tex, args.refinement, args.public_api, args.fine_refinement, args.fine_public_api)
