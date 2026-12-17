"""B4 wavelength and gap holdouts for the quarter-step family of checkpoint 000."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

LEVELS = (0., .5, 1.)
GAPS = (1, 2, 4, 8)
METHODS = ("specific", "pooled", "no_change", "zero")
SPLITS = ("wavelength", "wavelength_and_gap")
SIGNS = (.5, .5, -.5, -.5)


def vectors(row):
    """Return phase by [opponent,T4b,T5b,T4a,T5a], reconstructed from directions."""
    out = []
    for n, (pos, neg) in enumerate(row["mean_cell_activity"]):
        odd = [(right-left)/2 for right,left in zip(pos,neg)]
        score = math.fsum(s*x for s,x in zip(SIGNS,odd))
        if abs(score-row["D_phase"][n])>1e-12:
            raise ValueError("Inconsistent mirror difference")
        out.append([score]+odd)
    return out


def predict(source, target_anchor, gap, level, split):
    """Only source gap responses and the target no-gap response enter this function."""
    source_anchor = source[(0,.5)]
    if min(v[0] for v in source_anchor+target_anchor)<=0:
        raise ValueError("A positive no-gap opponent calibration is required")
    weights = [(gap,1.)] if split=="wavelength" else [(2,2/3),(8,1/3)]
    results = {}
    for mode in METHODS:
        values = []
        for phase, (src,tgt) in enumerate(zip(source_anchor,target_anchor)):
            if mode=="no_change":
                p=tgt.copy()
            elif mode=="zero":
                p=[0.]*len(tgt)
            else:
                levels=[level] if mode=="specific" else LEVELS
                p=[]
                for i in range(len(tgt)):
                    diff=math.fsum(w*mean(source[k,b][phase][i]-src[i] for b in levels) for k,w in weights)
                    p.append(tgt[i]+tgt[0]*diff/src[0])
            if abs(p[0]-math.fsum(c*x for c,x in zip(SIGNS,p[1:])))>1e-12:
                raise ValueError("Opponent prediction inconsistent with subtype predictions")
            values.append(p)
        results[mode]=values
    return results


def metrics(rows, mode, component):
    errors,relative=[],[]
    signs=actual_neg=pred_neg=true_pos=0
    for row in rows:
        p=row["predictions"][mode]
        o=row["observed"]
        for phase in range(2):
            error=p[phase][component]-o[phase][component]
            errors.append(error)
            relative.append(error/row["no_gap_opponent"][phase])
        signs+=all(p[j][component]*o[j][component]>0 for j in range(2))
        actual=all(x[component]<0 for x in o)
        pred=all(x[component]<0 for x in p)
        actual_neg+=actual
        pred_neg+=pred
        true_pos+=actual and pred
    return dict(n_conditions=len(rows),n_phase_responses=len(errors),raw_mae=mean(map(abs,errors)),
                normalized_mae=mean(map(abs,relative)),raw_rmse=math.sqrt(mean(e*e for e in errors)),
                normalized_rmse=math.sqrt(mean(e*e for e in relative)),sign_correct_both_phases=signs,
                true_both_negative=actual_neg,predicted_both_negative=pred_neg,true_positive=true_pos)


def analyze(path):
    data=json.loads(path.read_text())
    if data["cell_order"]!=["T4b","T5b","T4a","T5a"] or data["directions"]!=[1,-1]:
        raise ValueError("Unexpected axes")
    qt={}
    for r in data["rows"]:
        if r["family"]=="quarter":
            key=(r["dt_ms"],r["wavelength"],r["gap_frames"],r["background"])
            if key in qt:
                raise ValueError("Duplicate condition")
            qt[key]=vectors(r)
    components=["D"]+data["cell_order"]
    out=[]
    for split in SPLITS:
        for dt in (5,10,20):
            for src,tgt in ((12,16),(16,12)):
                source={(k,b):v for (step,w,k,b),v in qt.items() if step==dt and w==src
                        and (split=="wavelength" or k in (0,2,8))}
                anchor=qt[dt,tgt,0,.5]
                for k in GAPS if split=="wavelength" else (4,):
                    for b in LEVELS:
                        predictions=predict(source,anchor,k,b,split)
                        out.append(dict(split=split,dt_ms=dt,source_wavelength=src,target_wavelength=tgt,
                                        gap_frames=k,background=b,no_gap_opponent=[p[0] for p in anchor],
                                        observed=qt[dt,tgt,k,b],predictions=predictions))
    summary={}
    for split in SPLITS:
        subset=[r for r in out if r["split"]==split]
        summary[split]={name:{mode:metrics(subset,mode,i) for mode in METHODS}
                        for i,name in enumerate(components)}
    return dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),model=data["model"],
                phases_turns=data["phases_turns"],components=components,
                no_gap_scale="positive opponent D at same step, wavelength and phase",summary=summary,rows=out)


def section(d):
    sm=d["summary"]
    modes={"specific":"Brightness-specific","pooled":"Pooled brightness","no_change":"No change from no gap","zero":"Zero directional signal"}
    head=[r"\subsection{Predicting a response at a second spatial wavelength}\label{sec:interaction-validation}",
          r"We asked whether measurements at one spatial wavelength predict the quarter-step response at another. We used wavelengths 12 and 16 in turn as the source and target, keeping the integration step and initial phase fixed. The only measurement supplied at the target wavelength was the corresponding no-gap response. These are retrospective splits of the deterministic checkpoint-000 measurements. The two directions of the split reuse the same wavelengths.",
          r"For each subtype or opponent readout $Y$, let $D_0>0$ denote the opponent response without a gap. At the source wavelength we measured $(Y_{K,b}-Y_0)/D_0$ for gap length $K$ and uniform level $b$. To predict the target response we multiplied this change by the target $D_0$ and added its measured $Y_0$. Using the common opponent scale avoids division by small subtype responses. For the opponent readout the rule reduces to applying the source ratio $D_{K,b}/D_0$ to the target no-gap response. A brightness-invariant comparison averages the source changes across dark, gray and light frames. Two further comparisons use the target no-gap response unchanged or set the directional response to zero.",
          r"The wavelength split used all four positive gap lengths at the source. The joint split omitted the 80-ms gap at both wavelengths and used the two neighboring gap lengths, 40 and 160~ms, to interpolate linearly at 80~ms for each background. The error analysis compares each prediction to its held-out phase response in raw activity units and as a fraction of the target no-gap opponent response."]
    lines=[r"\begin{table}[htbp]\centering\small",r"\caption{Held-out quarter-step predictions. Mean absolute errors (MAE) average over phases and conditions. The last column counts conditions in which the predicted sign equals the observed sign at both phases. A zero prediction has no strict sign.}\label{tab:interaction-validation}",
           r"\begin{tabular}{llrrr}\toprule",r"Withheld & Predictor & Raw MAE & Normalized MAE & Sign matches \\\midrule"]
    for split,label in zip(SPLITS,("Wavelength","Wavelength and 80-ms gap")):
        for m in METHODS:
            s=sm[split]["D"][m]
            lines.append(f"{label} & {modes[m]} & {s['raw_mae']:.4f} & {s['normalized_mae']:.3f} & "
                         +f"{s['sign_correct_both_phases']}/{s['n_conditions']}"+r" \\")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    head.append("\n".join(lines))
    gray=[r for r in d["rows"] if r["split"]=="wavelength_and_gap" and r["background"]==.5]
    a=sum(all(p[0]<0 for p in r["observed"]) for r in gray)
    h=sum(all(p[0]<0 for p in r["predictions"]["specific"]) for r in gray)
    def ratio(r,field):
        return 100*mean(x[0]/y for x,y in zip(field,r["no_gap_opponent"]))
    pred=[ratio(r,r["predictions"]["specific"]) for r in gray]
    act=[ratio(r,r["observed"]) for r in gray]
    head.append(f"The withheld gray 80-ms condition gave a negative response at both phases in {a} of the {len(gray)} clock--wavelength settings. Brightness-specific interpolation predicted both phases negative in {h} of them. Its predicted phase-mean relative responses spanned "
                +f"\u0024{min(pred):+.1f}\\%\u0024 to \u0024{max(pred):+.1f}\\%\u0024, against \u0024{min(act):+.1f}\\%\u0024 to \u0024{max(act):+.1f}\\%\u0024 measured. "
                +"A direct measurement of the same interval at another wavelength and an estimate from neighboring gap lengths therefore provide different information.")
    wl=sm["wavelength"]["D"]
    mixed=sm["wavelength_and_gap"]["D"]
    head.append(rf"At a previously measured gap length (Table~\ref{{tab:interaction-validation}}), keeping brightness separate reduced mean absolute error from {wl['pooled']['normalized_mae']:.3f} to {wl['specific']['normalized_mae']:.3f} in no-gap response units. For an unseen 80-ms interval the zero-response comparison had a lower normalized error ({mixed['zero']['normalized_mae']:.3f}) than interpolation ({mixed['specific']['normalized_mae']:.3f}). The zero comparison cannot predict a directional sign.")
    vals=[sm["wavelength_and_gap"][name]["specific"]["raw_mae"] for name in d["components"][1:]]
    head.append("For the joint holdout, the raw subtype MAEs of brightness-specific interpolation were "
                +", ".join(rf"$\mathrm{{{name}}}$ {v:.4f}" for name,v in zip(d["components"][1:],vals))
                +". The phase predictions, both source--target directions and all comparison errors accompany the code. This calibrated description concerns the tested quarter-step stimulus family and leaves the contributing synapses unidentified.")
    return "\n\n".join(head)+"\n"


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path,required=True)
    cli.add_argument("--json",type=Path,required=True)
    cli.add_argument("--tex",type=Path,required=True)
    args=cli.parse_args()
    d=analyze(args.input)
    args.json.write_text(json.dumps(d,indent=1,allow_nan=False)+"\n")
    args.tex.write_text(section(d))


if __name__=="__main__":
    main()
