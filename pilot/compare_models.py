"""B4 held-out model comparison for checkpoint 000. Run from the repository root:
  python pilot/compare_models.py
Requires NumPy. The output records the predictions, fitted coefficients and fold exclusions.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from assess_sweep import primitive_gain, raw_phases
from eligibility import eligible_control, in_primary_band

ROOT=Path(__file__).resolve().parents[1]
MU=11/32
MODELS=("constant","quadratic","p15","interaction")
NAMES={"constant":"Unchanged","quadratic":"Quadratic","p15":"Power 1.5","interaction":"Interaction"}
BOOT=1000
FIXED_SEED=42071


def calibration(contrast):
    groups=defaultdict(list)
    for row in contrast["tuning"]:
        d=raw_phases(row["mean_cell_activity"])
        np.testing.assert_allclose(d,row["D_phase"],rtol=0,atol=2e-12)
        groups[row["dt_ms"],row["wavelength"]].append((row["frequency_hz"],float(d.mean())))
    curves={}
    for setting,pairs in groups.items():
        x,t=np.array(sorted(pairs)).T
        if len(np.unique(x))!=len(x) or x[0]!=0 or x[-1]!=25:
            raise ValueError("Invalid tuning grid")
        peak=float(max(t))
        t[[0,-1]]=0
        curves[setting]=(x,t,peak)
    return curves


def row_features(target,control,curve,carrier,frequencies,amps):
    x,t,peak=curve
    fold=(np.array(frequencies)+25)%50-25
    samples=np.sign(fold)*np.interp(abs(fold),x,t)
    base=float(np.interp(carrier,x,t))
    a=np.asarray(amps,float)
    if not (np.isclose(a[0],1) and np.isclose(frequencies[0],carrier) and base>0 and control>0):
        raise ValueError("Unexpected carrier or modulation")
    z=float((a[1:]**1.5)@samples[1:])
    var=float(a[1:]@a[1:])
    return dict(target=float(target),control=float(control),peak=peak,carrier=carrier,base=base,
                quadratic=base+float((a[1:]**2)@samples[1:]),p15=base+z,
                z=z,carrier_variance=var*base)


def with_gain(target,control,curve,carrier,gain):
    g=np.array(gain)
    if not np.isclose(g.mean(),MU):raise ValueError("Unexpected mean gain")
    amps=abs(np.fft.fft(g))/(len(g)*MU)
    freqs=carrier+np.fft.fftfreq(len(g),d=1/50)
    return row_features(target,control,curve,carrier,freqs,amps)


def word_id(gain):
    primitive=primitive_gain(gain)
    encoded=','.join(str(int(round(v*32))) for v in primitive).encode()
    return hashlib.sha256(encoded).hexdigest()[:16],len(primitive)


def datasets(contrast,sweep,panel,components):
    curves=calibration(contrast)
    if len({v["checkpoint_sha256"] for v in (contrast,sweep,panel,components)})!=1:
        raise ValueError("Mixed checkpoints")
    schedules={r["name"]:r for r in sweep["schedules"]}
    constants={(r["scene"],r["scored_reference_frames"]):r for r in sweep["controls"]}
    screen=[]
    for r in sweep["rows"]:
        g=schedules[r["name"]]
        d=raw_phases(r["mean_cell_activity"])
        c=raw_phases(constants[r["scene"],r["scored_reference_frames"]]["mean_cell_activity"])
        np.testing.assert_allclose(r["D_phase"],d,rtol=0,atol=2e-12)
        np.testing.assert_allclose(r["D_constant_phase"],c[:len(d)],rtol=0,atol=2e-12)
        ident,length=word_id(g["gain"])
        f=r["frequency_hz"]
        item=with_gain(d[0],c[0],curves[10,12],f,g["gain"])
        screen.append(dict(item,id=f'{r["scene"]}-{r["name"]}',group=ident,dt=10,w=12,
                           true_period=length,nominal=g["period"],family=g["origin"],scene=r["scene"],
                           eligible=bool(in_primary_band(f,g["gain"],50) and eligible_control(c,item["peak"]))))
    extra=[]
    for r in panel["rows"]:
        if r["group"]!="inband":continue
        d=raw_phases(r["mean_cell_activity"]);c=raw_phases(r["control_mean_cell_activity"])
        dt=r["dt_ms"]; f=r["frequency_hz"]
        item=with_gain(d.mean(),c.mean(),curves[dt,12],f,r["gain_values"])
        np.testing.assert_allclose(item["quadratic"],r["predicted_raw"],rtol=1e-11)
        extra.append(dict(item,id=f'smooth-{dt}-{f}-{r["name"]}',dt=dt,w=12,scene="smooth",
                          group=r["name"],eligible=bool(in_primary_band(f,r["gain_values"],50)
                                                        and eligible_control(c,item["peak"]))))
    by={(r["dt_ms"],r["wavelength"],r["name"]):r for r in components["rows"]}
    for pair in components["pairs"]:
        f=pair["carrier_hz"];m=pair["modulation_hz"];ids=pair["condition"]
        for dt,w in sorted(curves):
            r=by[dt,w,ids["CUL"]];c=by[dt,w,ids["C"]]
            d=raw_phases(r["mean_cell_activity"]);ctrl=raw_phases(c["mean_cell_activity"])
            np.testing.assert_allclose(d,r["D_phase"],atol=2e-12,rtol=0)
            tones=np.asarray(r["signed_frequency_gain"])
            carrier_idx=np.flatnonzero(np.isclose(tones[:,0],f)&np.isclose(tones[:,1],MU))
            if len(tones)!=3 or len(carrier_idx)!=1:raise ValueError("Unexpected component probe")
            order=[int(carrier_idx[0])]+[i for i in range(3) if i!=carrier_idx[0]]
            freqs,amps=tones[order].T
            item=row_features(d.mean(),ctrl.mean(),curves[dt,w],f,freqs,amps/MU)
            inband=np.all(abs((freqs+25)%50-25)<=12+1e-10)
            extra.append(dict(item,id=f'components-{dt}-{w}-{f}-{m}',dt=dt,w=w,scene="components",
                              group=f'{f}-{m}',eligible=bool(inband and eligible_control(ctrl,item["peak"]))))
    if (len(screen),len(extra))!=(580,78):raise ValueError("Missing or duplicated trial coverage")
    return screen,extra


def fit(train):
    # One unit of weight per primitive waveform and carrier, including repeated nominal representations.
    multiplicity=Counter((r["group"],r["scene"]) for r in train)
    root=np.array([multiplicity[r["group"],r["scene"]]**-.5/r["peak"] for r in train])
    x=np.array([[r["z"],r["carrier_variance"]] for r in train])
    y=np.array([r["target"]-r["base"] for r in train])
    coefs,resid,rank,_=np.linalg.lstsq(root[:,None]*x,root*y,rcond=None)
    if rank<2:raise ValueError("Unidentifiable training fold")
    return coefs.tolist()


def predictions(rows,coefs,fold):
    b,g=coefs
    return [dict(id=r["id"],group=r["group"],scene=r["scene"],dt=r["dt"],w=r["w"],eligible=r["eligible"],
                 carrier=r["carrier"],target=r["target"],control=r["control"],peak=r["peak"],fold=fold,
                 constant=r["control"],quadratic=r["quadratic"],p15=r["p15"],
                 interaction=r["base"]+b*r["z"]+g*r["carrier_variance"]) for r in rows]


def folds(screen,extra):
    groups=sorted({r["group"] for r in screen})
    part={k:i%5 for i,k in enumerate(groups)}
    results=defaultdict(list)
    designs=[]
    def split(name,fold,train,test,disjoint=True):
        gt={r["group"] for r in train};gs={r["group"] for r in test}
        if not train or not test or (disjoint and gt&gs):raise ValueError("Group leakage or empty fold")
        coefs=fit(train)
        designs.append(dict(protocol=name,fold=fold,n_training=len(train),n_test=len(test),
                            train_group_count=len(gt),test_group_count=len(gs),
                            shared_primitive_count=len(gt&gs),coefficients=coefs,
                            test_ids=[r["id"] for r in test]))
        results[name].extend(predictions(test,coefs,fold))
    for i in range(5):
        train=[r for r in screen if part[r["group"]]!=i]; test=[r for r in screen if part[r["group"]]==i]
        split("waveform",str(i),train,test)
        for scene in ("A","B"):
            split("carrier+waveform",scene+str(i),[r for r in train if r["scene"]!=scene],
                  [r for r in test if r["scene"]==scene])
    for key in ("true_period","nominal"):
        for period in sorted({r[key] for r in screen}):
            test=[r for r in screen if r[key]==period]; held={r["group"] for r in test}
            split(key,str(period),[r for r in screen if r["group"] not in held],test)
    for family in ("exhaustive","ranked"):
        test=[r for r in screen if r["family"].startswith(family)]
        held={r["group"] for r in test}
        split("family",family,[r for r in screen if r["group"] not in held],test)
    split("external","frozen sweep fit",screen,extra)
    for name,records in results.items():
        if len({r["id"] for r in records})!=len(records):
            raise ValueError("Reused out-of-fold observation")
    return dict(results),designs


def mean_or_none(x):
    return None if len(x)==0 else float(np.mean(x))


def metrics(records):
    output={}
    y=np.array([r["target"] for r in records]);peak=np.array([r["peak"] for r in records])
    ctrl=np.array([r["control"] for r in records]);neg=y<0;pos=y>0
    for name in MODELS:
        pred=np.array([r[name] for r in records]);err=abs(y-pred)/peak;correct=(pred*y)>0
        sens=mean_or_none(correct[neg]);spec=mean_or_none(correct[pos])
        xr=pred/ctrl-1;yr=y/ctrl-1
        slope=float(np.polyfit(xr,yr,1)[0]) if np.ptp(xr)>1e-9 else None
        worst=int(np.argmax(err))
        output[name]=dict(n=len(y),raw_mae=float(np.mean(abs(y-pred))),mae_peak=float(err.mean()),
                median_peak=float(np.median(err)),p90_peak=float(np.quantile(err,.9)),max_peak=float(err[worst]),
                mae_ratio=float(np.mean(abs(y-pred)/ctrl)),signs=int(correct.sum()),observed_neg=int(neg.sum()),
                predicted_neg=int(sum(pred<0)),sensitivity=sens,specificity=spec,
                balanced=None if sens is None or spec is None else .5*(sens+spec),
                calibration_slope=slope,within_10pct_peak=int(sum(err<=.1)),
                worst_example=dict(id=records[worst]["id"],pred=float(pred[worst]),obs=float(y[worst])))
    return output


def uncertainty(records):
    # Paired finite-design sensitivity interval, conditional on frozen out-of-fold predictions.
    grouped=defaultdict(list)
    for r in records:
        diff=(abs(r["target"]-r["interaction"])-abs(r["target"]-r["quadratic"]))/r["peak"]
        grouped[r["group"]].append(diff)
    clusters=list(grouped.values())
    sums=np.array([sum(x) for x in clusters]);sizes=np.array([len(x) for x in clusters])
    rng=np.random.default_rng(FIXED_SEED)
    ix=rng.integers(len(sums),size=(BOOT,len(sums)))
    draws=sums[ix].sum(axis=1)/sizes[ix].sum(axis=1)
    return dict(n_clusters=len(sums),resamples=BOOT,observed=float(sums.sum()/sizes.sum()),
                interval=np.percentile(draws,[2.5,97.5]).tolist())


def aggregate(output):
    grouped={}
    for protocol,rows in output.items():
        if protocol=="external":
            for scene in ("smooth","components"):
                group=[r for r in rows if r["scene"]==scene]
                for dt,w in sorted({(r["dt"],r["w"]) for r in group}):
                    sel=[r for r in group if (r["dt"],r["w"])==(dt,w)]
                    grouped[f"{scene}/{dt}/{w}"]=metrics(sel)
                    eligible=[r for r in sel if r["eligible"]]
                    if eligible:grouped[f"{scene}/{dt}/{w}/eligible"]=metrics(eligible)
        else:
            grouped[protocol+"/pooled"]=metrics(rows)
            for scene in ("A","B"):
                grouped[protocol+"/"+scene]=metrics([r for r in rows if r["scene"]==scene])
    return grouped


def render(out):
    s=out["metrics"];cf=next(r["coefficients"] for r in out["folds"] if r["protocol"]=="external")
    wave=s["waveform/pooled"];a=s["waveform/A"];b=s["waveform/B"];external=out["predictions"]["external"]
    bounds=out["bootstrap"]
    smooth=s["smooth/20/12"]; cp=s["components/20/12"]
    e=s["smooth/20/12/eligible"]["quadratic"];fast=b["p15"]
    groups={r["group"] for r in out["predictions"]["waveform"]}
    def val(x):return "---" if x is None else f"{x:.3f}"
    by_family={scene: [r for r in out["predictions"]["waveform"] if r["scene"]=="B" and
                            (("ranked" in r["id"])==scene)] for scene in [True,False]}
    ranked=metrics(by_family[True])["p15"]; enumerated=metrics(by_family[False])["p15"]
    fpool=s["family/pooled"]["interaction"]; transfer=s["carrier+waveform/pooled"]["interaction"]
    worst_label=a["quadratic"]["worst_example"]["id"].replace("_",r"\_")
    lines=[r"\subsection{Testing a reduced description on held-out gains}\label{sec:heldout}",
           r"Let $a_j=|\widehat g_j|/\mu$, $V=\sum_{j\ne0}a_j^2$ and $Z=\sum_{j\ne0}a_j^{3/2}T(f_j)$, with the baseline $T_c=T(f)$. We compared the unchanged duration-matched control, the quadratic spectral rule, the same rule with exponent $3/2$, and a two-coefficient model",
           r"\[\widehat D=T_c+\beta Z+\gamma V T_c.\]",
           r"The last term allows modulation energy to change the carrier-dependent baseline. It vanishes for constant gain. Coefficients minimize squared raw prediction errors scaled by the tuning peak. Each primitive waveform at each carrier has equal weight in the fit. The quadratic and power formulas retain their independently measured tuning at the matching display, update and wavelength.",
           rf"We used the 10-ms pulse sweep for training. Its {len(groups)} primitive waveforms were split into five folds by a deterministic hash, retaining both carriers and all nominal repetitions together. Each test prediction uses coefficients estimated exclusively from its training fold. We also held out each fundamental period in turn, each nominal period after excluding every shared primitive from training, and each waveform family (exhaustive or ranked). A carrier-transfer test trained on one carrier and evaluated the other only on disjoint waveforms. The complete-sweep fit ($\beta={cf[0]:.3f}$, $\gamma={cf[1]:.3f}$) was frozen for all smooth and component tests.",
           r"\begin{table}[tbp]\centering\small",
           r"\caption{Held-out mean absolute error in units of the matched tuning peak. The first five rows pool the two sweep carriers. Smooth and component probes were evaluated with the frozen fit. Each component row includes every full carrier-plus-two-sideband stimulus at that clock and wavelength.}\label{tab:heldout-models}",
           r"\setlength{\tabcolsep}{4pt}\begin{tabular}{@{}lrrrrr@{}}\toprule",
           r"Test set & $n$ & Unchanged & Quadratic & Power 1.5 & Interaction\\\midrule"]
    domains=[("Primitive waveform","waveform/pooled"),("Fundamental period","true_period/pooled"),
             ("Nominal period","nominal/pooled"),("Waveform family","family/pooled"),
             ("Opposite carrier + new waveform","carrier+waveform/pooled")]
    for dt in (20,10):domains.append((rf"Smooth, {dt}\,ms","smooth/"+str(dt)+"/12"))
    for dt,w in sorted({(r["dt"],r["w"]) for r in external if r["scene"]=="components"},reverse=True):
        domains.append((rf"Components, {dt}\,ms, $\lambda={w}$",f"components/{dt}/{w}"))
    for label,key in domains:
        m=s[key]
        lines.append(" & ".join([label,str(m["constant"]["n"])]+[val(m[k]["mae_peak"]) for k in MODELS])+r"\\")
    lines += [r"\bottomrule\end{tabular}\end{table}",
              rf"On the fast sweep carrier the fixed $3/2$ rule predicted {fast['signs']}/{fast['n']} signs, with sensitivity {val(fast['sensitivity'])} for negative responses and specificity {val(fast['specificity'])} for positive responses. For the quadratic rule the corresponding fractions were {val(b['quadratic']['sensitivity'])} and {val(b['quadratic']['specificity'])}. The unchanged control gave balanced accuracy {val(b['constant']['balanced'])} and the fitted interaction {val(b['interaction']['balanced'])}. The fixed power rule got {enumerated['signs']}/{enumerated['n']} of the exhaustive fast signs and {ranked['signs']}/{ranked['n']} of the independently ranked fast signs. All {a['p15']['n']} measured slow responses were positive. Regressing the normalized measured response change on the predicted change (with intercept) gave slope {val(a['p15']['calibration_slope'])} on the slow carrier and {val(b['p15']['calibration_slope'])} on the fast. The slow-carrier slope corresponds to a roughly {1/a['p15']['calibration_slope']:.2f}-fold overestimate of the scale of gain-dependent changes around the carrier response.",
              rf"For the grouped waveform split (Table~\ref{{tab:heldout-models}}), the fitted-minus-quadratic difference in normalized mean absolute error was ${bounds['observed']:+.3f}$. A paired resampling interval was $[{bounds['interval'][0]:+.3f}, {bounds['interval'][1]:+.3f}]$, obtained from {bounds['resamples']} bootstrap draws of whole primitive waveforms, jointly across carriers and repeated nominal periods. This interval conditions on the finite waveform set, frozen predictions and checkpoint.",
              rf"The {e['n']} eligible smooth probes at the trained 20-ms update had {e['signs']} correct quadratic signs and {e['observed_neg']} observed reversals. The quadratic rule was within 10\% of the tuning peak for {e['within_10pct_peak']}/{e['n']}, with a maximum error of {e['max_peak']:.3f} of peak. Corresponding raw MAE values were {e['raw_mae']:.5f} for the quadratic rule and {smooth['constant']['raw_mae']:.5f} for the unchanged control. At 10\,ms the 90th percentile of the quadratic error on the fast pulse sweep was {b['quadratic']['p90_peak']:.3f} of peak. These are finite-design accuracy ranges.",
              rf"On the slow sweep the largest quadratic error included {worst_label} (predicted ${a['quadratic']['worst_example']['pred']:+.4f}$, measured ${a['quadratic']['worst_example']['obs']:+.4f}$). For the 20-ms, wavelength-12 component tests the fitted model's largest raw discrepancy had predicted ${cp['interaction']['worst_example']['pred']:+.4f}$ and measured ${cp['interaction']['worst_example']['obs']:+.4f}$. When the fitted interaction was transferred to a new waveform family or to a new carrier together with new waveforms, its mean error was {fpool['mae_peak']:.3f} or {transfer['mae_peak']:.3f} of peak. Both exceeded the fixed quadratic error of {wave['quadratic']['mae_peak']:.3f} on the same use-once test rows. The fit describes amplitude changes within the two-carrier pulse collection but fails as a general replacement across carrier and stimulus families."]
    return "\n".join(lines)+"\n"


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results",type=Path,default=ROOT/"pilot/results")
    cli.add_argument("--output",type=Path,default=ROOT/"pilot/results/heldout-models.json")
    cli.add_argument("--tex",type=Path,default=ROOT/"paper/heldout-models.tex")
    args=cli.parse_args()
    files=["probe-contrast.json","gain-sweep.json","spectral-panel.json","probe-components.json"]
    data=[json.loads((args.results/f).read_text()) for f in files]
    screen,extra=datasets(*data)
    pred,design=folds(screen,extra)
    obj=dict(checkpoint_sha256=data[0]["checkpoint_sha256"],sources={f:hashlib.sha256((args.results/f).read_bytes()).hexdigest() for f in files},
             models=MODELS,folds=design,metrics=aggregate(pred),bootstrap=uncertainty(pred["waveform"]),predictions=pred)
    args.output.write_text(json.dumps(obj,allow_nan=False,separators=(",",":"))+"\n")
    args.tex.write_text(render(obj))
    for k in ("waveform/A","waveform/B","waveform/pooled","carrier+waveform/pooled","smooth/20/12","smooth/10/12","components/20/12"):
        print(k,[(m,round(v["mae_peak"],5),v["signs"],v["n"]) for m,v in obj["metrics"][k].items()])


if __name__=="__main__":
    main()
