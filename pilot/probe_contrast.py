"""B3.1. Constant-contrast response of checkpoint 000.

Acquire with the FlyVis environment:
  python pilot/probe_contrast.py measure --clocks pilot/results/clock-sensitivity.json --output pilot/results/probe-contrast.json
Rebuild the paper section with NumPy:
  python pilot/probe_contrast.py report --input pilot/results/probe-contrast.json --tex paper/probe-contrast.tex
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


MU = 11/32
GAINS = (1/32, 1/16, 1/8, 11/64, MU, 1/2, 3/4, 1.)
FREQ = (2., 5.5, 50*math.acos(2/3)/(2*math.pi), 12., 50*math.acos(-1/3)/(2*math.pi))
GRID16 = sorted(set(np.arange(0,12.5,.5)) | set(range(13,26)) | {FREQ[2], FREQ[4]})
STEPS = (10,20,5)
CELLS = ("T4b","T5b","T4a","T5a")
PHASES = (.137,.419)
RATE = 50
ROOT = Path(__file__).resolve().parents[1]


def frames(f):
    """Nearest display frame to the first whole period count covering 272 frames."""
    return round(max(1, math.ceil(272*f/RATE))*RATE/f)


def key(dt,wavelength,f,g,n):
    return f"{dt}|{wavelength}|{f:.14f}|{g:.6f}|{n}"


def specification():
    tuning = [(dt,16,f,MU,272) for dt in STEPS for f in GRID16]
    amplitude = [(dt,w,f,g,frames(f)) for dt in STEPS for w in (12,16) for f in FREQ for g in GAINS]
    return tuning,amplitude


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(args):
    from journal_engine import SHA, FullNetwork, grating, odd_measurement
    clock=json.loads(args.clocks.read_text())
    if clock["checkpoint_sha256"] != SHA or clock["cell_order"] != list(CELLS):
        raise ValueError("B1 calibration does not match model")
    code=Path(__file__)
    fingerprint = {p.name:digest(p) for p in (code.with_name("journal_engine.py"),args.clocks)}
    measurement_source = code.read_bytes().split(b"\n# Analysis and rendering\n",1)[0]
    fingerprint["probe_contrast.py:measurement"] = hashlib.sha256(measurement_source).hexdigest()
    stamp=hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()
    progress=args.output.with_suffix(".jsonl")
    measured={}
    if progress.exists():
        for line in progress.read_text().splitlines():
            record=json.loads(line)
            if record["stamp"] != stamp: raise ValueError("Progress was acquired with different inputs")
            measured[record["key"]]=record["row"]
    tuning,amplitude=specification()
    refs=[]
    for r in clock["rows"]:
        if r["kind"]=="tuning" and r["mode"]=="50-native" and r["dt_ms"] in STEPS:
            spec=(r["dt_ms"],12,r["frequency_hz"],MU,r["scored_reference_frames"])
            row=dict(dt_ms=spec[0],wavelength=12,frequency_hz=spec[2],gain=MU,scored_reference_frames=spec[4],
                     D=r["D"],D_phase=r["D_phase"],mean_cell_activity=r["mean_cell_activity"],source="B1")
            measured[key(*spec)]=row
            refs.append(row)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    engine=FullNetwork(args.threads)
    for purpose,specs in (("tuning",tuning),("amplitudes",amplitude)):
        for dt in STEPS:
            pending=[s for s in specs if s[0]==dt and key(*s) not in measured]
            for start in range(0,len(pending),6):
                batch=pending[start:start+6]
                longest=max(s[-1] for s in batch)
                movie=[grating(engine.cols,f,[g],ph,d,wavelength=w,scored=longest)
                       for _,w,f,g,n in batch for ph in PHASES for d in (1,-1)]
                traces=engine.run(movie,dt=dt/1000)
                for s,trace in zip(batch,np.split(traces,len(batch))):
                    _,w,f,g,n=s
                    d,cells=odd_measurement(trace[:,:n])
                    row=dict(dt_ms=dt,wavelength=w,frequency_hz=f,gain=g,scored_reference_frames=n,
                             D=float(d.mean()),D_phase=d.tolist(),mean_cell_activity=cells.tolist(),source="B3.1")
                    k=key(*s)
                    measured[k]=row
                    with progress.open("a") as out:
                        out.write(json.dumps(dict(stamp=stamp,key=k,row=row),allow_nan=False)+"\n")
                print(purpose,dt,min(start+6,len(pending)),len(pending),flush=True)
    obj=dict(model="flow/0000/000",checkpoint_sha256=SHA,source_sha256=fingerprint,
             cell_order=CELLS,directions=[1,-1],phases_turns=PHASES,display_hz=RATE,
             gray_s=1,adapt_frames=136,contrast_amplitude=.37,mean_gain=MU,gains=GAINS,
             tuning=refs+[measured[key(*s)] for s in tuning],
             rows=[measured[key(*s)] for s in amplitude])
    args.output.write_text(json.dumps(obj,indent=1,allow_nan=False)+"\n")

# Analysis and rendering

def grouped(rows):
    groups={}
    for r in rows:
        cells=np.array(r["mean_cell_activity"])
        if cells.shape!=(2,2,4) or not np.isfinite(cells).all():
            raise ValueError("Missing phase, direction or subtype")
        delta=(cells[:,0,:]-cells[:,1,:])/2
        d=(delta[:,0]+delta[:,1]-delta[:,2]-delta[:,3])/2
        np.testing.assert_allclose(d,r["D_phase"],rtol=0,atol=2e-12)
        np.testing.assert_allclose(d.mean(),r["D"],rtol=0,atol=2e-12)
        groups.setdefault((r["dt_ms"],r["wavelength"],r["frequency_hz"]),[]).append(
            {**r,"subtype_phase":delta.tolist()})
    return groups


def slope(gains, phase):
    phase=np.asarray(phase)
    if not (np.all(phase>0) or np.all(phase<0)):
        return None
    return float(np.polyfit(np.log(gains),np.log(abs(phase.mean(axis=1))),1)[0])


def fit_group(rows,peak):
    rows=sorted(rows,key=lambda r:r["gain"])
    if [r["gain"] for r in rows]!=list(GAINS) or any(
            r["scored_reference_frames"]!=frames(r["frequency_hz"]) for r in rows):
        raise ValueError("Incomplete gain series or incorrect window")
    ci=GAINS.index(MU)
    phase=np.asarray([r["D_phase"] for r in rows])
    ctrl=phase[ci]
    if np.any(ctrl<=0):
        raise ValueError("Nonpositive reference control")
    sub=np.asarray([r["subtype_phase"] for r in rows])
    types=[]
    for k,name in enumerate(CELLS):
        v=sub[:,:,k]
        types.append(dict(name=name,D_at_mu=float(v[ci].mean()),low=slope(GAINS[:5],v[:5]),full=slope(GAINS,v)))
    return dict(raw=phase.mean(axis=1).tolist(),normalized=(phase/ctrl).mean(axis=1).tolist(),types=types,
                low=slope(GAINS[:5],phase[:5]),full=slope(GAINS,phase),strong=bool(min(ctrl)>=.1*peak))


def measurements(obj):
    if obj["display_hz"]!=RATE or tuple(obj["cell_order"])!=CELLS or tuple(obj["phases_turns"])!=PHASES:
        raise ValueError("Axes or units")
    grouped_raw=grouped(obj["rows"])
    raw={}
    for (dt,w,f),rows in grouped_raw.items():
        matched=[g for g in FREQ if math.isclose(f,g,rel_tol=0,abs_tol=1e-12)]
        if len(matched)!=1 or (dt,w,matched[0]) in raw:
            raise ValueError("Unknown or ambiguous archived frequency")
        raw[dt,w,matched[0]]=rows
    tuning=grouped(obj["tuning"])
    peaks={}
    for dt in STEPS:
        for w in (12,16):
            selected=[(f,rr) for (d,v,f),rr in tuning.items() if (d,v)==(dt,w)]
            if any(len(rr)!=1 or rr[0]["gain"]!=MU for _,rr in selected):
                raise ValueError("Duplicated or incorrect tuning calibration")
            frequencies={f for f,rr in selected}
            if not ({0,25}.issubset(frequencies) and set(np.arange(0,12.5,.5)).issubset(frequencies)):
                raise ValueError("Incomplete calibration frequency grid")
            peaks[dt,w]=max(rr[0]["D"] for f,rr in selected)
    if set(raw)!={(dt,w,f) for dt in STEPS for w in (12,16) for f in FREQ}:
        raise ValueError("Incomplete contrast series")
    return {k:fit_group(r,peaks[k[:2]]) for k,r in raw.items()}


def number(x):
    return "---" if x is None else f"{x:.2f}"


def plot(fits):
    lines=[r"\begin{figure}[tbp]\centering",
           r"\resizebox{.97\linewidth}{!}{\begin{tikzpicture}[x=1cm,y=1cm,every node/.style={font=\sffamily\scriptsize}]"]
    colors=["00717A","AD5233","4A5D96","7A6740","5D535B"]
    dash=["solid","dashed","densely dotted","dash dot","dash dot dot"]
    for j,color in enumerate(colors):lines.append(rf"\definecolor{{ct{j}}}{{HTML}}{{{color}}}")
    side,height=3.4,1.93
    chart=[(w,dt) for w in (12,16) for dt in (20,10,5)]
    lim={}
    for mode in ("raw","normalized"):
        values=[y for r in fits.values() for y in r[mode]]
        step=.05 if mode=="raw" else 1
        top=max(values+[0 if mode=="raw" else (1/MU)**2])
        lim[mode]=(min(0,step*math.floor(min(values)/step)),step*math.ceil(top/step))
    def pos(x,y):return f"({x:.4f},{y:.4f})"
    for i,(w,dt) in enumerate(chart):
        cell=i%3
        for mode in ("raw","normalized"):
            rid=2*(i//3)+(mode=="normalized")
            lo,hi=lim[mode]
            ym=lambda v:height*(v-lo)/(hi-lo)
            tx=lambda v:side*(math.log2(v)+5)/5
            lines.append(rf"\begin{{scope}}[shift={{{pos(cell*4.65,(3-rid)*2.93)}}}]")
            lines.append(rf"\draw[black!40,line width=.35pt] (0,0) rectangle {pos(side,height)};")
            if mode=="raw":
                lines.append(rf"\node[anchor=west,font=\sffamily\small\bfseries] at (0,{height+.31}) "
                             rf"{{{dt} ms,\quad $\lambda={w}$ columns}};")
            for v in ([lo,(hi+lo)/2,hi] if mode=="raw" else sorted({lo,1,hi})):
                lines.append(rf"\draw[black!16,line width=.23pt] {pos(0,ym(v))}--{pos(side,ym(v))};")
                if cell==0:lines.append(rf"\node[anchor=east] at {pos(-.08,ym(v))} {{{v:g}}};")
            for g,label in ((1/32,"1/32"),(1/8,"1/8"),(MU,"11/32"),(1.,"1")):
                lines.append(rf"\draw[black!40] {pos(tx(g),0)}--{pos(tx(g),-.05)};")
                if mode=="normalized":lines.append(rf"\node[anchor=north] at {pos(tx(g),-.07)} {{{label}}};")
            if mode=="normalized":
                pts=" ".join(pos(tx(g),ym((g/MU)**2)) for g in np.geomspace(GAINS[0],GAINS[-1],50))
                lines.append(r"\draw[black!55,line width=.55pt] plot coordinates {"+pts+"};")
            for j,f in enumerate(FREQ):
                pts=" ".join(pos(tx(g),ym(v)) for g,v in zip(GAINS,fits[dt,w,f][mode]))
                lines.append(rf"\draw[ct{j},{dash[j]},line width=.75pt] plot coordinates {{"+pts+"};")
            if cell==0:
                label=r"Raw $D$" if mode=="raw" else r"$D/D_\mu$"
                lines.append(rf"\node[rotate=90] at {pos(-1.05,height/2)} {{{label}}};")
            lines.append(r"\end{scope}")
    lines.append(r"\node at (6.4,-.68) {Contrast gain (logarithmic scale)};")
    for j,f in enumerate(FREQ):
        xx=j*2.27
        lines.extend([rf"\draw[ct{j},{dash[j]},line width=.9pt] {pos(xx,-1.14)}--{pos(xx+.42,-1.14)};",
                      rf"\node[anchor=west] at {pos(xx+.48,-1.14)} {{{f:.2f} Hz}};"])
    lines.extend([r"\draw[black!55,line width=.55pt] (11.3,-1.14)--(11.7,-1.14);",
                  r"\node[anchor=west] at (11.73,-1.14) {Quadratic};",r"\end{tikzpicture}}",
                  r"\caption{Constant-grating contrast series for checkpoint 000. Each pair of rows shows raw signed activity followed by the mean of the two phase-specific ratios to the matched gain $11/32$. Lines connect eight sampled gains. The gray reference in the ratio panels gives $(g/\mu)^2$. Wavelength is in projected column steps, and the display rate is 50 Hz throughout.}\label{fig:contrast-probe}\end{figure}"])
    return lines


def report(args):
    obj=json.loads(args.input.read_text())
    fits=measurements(obj)
    ref=[fits[10,12,f] for f in FREQ]
    example=ref[1]
    ci=GAINS.index(MU)
    eligible=[r for k,r in fits.items() if r["strong"] and k[2]<=12]
    low=[r["low"] for r in eligible if r["low"] is not None]
    full=[r["full"] for r in eligible if r["full"] is not None]
    ratios=[r["raw"][-1]/r["raw"][ci] for r in ref]
    suppressed=sum(r["low"] is None or r["full"] is None for r in fits.values())
    weak=sum(not r["strong"] for r in fits.values())
    neg_sub=sum(t["full"] is None for r in fits.values() for t in r["types"])
    paper=[r"\subsection{How contrast scales the directional response}\label{sec:contrast-probe}",
           r"We varied constant grating contrast at five carrier frequencies and eight gains. Luminance amplitude was $0.37g$ around mid-gray. Following 136 adaptation frames, we scored the nearest integer number of display frames to the first whole number of carrier cycles covering at least 272 frames. Each pair of mirrored directions at each of two phases gave signed $D$. We fit ordinary least squares to $\log|D|$ versus $\log g$ over gains $1/32$ to $11/32$ (five levels) and over the full range through 1 (eight levels). Each fit uses the phase-mean raw response. We omit a slope whenever the two phase series do not maintain one common nonzero sign over its fitting interval.",
           rf"At 10\,ms and wavelength 12 the five low-gain exponents in order of increasing frequency were {', '.join(number(r['low']) for r in ref)}. At {FREQ[1]:g}\,Hz the raw phase means were {example['raw'][0]:+.5f}, {example['raw'][ci]:+.5f} and {example['raw'][-1]:+.5f} for gains $1/32$, $11/32$ and 1, respectively. Raising gain from $11/32$ to 1 multiplied the physical amplitude by {1/MU:.2f}. Across these five carriers the raw response grew by factors {min(ratios):.2f}--{max(ratios):.2f}, compared with {(1/MU)**2:.2f} under a quadratic contrast law.",
           rf"Across all {len(fits)} step--wavelength--frequency combinations, the matched gain-$11/32$ control was below 10\% of its positive tuning peak in {weak}. Calibration sampled the display band separately at each step and wavelength. Phase sign checks excluded {suppressed} combinations from at least one population slope. The {len(eligible)} strong, in-band settings had valid low-gain slopes from {min(low):.2f} to {max(low):.2f} and full-range slopes from {min(full):.2f} to {max(full):.2f}."]
    paper+=plot(fits)
    paper.extend([r"\begin{table}[tbp]\centering\small",
                  r"\caption{Population contrast exponents. Each entry gives the slopes for the low and full gain intervals. A dagger marks a control below 10\% of the matching tuning peak. The fastest carrier exceeds the primary frequency limit. A dash denotes inconsistent signs across gains or phases.}\label{tab:contrast-exponents}",
                  r"\setlength{\tabcolsep}{3.6pt}\begin{tabular}{@{}rrccccc@{}}\toprule",
                  "Step (ms) & Wavelength & "+" & ".join(f"{f:.2f} Hz" for f in FREQ)+r"\\\midrule"])
    for w in (12,16):
        for dt in (20,10,5):
            values=[]
            for f in FREQ:
                r=fits[dt,w,f]
                flag="" if r["strong"] else r"$^\dagger$"
                values.append(number(r["low"])+" / "+number(r["full"])+flag)
            paper.append(" & ".join([str(dt),str(w)]+values)+r"\\")
    detail=", ".join(rf"{t['name']} ({t['D_at_mu']:+.5f}, {number(t['low'])}, {number(t['full'])})"
                     for t in example["types"])
    paper.extend([r"\bottomrule\end{tabular}\end{table}",
                  rf"For each subtype we formed $(R_{{\rm right}}-R_{{\rm left}})/2$ before pooling types. At 10\,ms, wavelength 12 and {FREQ[1]:g}\,Hz, the triples (signed response at gain $11/32$, low-gain slope, full-range slope) were {detail}. Across {len(fits)*len(CELLS)} subtype curves, {neg_sub} had inconsistent signs for the full-range fit. The released four-subtype means retain both directions at each phase."])
    args.tex.write_text("\n".join(paper)+"\n")
    print(f"Contrast trials {len(obj['rows'])}, tuning rows {len(obj['tuning'])}, eligible {len(eligible)}/{len(fits)}")
    for f,r in zip(FREQ,ref):print(f,r["low"],r["full"],r["raw"][-1]/r["raw"][ci],r["strong"])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="operation",required=True)
    m=sub.add_parser("measure")
    m.add_argument("--clocks",type=Path,required=True)
    m.add_argument("--output",type=Path,required=True)
    m.add_argument("--threads",type=int,default=3)
    p=sub.add_parser("report")
    p.add_argument("--input",type=Path,default=ROOT/"pilot/results/probe-contrast.json")
    p.add_argument("--tex",type=Path,default=ROOT/"paper/probe-contrast.tex")
    args=parser.parse_args()
    if args.operation=="measure":
        measure(args)
    else:
        report(args)


if __name__=="__main__":
    main()
