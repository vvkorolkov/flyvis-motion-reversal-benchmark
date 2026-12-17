"""B3 uniform-brightness probes on the independent retinal grating generator."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from journal_engine import CELLS, PHASES, SHA, FullNetwork, odd_measurement
from measure_clocks import FREQ_A, FREQ_B
from run_pilot import panel


class Stimulus(NamedTuple):
    family: str
    scene: str
    gain_name: str
    period: int
    gap_frames: int
    background: float
    scored_frames: int


SCENE_FREQ = {"A": FREQ_A, "B": FREQ_B}
LEVELS = (0., .5, 1.)
SETTINGS = [(10,12),(20,12),(20,16),(10,16),(5,12),(5,16)]
ADAPT = 136
GAINS = panel()


def whole(period):
    return period * math.ceil(272 / period)


def stimuli():
    out = []
    for scene in SCENE_FREQ:
        for family in ("contrast", "luminance"):
            for name, gain in GAINS.items():
                if name != "constant":
                    out.append(Stimulus(family,scene,name,len(gain),0,.5,whole(len(gain))))
            for n in (272,273):
                out.append(Stimulus(family,scene,"constant",1,0,.5,n))
        for n in sorted({whole(p) for p in (2,3,6)}):
            out.append(Stimulus("continuous",scene,"unit",1,0,.5,n))
        for p, level in itertools.product((2,3,6), LEVELS):
            out.append(Stimulus("strobe",scene,"unit",p,p-1,level,whole(p)))
    for gap in (0,1,2,4,8):
        for level in LEVELS if gap else (.5,):
            out.append(Stimulus("quarter","","unit",4*(gap+2),gap,level,whole(4*(gap+2))))
    return out


def movie(cols, stim, wavelength, nframes):
    n = np.arange(-ADAPT, nframes)
    if stim.family == "quarter":
        flash = 2 + stim.gap_frames
        visible = n % flash < 2
        turns = (n // flash) / 4
    else:
        visible = n % stim.period == 0 if stim.family == "strobe" else np.ones_like(n,bool)
        turns = SCENE_FREQ[stim.scene] * n / 50
    if stim.family in ("contrast","luminance"):
        envelope = GAINS[stim.gain_name][n % stim.period]
        uniform = .5 * envelope if stim.family == "luminance" else np.full(len(n),.5)
    else:
        envelope = visible.astype(float)
        uniform = np.where(visible,.5,stim.background)
    spatial = cols[None,:] / wavelength
    images = [uniform[:,None] + .37 * envelope[:,None] *
              np.cos(2*np.pi*(spatial-direction*(turns[:,None]+phase)))
              for phase in PHASES for direction in (1,-1)]
    return np.asarray(images,dtype=np.float32)


def row(stim,dt,wavelength,d,cells,source):
    cells = np.asarray(cells)
    by_cell = (cells[:,0,:]-cells[:,1,:])/2
    if cells.shape != (2,2,4) or not np.allclose(by_cell @ [.5,.5,-.5,-.5], d, atol=1e-12,rtol=0):
        raise ValueError("Inconsistent subtype and opponent readouts")
    return dict(dt_ms=dt,wavelength=wavelength,**stim._asdict(),D=float(np.mean(d)),
                D_phase=list(d),mean_cell_activity=cells.tolist(),subtype_mirror_phase=by_cell.tolist(),source=source)


def id_code(dt,wavelength,stim):
    return json.dumps([dt,wavelength,*stim],separators=(",",":"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(clocks, output, threads):
    if output.exists():
        raise FileExistsError(output)
    archive_doc=json.loads(clocks.read_text())
    if archive_doc["checkpoint_sha256"] != SHA or tuple(archive_doc["phases_turns"]) != PHASES:
        raise ValueError("Unexpected reference checkpoint or phases")
    archive={(r["dt_ms"],r["frequency_hz"],r["name"],r["scored_reference_frames"]):r
             for r in archive_doc["rows"] if r["mode"]=="50-native" and r["kind"]=="panel"}
    base=Path(__file__).parent
    deps={name:digest(base/name) for name in ("probe_brightness.py","journal_engine.py","measure_clocks.py","run_pilot.py")}
    stamp = hashlib.sha256(json.dumps([deps,digest(clocks),SHA],sort_keys=True).encode()).hexdigest()
    progress=output.with_suffix(".jsonl")
    complete={}
    if progress.exists():
        for line in progress.read_text().splitlines():
            rec=json.loads(line)
            if rec["stamp"]!=stamp: raise ValueError("Incompatible progress file")
            complete[rec["key"]]=rec["row"]
    engine=FullNetwork(threads=threads)
    specs=stimuli()
    for dt, wave in SETTINGS:
        for s in specs:
            if wave==12 and s.family=="contrast":
                a=archive[(dt,SCENE_FREQ[s.scene],s.gain_name,s.scored_frames)]
                complete[id_code(dt,wave,s)] = row(s,dt,wave,a["D_phase"],a["mean_cell_activity"],"clock-sensitivity")
        todo=[s for s in specs if id_code(dt,wave,s) not in complete]
        # Measure the pivotal 80-ms-gap condition early in each setting.
        todo.sort(key=lambda s: (s.family!="quarter",s.gap_frames!=4,s.scored_frames))
        for start in range(0,len(todo),6):
            batch=todo[start:start+6]
            n=max(s.scored_frames for s in batch)
            y=engine.run(np.concatenate([movie(engine.cols,s,wave,n) for s in batch]),dt=dt/1000)
            with progress.open("a") as log:
                for s, v in zip(batch,np.split(y,len(batch))):
                    d,cells=odd_measurement(v[:,:s.scored_frames])
                    key=id_code(dt,wave,s)
                    record=row(s,dt,wave,d,cells,"B3 acquisition")
                    complete[key]=record
                    log.write(json.dumps(dict(stamp=stamp,key=key,row=record),allow_nan=False)+"\n")
            print(f"{dt}ms w{wave} {min(start+6,len(todo))}/{len(todo)}",flush=True)
    out=dict(model="flow/0000/000",checkpoint_sha256=SHA,code_sha256=deps,
             clock_sensitivity_sha256=digest(clocks),display_hz=50,phases_turns=PHASES,
             directions=[1,-1],cell_order=CELLS,adaptation_frames=ADAPT,gray_s=1,amplitude=.37,
             gain_schedules={k:v.tolist() for k,v in GAINS.items()},
             carrier_hz=SCENE_FREQ,background_levels=LEVELS,
             rows=[complete[id_code(dt,w,s)] for dt,w in SETTINGS for s in specs])
    data=json.dumps(out,indent=1,allow_nan=False)+"\n"
    with output.open("x") as fp: fp.write(data)


def report(data,dest):
    obj=json.loads(data.read_text())
    rows=obj["rows"]
    lookup={(r["dt_ms"],r["wavelength"],r["family"],r["gap_frames"],r["background"]):r
            for r in rows if r["family"]=="quarter"}
    def val(x):
        return f"\u0024{x:+.4f}\u0024"
    lines=[r"\subsection{Uniform luminance and apparent motion}\label{sec:brightness-probe}",
           r"For each deposited gain we compared contrast modulation $I=1/2+0.37 g_n\cos\theta$ with whole-frame modulation $I=g_n(1/2+0.37\cos\theta)$. The moving harmonic is identical. The spatially uniform term changes from $1/2$ to $g_n/2$, whose time average is $11/64$. These trials change both the background level and its time course. Each gain has a constant control under the same convention and scoring duration."]
    for dt in (10,20):
        a={(r["family"],r["scene"],r["gain_name"]):r for r in rows
           if r["dt_ms"]==dt and r["wavelength"]==12 and r["gain_name"]!="constant"}
        matched=[(a["contrast",s,n],a["luminance",s,n]) for s in SCENE_FREQ for n in GAINS if n!="constant"]
        numer=sum(all(x*y>0 for x,y in zip(p["D_phase"],q["D_phase"])) for p,q in matched)
        ratios=[abs(q["D"]/p["D"]) for p,q in matched]
        lines.append(f"At {dt}~ms and wavelength 12, both phase-specific signs agreed between the two luminance conventions in {numer} of {len(matched)} conditions. The ratio of absolute phase-averaged directional responses ranged from {min(ratios):.2f} to {max(ratios):.2f}.")
    lines += [r"In a full strobe, one frame of a drifting grating appeared every two, three or six frames, and all intervening frames had uniform luminance 0, $1/2$ or 1. For apparent motion we held each grating position for two frames, inserted $K$ uniform frames, and advanced the spatial phase by a quarter cycle. Each window covered whole cycles. The deposited data include the two mirror presentations, two phases and all four central subtype means for every condition.",
              r"\begin{table}[htbp]\centering\small",
              r"\caption{Raw signed quarter-step responses on checkpoint 000. Each entry is the phase mean of the opponent mirror difference $D$. Wavelength is in projected column steps. With no gap the backgrounds generate the same movie. The last three columns use four intervening frames (80~ms).}\label{tab:quarter-brightness}",
              r"\begin{tabular}{rrrrrr}\toprule",
              r"Step (ms) & Wavelength & No gap & Dark & Gray & Light \\\midrule"]
    for dt,w in SETTINGS:
        q=lookup[dt,w,"quarter",0,.5]
        v=[lookup[dt,w,"quarter",4,b]["D"] for b in LEVELS]
        lines.append(f"{dt} & {w} & "+" & ".join(val(u) for u in [q['D'],*v])+r" \\")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    q=lookup[10,12,"quarter",4,.5]
    cells=np.mean(q["subtype_mirror_phase"],axis=0)
    lines.append(r"At 10~ms and wavelength 12, the gray-gap mirror differences before the opponent subtraction were "
                 +", ".join(rf"$\mathrm{{{c}}}$ {val(s)}" for c,s in zip(CELLS,cells))
                 +". These are directional activity differences averaged over the central cells of each subtype.")
    dest.write_text("\n\n".join(lines[:3])+"\n\n"+"\n".join(lines[3:])+"\n")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="action",required=True)
    run=sub.add_parser("measure")
    run.add_argument("--clocks",required=True,type=Path)
    run.add_argument("--output",required=True,type=Path)
    run.add_argument("--threads",type=int,default=4)
    rep=sub.add_parser("report")
    rep.add_argument("--data",required=True,type=Path)
    rep.add_argument("--tex",required=True,type=Path)
    a=cli.parse_args()
    if a.action=="measure":
        measure(a.clocks,a.output,a.threads)
    else:
        report(a.data,a.tex)


if __name__ == "__main__":
    main()
