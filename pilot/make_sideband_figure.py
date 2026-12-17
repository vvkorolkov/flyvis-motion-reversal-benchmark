"""A4. Predict directional readouts from sampled stimulus spectra and measured tuning.

Run from the repository root:
    python3 pilot/make_sideband_figure.py --tex paper/sideband-figure.tex \
        --json pilot/results/sideband-panel.json
Uses Python's standard library. The full spectrum is retained for every gain.
"""
import argparse
import cmath
import csv
import json
import math
import sys
from fractions import Fraction as Q
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmark'))
from tuning_certificate import evaluate_curve, load_curve

LABELS={'delay_A8':'P8, peaks 0,4','delay_B8':'P8, peaks 0,3','delay_opt8':'P8, peaks 0,1',
        'memory_A136':'P136, two blocks','memory_B3':'P3, one peak','memory_shared13':'P13, three peaks$^{*}$'}


def signed_band(f,rate):
    return (f+rate/2)%rate-rate/2


def calculate(results):
    runs=json.loads((results/'run.json').read_text())
    rate=Q(str(runs['display_hz']))
    curve,ends=load_curve(results/'journal-tuning.json',rate)
    xs=sorted(curve)
    tuning=lambda f: float(evaluate_curve(curve,xs,rate,f))
    with (results/'scores.csv').open(newline='') as fp:
        measured={(r['scene'],r['gain']):r for r in csv.DictReader(fp)}
    carriers={s:Q(str(float(rate)*math.acos(c)/(2*math.pi))) for s,c in [('A',2/3),('B',-1/3)]}
    output=[]
    for name in LABELS:
        g=runs['gain_schedules'][name]
        n=len(g)
        mu=math.fsum(g)/n
        amps=[sum(x*cmath.exp(-2j*math.pi*j*t/n) for t,x in enumerate(g))/n for j in range(n)]
        power=[(abs(v)/mu)**2 for v in amps]
        if not math.isclose(math.fsum(power),math.fsum(x*x for x in g)/(n*mu**2),abs_tol=1e-10):
            raise ArithmeticError("DFT normalization failed")
        for scene,nu in carriers.items():
            lines=[]
            for j,w in enumerate(power):
                f=signed_band(nu+rate*Q(j,n),rate)
                T=tuning(f)
                lines.append(dict(mode=j,frequency_hz=float(f),normalized_power=w,
                                  tuning=T,contribution=w*T))
            pred=math.fsum(x['contribution'] for x in lines)
            m=measured[scene,name]
            phase=[float(m['score_phase1']),float(m['score_phase2'])]
            if m['control_pass']!='True':raise ValueError('Control gate failed')
            raw=(float(m['D_phase1'])+float(m['D_phase2']))/2
            output.append(dict(scene=scene,gain=name,period=n,mean=mu,frequency_hz=float(nu),
                               control=tuning(nu),spectral_lines=lines,predicted_raw=pred,
                               predicted_ratio=pred/tuning(nu),observed_raw=raw,
                               observed_ratio=float(m['score_mean']),phase_scores=phase,
                               sign_match_both_phases=all(pred*v>0 for v in phase)))
    fast_w=math.acos(-1/3)
    step=(3*fast_w+math.pi)%(2*math.pi)-math.pi
    alias_hz=step*float(rate)/(6*math.pi)
    points=sorted({float(x) for x in xs}|{-float(x) for x in xs})
    return dict(rows=output,display_hz=float(rate),
                tuning=[[x,tuning(Q(str(x)))] for x in points],
                endpoint_measurements=ends,p3_fast_signed_degrees_per_three_frames=math.degrees(step),
                p3_apparent_cycles_per_second=alias_hz,
                correct_signs=sum(r['sign_match_both_phases'] for r in output),
                measured_conditions=len(output))


def figure(report):
    lines=[r'\begin{figure}[tbp]\centering',r'\resizebox{\linewidth}{!}{%',
           r'\begin{tikzpicture}[x=1cm,y=1cm,every node/.style={font=\sffamily\scriptsize}]',
           r'\definecolor{sbcurve}{RGB}{56,75,81}\definecolor{sbpos}{RGB}{17,110,111}',
           r'\definecolor{sbneg}{RGB}{157,62,32}']
    def pos(x,y):return f'({x:.4f},{y:.4f})'
    def label(x,y,txt,anchor='center',opts=''):
        lines.append(r'\node[anchor='+anchor+','+opts+'] at '+pos(x,y)+' {'+txt+'};')
    def path(x0,y0,x1,y1,opts):
        lines.append(r'\draw['+opts+'] '+pos(x0,y0)+'--'+pos(x1,y1)+';')
    xmap=lambda x: (x+25)*.112
    ymap=lambda y: 9.2*y
    label(-.62,3.78,r'\textbf{a}\quad Tuning and stimulus spectrum','west')
    for si,(scene,zero) in enumerate([('A',2.45),('B',.12)]):
        row=next(r for r in report['rows'] if r['scene']==scene and r['gain']=='memory_B3')
        path(0,zero,5.6,zero,'black!35,densely dotted')
        path(0,zero-.86,0,zero+.86,'black!55')
        for y in (-.08,0,.08):
            path(-.06,zero+ymap(y),0,zero+ymap(y),'black!55')
            label(-.1,zero+ymap(y),f'${y:g}$','east')
        lines.append(r'\draw[sbcurve,line width=.8pt] plot coordinates {'+
                     ' '.join(pos(xmap(f),zero+ymap(t)) for f,t in report['tuning'])+'};')
        for l in row['spectral_lines']:
            x=xmap(l['frequency_hz']);y=zero+ymap(l['tuning']);w=l['normalized_power']
            clr='sbpos' if l['contribution']>0 else 'sbneg'
            path(x,zero,x,y,clr+',line width=.7pt')
            lines.append(r'\filldraw[fill='+clr+r',draw=white,line width=.35pt] '+pos(x,y)+
                         f' circle ({3.4*math.sqrt(w):.4f}pt);')
        label(.12,zero+.91,f"{scene}: {row['frequency_hz']:.2f} Hz",'west')
        for freq in (-25,-12.5,0,12.5,25):
            x=xmap(freq)
            path(x,zero-.86,x,zero-.91,'black!55')
            if si==1:label(x,zero-.95,f'${freq:g}$','north')
    label(2.8,-1.37,'Signed temporal frequency (Hz)')
    label(6.05,3.78,r'\textbf{b}\quad Signed response ratios','west')
    label(9.75,3.18,'Slow A');label(12.25,3.18,'Fast B')
    label(6.18,2.70,'Gain','west')
    for x,t in [(9.15,'Spectral'),(10.35,'FlyVis'),(11.65,'Spectral'),(12.85,'FlyVis')]:
        label(x,2.70,t)
    path(6.16,2.47,13.34,2.47,'black!45')
    for i,name in enumerate(LABELS):
        y=2.15-.50*i
        label(6.18,y,LABELS[name],'west')
        for scene,xx in [('A',9.15),('B',11.65)]:
            row=next(r for r in report['rows'] if r['gain']==name and r['scene']==scene)
            for x,v in [(xx,row['predicted_ratio']),(xx+1.2,row['observed_ratio'])]:
                opts='text=sbneg,font=\\sffamily\\bfseries\\scriptsize' if v<0 else 'text=sbcurve'
                label(x,y,f'\u0024{v:+.2f}\u0024',opts=opts)
    label(6.18,-.91,r'$^{*}$Three unit peaks and one intermediate frame.','west')
    lines.extend([r'\end{tikzpicture}}',
        r'\caption{Incomplete stroboscopic sampling in checkpoint 000. (a) The line is the signed constant-gain tuning curve in activity units. Dots locate all three temporal components of the moving grating under the P3 gain. Dot area is proportional to normalized Fourier power; color denotes the sign of the contribution. On the fast carrier the negative-frequency sideband outweighs the carrier. (b) Ratios to the constant control for each scene. The spectral column sums tuning times power over all modes. FlyVis gives the phase-averaged measured ratio; each displayed sign holds at both phases. The 15.20-Hz carrier is diagnostic. The negative observed means for P8 (peaks 0,3) and P3 are \FastEightPercent{}\% and \FastThreePercent{}\% of the same-clock tuning peak.}',
        r'\label{fig:sideband-panel}\end{figure}'])
    return '\n'.join(lines)+'\n'


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--results',type=Path,default=ROOT/'pilot/results')
    cli.add_argument('--tex',type=Path);cli.add_argument('--json',type=Path)
    args=cli.parse_args()
    report=calculate(args.results)
    if args.json:args.json.write_text(json.dumps(report,indent=1)+'\n')
    if args.tex:args.tex.write_text(figure(report))
    print(f"{report['correct_signs']}/{report['measured_conditions']} sign matches at both phases; "
          f"P3 fast: {report['p3_fast_signed_degrees_per_three_frames']:.6f} deg/three frames, "
          f"{report['p3_apparent_cycles_per_second']:.6f} Hz")


if __name__=='__main__':
    main()
