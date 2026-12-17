"""B1: separate display-rate and Euler-step sensitivity on model 000.

Run from pilot/ (see CLI). The reference display is 50 Hz; phase, gain period
and scored/adaptation durations are stored in physical-reference-frame units.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
from journal_engine import CELLS,PHASES,MU,SHA,FullNetwork,odd_measurement
from run_pilot import panel

FREQ_A=50*math.acos(2/3)/(2*math.pi)
FREQ_B=50*math.acos(-1/3)/(2*math.pi)
GRID=sorted(set([i/2 for i in range(51)]+[FREQ_A,FREQ_B]))
INBAND=((4.,1.),(6.,2.),(9.,3.))
DT_MODES=[(10,'50-native'),(5,'50-native'),(20,'50-native'),
          (10,'100-native'),(5,'100-native'),(10,'100-duplicate'),(5,'100-duplicate')]


def cases(mode):
    if mode=='100-duplicate':
        return [('panel','memory_B3',FREQ_B,273,0),('panel','constant',FREQ_B,273,0)]
    rows=[]
    for f in (FREQ_A,FREQ_B):
        for name,gain in panel().items():
            length=math.ceil(272/len(gain))*len(gain)
            rows.append(('panel',name,f,length,0))
        rows.append(('panel','constant',f,273,0))  # exact control for P3 and P13
    for f,theta in INBAND:
        rows += [('inband','cosine',f,300,theta),('inband','constant',f,300,theta)]
    if mode=='50-native':
        rows += [('tuning','constant',f,272,0) for f in GRID]
    return rows


def get_movie(columns,spec,mode):
    kind,name,freq,window,theta=spec
    repeat=1 if mode=='50-native' else 2
    hz=50*repeat
    frame=np.arange(-136*repeat,window*repeat)
    idx=np.floor_divide(frame,repeat)
    t=idx/50 if mode=='100-duplicate' else frame/hz
    if kind=='inband':
        # Smooth gain is sampled on each physical display update.
        gain=MU+7/32*np.cos(2*np.pi*theta*t) if name=='cosine' else MU+0*t
    else:
        # Original pulse gains retain a 20-ms update interval in all comparisons.
        schedule=panel()[name]
        gain=schedule[idx%len(schedule)]
    return np.array([.5+.37*gain[:,None]*np.cos(2*np.pi*(columns[None,:]/12 -
                        direction*(freq*t[:,None]+phase)))
                     for phase in PHASES for direction in (1,-1)],dtype=np.float32)


def ident(dt,mode,spec):
    return json.dumps([dt,mode,*spec],separators=(',',':'))


def record(dt, mode, spec, d, cells, source):
    kind,name,freq,window,theta=spec
    return dict(dt_ms=dt,mode=mode,display_hz=50 if mode=='50-native' else 100,
                kind=kind,name=name,frequency_hz=freq,scored_reference_frames=window,
                theta_hz=theta,D=float(np.mean(d)),D_phase=list(d),
                mean_cell_activity=np.asarray(cells).tolist(),source=source)


def reference_rows(path):
    tune=json.loads((path/'journal-tuning.json').read_text())
    rows={}
    data={r['frequency_hz']:r for r in tune['rows']}
    with np.load(path/'responses.npz') as traces:
        for spec in cases('50-native'):
            kind,name,freq,window,_=spec
            key=ident(10,'50-native',spec)
            if kind=='tuning':
                r=data[freq]
                rows[key]=record(10,'50-native',spec,r['D_phase'],r['mean_cell_activity'],'A3 tuning')
            elif kind=='panel':
                arr=traces[('A' if freq==FREQ_A else 'B')+'__'+name]
                d,cells=odd_measurement(arr[:,:window])
                rows[key]=record(10,'50-native',spec,d,cells,'original pilot')
    return rows


def summarize(rows):
    for row in rows:
        if row['kind']=='tuning':continue
        control=next(r for r in rows if r['kind']==row['kind'] and r['name']=='constant'
            and r['mode']==row['mode'] and r['dt_ms']==row['dt_ms']
            and r['frequency_hz']==row['frequency_hz']
            and r['scored_reference_frames']==row['scored_reference_frames'])
        row['D_constant']=control['D']
        row['gain_ratio_phases']=[x/y if y!=0 else None for x,y in zip(row['D_phase'],control['D_phase'])]
    return rows


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--reference',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--threads',type=int,default=4)
    args=cli.parse_args()
    progress=args.output.with_suffix('.jsonl')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    rows=reference_rows(args.reference)
    stamp=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('journal_engine.py').read_bytes()).hexdigest()
    if progress.exists():
        for line in progress.read_text().splitlines():
            entry=json.loads(line)
            if entry['code']!=stamp:raise ValueError("mismatched code provenance in resume file")
            rows[entry['key']]=entry['row']
    engine=FullNetwork(args.threads)
    for dt,mode in DT_MODES:
        specs=[s for s in cases(mode) if ident(dt,mode,s) not in rows]
        for start in range(0,len(specs),6):
            batch=specs[start:start+6]
            movies=[get_movie(engine.cols,s,mode) for s in batch]
            length=max(m.shape[1] for m in movies)
            many=np.concatenate([np.pad(m,((0,0),(0,length-m.shape[1]),(0,0)),mode='edge') for m in movies])
            repeat=1 if mode=='50-native' else 2
            y=engine.run(many,dt=dt/1000,display_hz=50*repeat,adapt=136*repeat)
            for i,s in enumerate(batch):
                tr=y[i*4:i*4+4,:s[3]*repeat]
                d,cells=odd_measurement(tr)
                key=ident(dt,mode,s)
                row=record(dt,mode,s,d,cells,'B1 independent')
                rows[key]=row
                with progress.open('a') as file:file.write(json.dumps(dict(code=stamp,key=key,row=row),allow_nan=False)+'\n')
            print(mode,dt,start+len(batch),'/',len(specs),flush=True)
    result=[rows[ident(dt,mode,s)] for dt,mode in DT_MODES for s in cases(mode)]
    obj=dict(model='flow/0000/000',checkpoint_sha256=SHA,code_sha256=stamp,
             input_reference_sha256={name:hashlib.sha256((args.reference/name).read_bytes()).hexdigest()
                  for name in ['journal-tuning.json','responses.npz']},phases_turns=PHASES,
             cell_order=CELLS,adapt_s=136/50, gray_s=1, reference_hz=50,
             inband_probes=[{'carrier_hz':f,'theta_hz':m} for f,m in INBAND],
             rows=summarize(result))
    args.output.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
