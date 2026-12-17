"""Intervene on checkpoint-000 synaptic transmission after intact gray adaptation.

Measure with FlyVis 1.2.0 and the independent engine. Report against the raw,
unmodified B3 condition files with report_synapse.py.
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import journal_engine as core
import probe_components as component

STEPS = (20,10)
MODES = ('intact','leaky_0.1','tangent')
GAINS = (1/32,1/16,1/8,11/64,11/32,1/2,3/4,1.)
WEIGHTS = np.array([.5,.5,-.5,-.5])


def altered_function():
    """Keep the documented integrator and replace only its presynaptic transfer."""
    signature = 'int *roi,int members,float *readout)'
    expression = 'fmaxf(0,x[n*batch+k])'
    assert core.SOURCE.count(signature)==core.SOURCE.count(expression)==1
    source = core.SOURCE.replace(signature,signature[:-1]+',float *anchor,int mode)')
    transfer = ('(mode==1 ? fmaxf(0,x[n*batch+k])+0.1f*'
                '(fminf(0,x[n*batch+k])-fminf(0,anchor[n])) : '
                '(anchor[n]>0 ? x[n*batch+k] : 0.0f))')
    source = source.replace(expression,transfer)
    tmp = tempfile.TemporaryDirectory(prefix='flyvis-b4-synapse-')
    cfile = Path(tmp.name)/'changed.c'
    library = cfile.with_suffix('.so')
    cfile.write_text(source)
    subprocess.run([os.environ.get('CC','cc'),'-std=c99','-O3','-march=native',
                    '-ffp-contract=off','-fopenmp','-shared','-fPIC',str(cfile),'-lm',
                    '-o',str(library)],check=True)
    library = ctypes.CDLL(str(library))
    return tmp,library


def specifications():
    return ([dict(family='calibration',name='calibration',frequency_hz=2.,gain=11/32,n=275)]
            + [dict(family='contrast',name=f'g{g}',frequency_hz=5.5,gain=g,n=273)
               for g in GAINS]
            + [dict(family='components',name=k,n=250) for k in ('C','U','L','CUL')]
            + [dict(family='quarter',name=f'K{k}_{b}',gap=k,background=b,
                    n=(4*(k+2))*math.ceil(272/(4*(k+2))))
               for k,b in [(0,.5),(4,0.),(4,.5),(4,1.)]])


def movie(cols, spec):
    n = spec['n']
    if spec['family'] in ('contrast','calibration'):
        return np.asarray([core.grating(cols,spec['frequency_hz'],[spec['gain']],ph,d,
                                        wavelength=12,scored=n)
                           for ph in core.PHASES for d in (1,-1)])
    if spec['family']=='components':
        lines = component.lines(4,2)
        return np.asarray(component.movies(cols,12,[lines[k] for k in spec['name']]))
    gap = spec['gap']
    frame = np.arange(-136,n)
    on = frame % (gap+2) < 2
    turns = (frame // (gap+2))/4
    bg = np.where(on,.5,spec['background'])[:,None]
    return np.asarray([bg+.37*on[:,None]*np.cos(
        2*np.pi*(cols[None,:]/12-d*(turns[:,None]+ph)))
        for ph in core.PHASES for d in (1,-1)],np.float32)


def run(args):
    digest = hashlib.sha256(b''.join(Path(__file__).with_name(name).read_bytes() for name in
        (Path(__file__).name,'journal_engine.py','probe_components.py'))).hexdigest()
    engine = core.FullNetwork(args.threads)
    original = engine.fn
    tmp,library = altered_function()
    altered = library.steps
    altered.argtypes = original.argtypes+[ctypes.c_void_p,ctypes.c_int]
    altered.restype = None
    tasks = specifications()
    rows = []
    metadata = {}
    for millis in STEPS:
        dt=millis/1000
        held=round(1/(50*dt))
        engine.fn = original
        anchor = engine.bias[:,None].copy()
        gray = np.full((round(1/dt),len(engine.cols),1),.5,np.float32)
        engine._advance(anchor,gray,dt,1,False)
        metadata[millis] = dict(anchor_min=float(anchor.min()),anchor_max=float(anchor.max()),
                                positive_branch_cells=int(np.count_nonzero(anchor>0)),
                                cells=anchor.size,anchor_sha256=hashlib.sha256(anchor.tobytes()).hexdigest())
        for mode in MODES:
            if mode=='intact':
                engine.fn = original
            else:
                intervention = MODES.index(mode)
                engine.fn = lambda *p: altered(*p,anchor.ctypes.data,intervention)
            for k in range(0,len(tasks),6):
                ss = tasks[k:k+6]
                longest = max(s['n'] for s in ss)
                movies = [np.pad(movie(engine.cols,s),((0,0),(0,longest-s['n']),(0,0)),mode='edge') for s in ss]
                incoming = np.concatenate(movies).transpose(1,2,0)
                state = np.repeat(anchor,incoming.shape[-1],axis=1)
                out = engine._advance(state,incoming,dt,held,True)
                trace = out[136*held:].reshape(-1,held,4,incoming.shape[-1]).mean(axis=1).transpose(2,0,1)
                for i,s in enumerate(ss):
                    cells = state[:,i*4:i*4+4]
                    y = trace[i*4:i*4+4,:s['n']]
                    row = dict(**s,dt_ms=millis,intervention=mode)
                    finite = bool(np.isfinite(y).all() and np.isfinite(cells).all())
                    row['finite'] = finite
                    if finite:
                        d,c = core.odd_measurement(y)
                        # Same-length early and late segments assess transients.
                        n2=s['n']//2
                        de,_ = core.odd_measurement(y[:,:n2])
                        dl,_ = core.odd_measurement(y[:,-n2:])
                        row.update(D=float(d.mean()),D_phase=d.tolist(),mean_cell_activity=c.tolist(),
                                   subtype_mirror_by_phase=((c[:,0]-c[:,1])/2).tolist(),
                                   early_D_phase=de.tolist(),late_D_phase=dl.tolist(),
                                   max_abs_scored_subtype=float(np.max(np.abs(y))),
                                   max_abs_final_any_node=float(np.max(np.abs(cells))))
                    rows.append(row)
                print('synapse',millis,mode,k+len(ss),'/',len(tasks),flush=True)
    args.output.write_text(json.dumps(dict(model='flow/0000/000',checkpoint_sha256=core.SHA,
        code_sha256=digest,wavelength=12,display_hz=50,cell_order=core.CELLS,
        mirror_order=[1,-1],phases_turns=core.PHASES,gray_s=1,adapt_reference_frames=136,
        gray_anchor=metadata, rows=rows),indent=2,allow_nan=False)+'\n')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--threads',type=int,default=4)
    cli.add_argument('--output',required=True,type=Path)
    run(cli.parse_args())


if __name__=='__main__':
    main()
