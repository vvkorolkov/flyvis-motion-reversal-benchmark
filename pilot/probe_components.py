"""B3 component-superposition assay on released FlyVis network 000.

The measure subcommand needs FlyVis 1.2.0 and a C99/OpenMP compiler.
Each planned signed contrast component has amplitude 0.37*g. The score window
contains a whole number of cycles at all component frequencies. The report
subcommand uses the independent B1/B3.1 full-amplitude tuning grids.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from journal_engine import CELLS, PHASES, SHA, FullNetwork, odd_measurement

PAIRS = [(15.2,16.6),(15.2,18.8),(12.,16.6),(6.6,12.2),
         (6.6,4.),(15.2,7.6),(4.,2.)]
PARTS = ('C','U','L','UL','CU','CL','CUL')
GAIN = 11/32
SMALL = 7/64
FREQ_DISPLAY = 50
WINDOW = 250
ADAPT = 136


def lines(f, theta):
    return {'C': (f, GAIN), 'U': (round(f+theta, 8), SMALL),
            'L': (round(f-theta, 8), SMALL)}


def components():
    unique = {}
    pairs = []
    for f, theta in PAIRS:
        spectrum = lines(f, theta)
        component = {key: tuple(spectrum[s] for s in key) for key in PARTS}
        # Full-amplitude controls for actual signed component frequencies. The
        # 250-frame stimulus, initial phases, timing and dt exactly match.
        for key, (nu, _) in spectrum.items():
            component['T'+key] = ((nu, GAIN),)
        names = {}
        for key, signature in component.items():
            if signature not in unique:
                unique[signature] = f'movie-{len(unique)+1:03d}'
            names[key] = unique[signature]
        pairs.append(dict(carrier_hz=f, modulation_hz=theta, condition=names))
    return unique, pairs


def movies(columns, wavelength, signature):
    frame = np.arange(-ADAPT, WINDOW)
    space = columns[None, :] / wavelength
    batch = []
    for phase in PHASES:
        for direction in (1, -1):
            lum = np.full((len(frame),len(columns)), .5)
            for f, amplitude in signature:
                temporal = frame[:,None]*f/FREQ_DISPLAY + phase
                lum += .37*amplitude*np.cos(2*np.pi*(space-direction*temporal))
            if lum.min() < 0 or lum.max() > 1:
                raise ValueError('luminance out of bounds')
            batch.append(lum.astype(np.float32))
    return batch


def measure(args):
    source = Path(__file__)
    checksum = hashlib.sha256(source.read_bytes()+
                              source.with_name('journal_engine.py').read_bytes()).hexdigest()
    manifest, pairs = components()
    partial = args.output.with_suffix('.jsonl')
    rows = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            item = json.loads(line)
            if item['stamp']!=checksum:
                raise ValueError('source changed since previous measurement')
            row = item['row']
            rows[row['dt_ms'],row['wavelength'],row['name']] = row
    engine = FullNetwork(args.threads)
    for dt in (10,20,5):
        for wavelength in (12,16):
            pending = [(s,k) for s,k in manifest.items() if (dt,wavelength,k) not in rows]
            for j in range(0,len(pending),6):
                batch = pending[j:j+6]
                stim = np.concatenate([movies(engine.cols,wavelength,s) for s,_ in batch])
                traces = engine.run(stim,dt=dt/1000,display_hz=FREQ_DISPLAY,adapt=ADAPT)
                for i,(signature,name) in enumerate(batch):
                    d,cells = odd_measurement(traces[4*i:4*i+4])
                    row = dict(dt_ms=dt,wavelength=wavelength,name=name,
                               signed_frequency_gain=signature, D_phase=d.tolist(),
                               D=float(d.mean()),mean_cell_activity=cells.tolist())
                    rows[dt,wavelength,name] = row
                    with partial.open('a') as file:
                        file.write(json.dumps(dict(stamp=checksum,row=row),allow_nan=False)+'\n')
                print('components',dt,wavelength,j+len(batch),'/',len(pending),flush=True)
    obj = dict(model='flow/0000/000',checkpoint_sha256=SHA,code_sha256=checksum,
               cell_order=CELLS,phases_turns=PHASES,mirror_order=(1,-1),display_hz=FREQ_DISPLAY,
               gray_s=1,adapt_reference_frames=ADAPT,scored_reference_frames=WINDOW,
               contrast_multiplier=.37,mean_gain=GAIN,modulation_depth=2*SMALL,
               wavelength_units='retinal azimuth-coordinate columns per spatial cycle',
               synthesis='each line: .37 times gain times cos(2pi*(v/wavelength-direction*(frequency*t+phase))); add .5 once',
               pairs=pairs,rows=list(rows.values()))
    args.output.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def main():
    options=argparse.ArgumentParser(description=__doc__)
    options.add_argument('--threads',type=int,default=3)
    options.add_argument('--output',type=Path,required=True)
    args=options.parse_args()
    measure(args)


if __name__=='__main__':
    main()
