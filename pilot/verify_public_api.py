"""Cross-check one complete pilot trace through the public FlyVis simulation entry point.

This check uses the released retinal input, the official gray steady-state initializer
and Network.simulate. It compares all four output populations over every scored frame
of the fixed A/P136, rightward, phase-0.137 condition against the archived trace.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import flyvis
from flyvis.network import NetworkView


def crosscheck(result_dir):
    torch.set_num_threads(2)
    if flyvis.device.type != 'cpu':
        raise RuntimeError('use CPU FlyVis')
    net = NetworkView('flow/0000/000').init_network()
    with np.load(result_dir/'stimuli.npz') as table:
        columns = table['v_columns']
        luminance = table['A__memory_A136'][0]
    with np.load(result_dir/'responses.npz') as table:
        target = table['A__memory_A136'][0]
    conn = net.connectome.nodes
    v_all, u_all, cell = conn.v[:], conn.u[:], conn.type[:].astype(str)
    coords = v_all[np.asarray(net.stimulus.input_index)[0]]
    sample = torch.as_tensor(luminance[:,np.searchsorted(columns,coords)])
    radius = np.maximum.reduce([abs(u_all),abs(v_all),abs(v_all+u_all)])
    roi = [torch.as_tensor(np.flatnonzero((radius<=5) & (cell==s)))
           for s in ('T4b','T5b','T4a','T5a')]
    state = net.steady_state(1.0,0.01,1)
    results = []
    # Reusing the final state across segments keeps the public API's memory bounded.
    for first in range(0,len(sample),8):
        m = sample[first:first+8].repeat_interleave(2,dim=0)[None,:,None,:]
        states = net.simulate(m,dt=0.01,initial_state=state,as_states=True)
        state = states[-1]
        for i in range(0,len(states),2):
            if first+i//2 < 136:
                continue
            steps = [torch.stack([s.nodes.activity[0,idx].mean() for idx in roi])
                     for s in states[i:i+2]]
            results.append(((steps[0]+steps[1])*0.5).numpy())
    got = np.array(results)
    if got.shape != target.shape:
        raise ValueError(f'wrong trace shape {got.shape}')
    error = float(np.max(np.abs(got.astype(float)-target)))
    if not np.isfinite(error) or error > 2e-5:
        raise ValueError(f'public simulate trace differs from archive by {error:g}')
    return {'model':'flow/0000/000','scene':'A','gain':'memory_A136','phase_turns':0.137,
            'direction':1,'scored_frames':len(target),'cell_types':4,
            'max_absolute_difference':error, 'tolerance':2e-5}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    args=parser.parse_args()
    with torch.inference_mode():
        print(json.dumps(crosscheck(args.results),indent=2))
