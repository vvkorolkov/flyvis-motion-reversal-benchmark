"""Run the frozen single-checkpoint experiment and store new retinal stimuli and responses.

Set FLYVIS_ROOT_DIR to the official data root containing results/flow/0000/000.
Usage: python run_pilot.py --output ./results  (FlyVis 1.2.0, CPU)
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from importlib.metadata import version

import numpy as np
import torch
import flyvis
from flyvis.network import NetworkView

DT = 0.01
MU = 11 / 32
LOW = 1 / 8
PHASES = (0.137, 0.419)
TYPES = ('T4b', 'T5b', 'T4a', 'T5a')
MODEL_SHA = 'd0e42857e738d0315897c2d50fde9eb3fb1a3fb1f071d55dfc13d53d72bccc3f'
PROTOCOL_SHA = '697152e52d2fec7cb121d7a24efaa8c017218262b8ea0c7e29f7879fa91f2e89'
SCENES = {'calibration': np.pi/12, 'A': np.arccos(2/3), 'B': np.arccos(-1/3)}
BATCH = [(phase, direction) for phase in PHASES for direction in (1,-1)]


def hashfile(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pulse(period, highs):
    g = np.full(period, LOW)
    g[highs] = 1
    return g


def panel():
    p13 = pulse(13,[0,6,12])
    p13[7] = MU
    p136 = np.concatenate([pulse(6,[3])]*10 + [pulse(19,[3,4,9,10,15,16])]*4)
    result = {'constant': np.array([MU]), 'delay_A8': pulse(8,[0,4]),
              'delay_B8': pulse(8,[0,3]), 'delay_opt8': pulse(8,[0,1]),
              'memory_A136': p136, 'memory_B3': np.array([25/32,LOW,LOW]),
              'memory_shared13': p13}
    for gain in result.values():
        if gain.mean() != MU or not (LOW <= min(gain) <= max(gain) <= 1):
            raise ValueError('invalid gain')
    return result


def generate(scene, gain, all_v):
    # Only 31 distinct spatial luminances per frame. Broadcast to all input cells
    # carrying the same v coordinate when driving the model.
    p = len(gain)
    frames = 273 if p == 1 else p*math.ceil(272/p)
    n = np.arange(-136, frames)
    space = 2*np.pi*all_v[None,:]/12
    batch = []
    for phase, direction in BATCH:
        theta = space - direction*(SCENES[scene]*n[:,None] + 2*np.pi*phase)
        lum = 0.5 + 0.37*gain[n % p, None]*np.cos(theta)
        batch.append(lum.astype(np.float32))
    return np.stack(batch)


def ids(network):
    n = network.connectome.nodes
    u, v = n.u[:].astype(int), n.v[:].astype(int)
    types = n.type[:].astype(str)
    radius = np.maximum.reduce([abs(u),abs(v),abs(u+v)])
    cells = [np.flatnonzero((types==name) & (radius<=5)) for name in TYPES]
    if not all(len(ix)==91 for ix in cells):
        raise ValueError('unexpected readout cell counts')
    phot = np.asarray(network.stimulus.input_index)
    if phot.shape != (8,721) or not np.all(v[phot] == v[phot[0]][None,:]):
        raise ValueError('unexpected input mapping')
    return cells, phot, v[phot[0]]


def run(output, threads):
    if version('flyvis') != '1.2.0':
        raise RuntimeError('expected official FlyVis 1.2.0')
    if flyvis.device.type != 'cpu':
        raise RuntimeError('set CUDA_VISIBLE_DEVICES to an empty string for a CPU match')
    if hashfile(Path(__file__).with_name('protocol-000-original.md')) != PROTOCOL_SHA:
        raise RuntimeError('protocol hash mismatch')
    torch.set_num_threads(threads)
    out = Path(output)
    out.mkdir(exist_ok=True, parents=True)
    for name in ['stimuli.npz', 'responses.npz','run.json']:
        if (out/name).exists():
            raise FileExistsError(out/name)
    view = NetworkView('flow/0000/000')
    checkpoint = view.get_checkpoint()
    if hashfile(checkpoint) != MODEL_SHA:
        raise ValueError('checkpoint hash mismatch')
    net = view.init_network(checkpoint='best')
    net.eval()
    net.clamp()
    readout, inputs, v = ids(net)
    distinct_v, inverse = np.unique(v, return_inverse=True)
    tensor = lambda x: torch.as_tensor(x, device='cpu')
    readout = [tensor(i) for i in readout]
    inputs = tensor(inputs)
    inverse = tensor(inverse)
    raw_stim = {'v_columns': distinct_v}
    response = {}
    p = net._param_api()
    width = len(net.connectome.nodes.type)
    x = torch.zeros(len(BATCH),width,device='cpu')
    x[:,inputs]=0.5
    # The official initialization and step routines are the same routines as Network.forward.
    gray = net._initial_state(p, len(BATCH))
    for _ in range(100):
        gray = net._next_state(p,gray,x,DT)
    # Direct equivalence check to the public simulate entry point incl. stimulus broadcast.
    test = torch.full((len(BATCH),2,1,721),0.5,device='cpu')
    ref = net.simulate(test,dt=DT,initial_state=gray)[:,-1,:]
    s = net._next_state(p,gray,x,DT)
    s = net._next_state(p,s,x,DT)
    reference_diff = float((s.nodes.activity - ref).abs().max())
    if reference_diff > 1e-6:
        raise ValueError(f'official forward agreement: {reference_diff:g}')
    begin = time.monotonic()
    for scene in SCENES:
        for label, gain in panel().items():
            if scene == 'calibration' and label != 'constant':
                continue
            key = f'{scene}__{label}'
            movie = generate(scene,gain,distinct_v)
            raw_stim[key] = movie
            # pre-render per display frame, sharing a scalar per horizontal column.
            frames = tensor(movie)[:,:,inverse]
            states = gray
            means = []
            for i in range(movie.shape[1]):
                x[:,inputs] = frames[:,i,None,:]
                pair = []
                for _ in range(2):
                    states = net._next_state(p,states,x,DT)
                    if i >= 136:
                        values = states.nodes.activity
                        pair.append(torch.stack([values[:,idx].mean(1) for idx in readout],dim=1))
                if pair:
                    means.append((pair[0]+pair[1])*0.5)
            series = torch.stack(means,dim=1).numpy()
            if not np.isfinite(series).all():
                raise FloatingPointError(key)
            response[key] = series
            print(f'{key} completed, cumulative seconds {time.monotonic()-begin:.1f}',flush=True)
    np.savez_compressed(out/'stimuli.npz',**raw_stim)
    np.savez_compressed(out/'responses.npz',**response)
    meta = dict(protocol_sha256=PROTOCOL_SHA,model='flow/0000/000',
                checkpoint=Path(checkpoint).name,checkpoint_sha256=MODEL_SHA,
                connectome_sha256=hashfile(flyvis.connectome_file),python=platform.python_version(),
                packages={k:version(k) for k in ('flyvis','torch','torchvision','numpy','datamate','scipy')},
                device='cpu',num_threads=threads,dt_seconds=DT,display_hz=50,pre_gray_steps=100,
                adaptation_display_frames=136,batch_order=BATCH,cell_order=TYPES,cells_per_type=91,
                model_nodes=width,input_shape=list(inputs.shape),stimulus_columns=distinct_v.tolist(),
                gain_schedules={k:v.tolist() for k,v in panel().items()},
                raw_file_sha256={n:hashfile(out/n) for n in ('stimuli.npz','responses.npz')},
                public_forward_max_abs_difference=reference_diff)
    (out/'run.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results'))
    parser.add_argument('--threads',type=int,default=4)
    args = parser.parse_args()
    with torch.inference_mode():
        run(args.output,args.threads)
