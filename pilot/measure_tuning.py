"""Independently measure the constant-contrast tuning curve of FlyVis 000."""
from pathlib import Path
import argparse
import json
import math
import platform
import time
import numpy as np
from journal_engine import FullNetwork,PHASES,CELLS,MU,SHA,grating,odd_measurement


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--pilot-reference",type=Path,required=True,help="released original pilot/results")
    cli.add_argument("--threads",type=int,default=4)
    cli.add_argument("--chunk",type=int,default=4,help="frequencies per batch")
    a=cli.parse_args()
    n=FullNetwork(a.threads)
    freqs=sorted(set([i*.5 for i in range(51)]+[50*math.acos(c)/(2*math.pi) for c in (2/3,-1/3)]))
    with np.load(a.pilot_reference/'responses.npz') as data:
        reference=data['A__memory_A136']
    with np.load(a.pilot_reference/'stimuli.npz') as data:
        if not np.array_equal(data['v_columns'],n.cols): raise ValueError("retinal column ordering")
        movies=data['A__memory_A136']
    replay=n.run(movies)
    diff=float(np.max(abs(replay.astype(float)-reference)))
    if diff>2e-4: raise RuntimeError(f"official model trace differs by {diff}")
    print("Stored population trace replay vs original full FlyVis:",diff,flush=True)
    rows=[]
    tick=time.monotonic()
    for start in range(0,len(freqs),a.chunk):
        group=freqs[start:start+a.chunk]
        generated=[grating(n.cols,f,[MU],p,d) for f in group for p in PHASES for d in (1,-1)]
        responses=n.run(generated)
        for j,f in enumerate(group):
            D,cells=odd_measurement(responses[4*j:4*j+4])
            rows.append(dict(frequency_hz=f,D=float(np.mean(D)),D_phase=D.tolist(),
                             mean_cell_activity=cells.tolist()))
        print(len(rows),"/",len(freqs),"frequencies, elapsed",round(time.monotonic()-tick,2),flush=True)
    obj=dict(model="flow/0000/000",checkpoint_sha256=SHA,display_hz=50,dt_s=.01,mean=MU,
             gray_s=1,adapt_frames=136,score_frames=272,wavelength_columns=12,amplitude=.37,
             phases_turns=PHASES,directions=[1,-1],cell_order=CELLS,roi_radius=5,cells_per_type=91,
             reference_trace_max_abs_error=diff,reference_trace_values=int(reference.size),
             model_software="flyvis 1.2.0",simulation="full graph, CPU, float32 Euler",
             spatial_motion="horizontal v",frequency_axis="Hz",rows=rows)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
