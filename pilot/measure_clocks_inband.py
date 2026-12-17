"""Additional 100-Hz in-band control-strength calibration for B1.

Run after or independently of measure_clocks.py. Fit no network parameters.
The 0.5 through 12 Hz knots at the supplement's native display follow the
same spatial stimulus, time windows, gain and paired readout as B1.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from measure_clocks import record,get_movie
from journal_engine import FullNetwork,odd_measurement,SHA

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--threads',type=int,default=4)
    args=cli.parse_args()
    engine=FullNetwork(args.threads)
    rows=[]
    for dt in (10,5):
        for first in range(1,25,6):
            specs=[('tuning','constant',k/2,272,0) for k in range(first,first+6)]
            movies=np.concatenate([get_movie(engine.cols,s,'100-native') for s in specs])
            y=engine.run(movies,dt=dt/1000,display_hz=100,adapt=272)
            for i,s in enumerate(specs):
                d,cells=odd_measurement(y[i*4:i*4+4])
                rows.append(record(dt,'100-native',s,d,cells,'B1 in-band native 100 Hz'))
            print(dt,first+5,flush=True)
    args.output.write_text(json.dumps(dict(model='flow/0000/000',checkpoint_sha256=SHA,rows=rows),
                                      indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
