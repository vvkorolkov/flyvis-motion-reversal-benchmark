"""Describe the spacing of individual and joint witness onsets at each floor.

On a 0.005 coarse grid in [0.5,0.95], locate the first sampled negative
ideal-mixture score for each objective. Search its preceding coarse cell at
0.0005 spacing. Certify reported negative signs on actual finite waveforms.
These estimates are witness-family diagnostics, not transition certificates.
"""
import argparse
import json
from fractions import Fraction as Q
from pathlib import Path

from map_search import FLOORS
from word_witness import finite_bound, pick


def trial(rho, floor, scenes):
    wave=pick(rho,floor,scenes)
    if wave and max(finite_bound(wave,rho,floor,s) for s in scenes)<0:
        return dict(rho=str(rho), wave=wave)


def search(floor, scenes):
    for coarse in range(1000,1901,10):
        if trial(Q(coarse,2000),floor,scenes):
            for i in range(max(1000,coarse-9),coarse+1):
                result=trial(Q(i,2000),floor,scenes)
                if result:
                    return result


def summarize():
    out=[]
    for floor in FLOORS:
        a=search(floor,(0,));joint=search(floor,(0,1))
        # A common witness is also a single-carrier witness.
        if joint and (not a or Q(a['rho'])>Q(joint['rho'])):
            a=joint
        out.append(dict(floor=str(floor),slow=a,joint=joint,
                        spacing=str(Q(joint['rho'])-Q(a['rho'])) if a and joint else None))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    rows=summarize()
    if args.output: args.output.write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows:
        print(r['floor'],*[float(Q(r[k]['rho'])) if r[k] else None for k in ['slow','joint']],
              float(Q(r['spacing'])) if r['spacing'] is not None else None)
