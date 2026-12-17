"""Reconstruct source evidence for each point of the analytic feasibility map."""
import argparse
import json
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

from map_certificates import COSINES, individual_lower
from word_certificate import point_bound
from word_witness import finite_bound, pick

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'data/joint-map.json'
PROPOSALS=ROOT/'data/feasibility-proofs.json'
OUTPUT=ROOT/'data/feasibility-map.json'


def discover():
    from propose_word_certificate import propose
    from scipy.optimize import minimize_scalar
    from propose_word_certificate import solve
    base=json.loads(BASE.read_text())
    proofs={}
    for r in base['rows']:
        rho, b = Q(r['rho']), Q(r['floor'])
        key=r['rho']+' '+r['floor']; case={}
        if r['status']!='shared':
            for name,scenes in [('joint',(0,1)),('A',(0,)),('B',(1,))]:
                candidate=pick(rho,b,scenes)
                if candidate and all(finite_bound(candidate,rho,b,i)<0 for i in scenes):
                    case[name]=candidate
            if 'joint' not in case and 'A' not in case and individual_lower(rho,b,COSINES[0])<0:
                for k in (6,9,12):
                    dual=propose(rho,b,k)
                    if point_bound(dual,rho,b)>=0:
                        case['individual_dual']=dual; break
            if (r['status']=='unknown' and 'individual_dual' not in case and 'joint' not in case
                    and individual_lower(rho,b,COSINES[0])<0):
                for k in (6,9,12):
                    def objective(lam):
                        d,_=solve(float(rho),float(b),k,256,float(lam))
                        density=(11/32-float(b))/(1-float(b))
                        scale=(1-float(b))**2/(11/32)**2
                        return -(1+d[0]+d[1]*density+d[2]*scale*density*(1-density)-scale*density*density*sum(d[3:]))
                    search=minimize_scalar(objective,bounds=(0.,1.),method='bounded',options={'xatol':.002})
                    if search.fun>-.0001: continue
                    weight=Q(round(search.x*10000),10000)
                    dual=propose(rho,b,k,weight)
                    if point_bound(dual,rho,b)>=0:
                        case['joint_dual']=dual; break
        proofs[key]=case
    return proofs


def classify(proofs):
    base=json.loads(BASE.read_text())
    cells=[]
    for r in base['rows']:
        rho, b = Q(r['rho']), Q(r['floor'])
        case=proofs[r['rho']+' '+r['floor']]
        witness={}
        for name,scenes in [('joint',(0,1)),('A',(0,)),('B',(1,))]:
            if name in case:
                witness[name]=[float(finite_bound(case[name],rho,b,i)) for i in scenes]
                if max(witness[name])>=0: raise ValueError("Proposed witness failed")
        lower=individual_lower(rho,b,COSINES[0])
        if 'individual_dual' in case:
            if Q(case['individual_dual']['weight'])!=1: raise ValueError("Expected a slow-only certificate")
            lower=max(lower,point_bound(case['individual_dual'],rho,b))
        joint=Q(r['lower'])
        if 'joint_dual' in case: joint=max(joint,point_bound(case['joint_dual'],rho,b))
        shared=r['status']=='shared' or 'joint' in witness
        if (shared and max(joint,lower)>=0) or ('A' in witness and lower>=0):
            raise ValueError("A certified witness contradicts a bound")
        a=('witness' if shared or 'A' in witness else 'excluded' if lower>=0 else 'unknown')
        st=('shared' if shared else 'excluded_A' if lower>=0 else
            'separate' if joint>=0 and 'A' in witness and 'B' in witness else 'unknown')
        cells.append(dict(rho=r['rho'],floor=r['floor'],status=st,slow=a,
                          joint_lower=float(joint),slow_lower=float(lower),upper=witness))
    return dict(retentions=base['retentions'],floors=base['floors'],rows=cells,
                totals=dict(Counter(r['status'] for r in cells)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--discover',action='store_true')
    cli.add_argument('--output',type=Path,default=None)
    args=cli.parse_args()
    if args.discover:
        proof=discover()
        PROPOSALS.write_text(json.dumps(proof,separators=(',',':'))+'\n')
    data=classify(json.loads(PROPOSALS.read_text()))
    if args.output: args.output.write_text(json.dumps(data,indent=2)+'\n')
    print(data['totals'])
