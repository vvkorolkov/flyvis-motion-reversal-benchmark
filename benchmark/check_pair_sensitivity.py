"""One-at-a-time sensitivity checks for the first-order grating pair.

The two speeds are angular increments. Each change leaves the other speed
and both contrast bounds fixed. Report witness-specific changes separately
from any all-period inference.
"""
import json
from fractions import Fraction as Q
from math import floor, ceil
from pathlib import Path
import numpy as np

from map_certificates import individual_lower_cos_interval
from map_individual import acos_bounds, cos_enclosure, score_interval
from map_search import DEN, FLOORS, MU, PERIODS, pulse_orders, ordered_gains, projections

BASE = Path(__file__).resolve().parent
COS = (Q(2,3),Q(-1,3))
B = Q(1,8)


def bounded_score(wave, cosine, error, rho):
    # score_interval takes integer samples in units of 1/32. Rescaling all
    # samples by the same positive factor leaves the normalized score invariant.
    lo,hi=score_interval(np.asarray(wave,dtype=np.int64),cosine,error,rho,
                         440 if rho>Q(9,10) else 170)
    return [floor(lo*10**8)/10**8,ceil(hi*10**8)/10**8]


def kernels(n, rho, cosines):
    a=float(rho); z=1+a*a
    c=np.asarray(cosines,dtype=float)[:,None]
    x=np.cos(2*np.pi*np.arange(n//2+1)/n)
    h=(z-2*a*c)*(z*x-2*a*c)/((z-2*a*c*x)**2-4*a*a*(1-c*c)*(1-x*x))
    h[...,1:] *= 2
    if n%2==0:
        h[...,-1] /= 2
    return h


def shared_search(rho, cosines, old_waves):
    best=float('inf'); witness=None
    def rank(gains,h):
        n=gains.shape[1]
        power=np.abs(np.fft.rfft(gains,axis=1)/(n*float(MU)*DEN))**2
        return (power@h.T).max(1)
    def update(gains,h):
        nonlocal best,witness
        scores=rank(gains,h);i=int(np.argmin(scores))
        if scores[i]<best:
            best,witness=float(scores[i]),list(map(int,gains[i]))
        return scores
    for wave in old_waves:
        if min(wave)>=DEN*B:
            update(np.asarray([wave]),kernels(len(wave),rho,cosines))
    for n in (*PERIODS,160,200):
        h=kernels(n,rho,cosines)
        # Add two-phase-bin rankings near the counter-moving sidebands. The
        # window extends over neighboring harmonics to cover changed speeds.
        phase_axis=2*np.pi*np.arange(n)/n
        k0,j0=[round((np.arccos(float(c))/(2*np.pi)+.024)*n) for c in cosines]
        features=[np.cos(k*phase_axis)+ampl*np.cos(j*phase_axis+phi)
                  for k in range(max(1,k0-2),k0+3)
                  for j in range(max(1,j0-3),j0+4)
                  for ampl in (.12,.26,.42,.60,.85,1.15)
                  for phi in (0,.45,.9,1.4,2.,2.6)]
        ranked=np.argsort(-np.round(features,11),axis=1,kind="stable")
        orders=np.concatenate([pulse_orders(n),ranked])
        base=ordered_gains(orders,B)
        indices=np.argsort(update(base,h),kind="stable")[:16]
        update(projections(n,B,base[indices],h[None,...],[0]*len(indices)),h)
    if min(witness)<B*DEN or max(witness)>DEN or sum(witness)!=MU*len(witness)*DEN:
        raise ArithmeticError("invalid witness")
    return witness


def main():
    old=json.loads((BASE/'data/map-witnesses.json').read_text())['waveforms']
    cases=[]
    for i in (0,1):
        for scale in (Q(9,10),Q(11,10)):
            a0,a1=acos_bounds(COS[i]); inputs=[(c,Q(0)) for c in COS]
            inputs[i]=cos_enclosure(a0*scale,a1*scale)
            rho=Q(43,50)
            wave=shared_search(rho,[c for c,_ in inputs],old)
            intervals=[bounded_score(wave,c,e,rho) for c,e in inputs]
            bounds=[individual_lower_cos_interval(rho,B,c-e,c+e) for c,e in inputs]
            lb=max(bounds)
            state="shared" if max(z[1] for z in intervals)<0 else ("excluded" if lb>=0 else "unknown")
            cases.append(dict(varied="AB"[i],angular_scale=str(scale),rho=str(rho),shared_status=state,
                              all_period_joint_lower=floor(lb*10**8)/10**8,period=len(wave),
                              integer_gain_denominator=DEN,wave=wave,scores=intervals))
    p13=[32 if j in (0,6,12) else 11 if j==7 else 4 for j in range(13)]
    memory=[]
    for scale in (Q(9,10),Q(1),Q(11,10)):
        rho=Q(19,20)*scale
        if rho>=1:
            memory.append(dict(rho=str(rho),status="outside stable first-order model"))
        else:
            vals=[bounded_score(p13,c,Q(0),rho) for c in COS]
            memory.append(dict(rho=str(rho),P13_scores=vals,
                               P13_shared=all(y<0 for _,y in vals)))
    print(json.dumps(dict(mean=str(MU),floor=str(B),speed_cases=cases,P13_retention=memory),indent=1))


if __name__=="__main__":
    main()

