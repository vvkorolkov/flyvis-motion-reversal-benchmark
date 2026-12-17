"""Individual carrier-frequency map for the first-order correlator (A2).

Examples: python3 benchmark/map_individual.py --output benchmark/data/carrier-map.json
Requires NumPy for candidate ranking. All reported sign decisions use rational
enclosures, including bounds on the cosine of the requested carrier frequency.
"""
import argparse
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from map_certificates import individual_lower_cos_interval

MU, FLOOR = F(11,32), F(1,8)
RHO = F(43,50)
# Rational enclosure for pi computed below by Machin's formula.
def atan_bounds(x, terms):
    partial = sum((-1)**j*x**(2*j+1)/(2*j+1) for j in range(terms))
    other = partial + (-1)**terms*x**(2*terms+1)/(2*terms+1)
    return min(partial,other), max(partial,other)


def pi_bounds():
    aa, ab = atan_bounds(F(1,5), 28)
    ba, bb = atan_bounds(F(1,239), 10)
    return 16*aa-4*bb, 16*ab-4*ba


PI_LO, PI_HI = pi_bounds()


def cos_enclosure(lo, hi):
    """|cos(x)-cos(mid)| <= |x-mid|, rational Taylor remainder on [0,pi]."""
    mid = (hi+lo)/2
    x = F(round(mid*10**18),10**18)
    term = F(1)
    total = term
    for j in range(1,23):
        term *= -x*x / (2*j*(2*j-1))
        total += term
    error = max(abs(x-lo),abs(x-hi)) + abs(x)**45 / math.factorial(45)
    c = F(round(total*10**12),10**12)
    return c, abs(c-total)+error


def acos_bounds(c):
    lo,hi = F(0), F(22,7)
    for _ in range(43):
        mid = (lo+hi)/2
        val,err = cos_enclosure(mid,mid)
        if val-err > c:
            lo = mid
        elif val+err < c:
            hi = mid
        else:
            # In the reference cases |sin(omega)| > 1/2 over this bracket.
            if lo < PI_HI/6 or hi > 5*PI_LO/6:
                raise ArithmeticError("Unexpectedly wide undecided inverse cosine")
            return mid - 3*err, mid + 3*err
    return lo,hi


def min_quadratic(poly):
    c,b,a = poly
    low = min(c-b+a,c+b+a)
    if a>0 and abs(b)<=2*a:
        low = min(low,c-b*b/(4*a))
    return low


def energy_bound(c, err, rho):
    """Bound 1+V/mu² min_x H(x) using an exact polynomial on [-1,1]."""
    z = 1+rho*rho
    den = (z*z-4*rho*rho*(1-c*c), -4*z*rho*c, 4*rho*rho)
    num = (-2*rho*c*(z-2*rho*c),z*(z-2*rho*c),0)
    # |dN/dc| <= 2*rho*(2*z+4*rho) and |dD/dc| <= 8*rho²+4*z*rho.
    def certified(h):
        poly = [n-h*d for n,d in zip(num,den)]
        loss = err*(2*rho*(2*z+4*rho)+abs(h)*(8*rho*rho+4*z*rho))
        return min_quadratic(poly)>=loss

    lo,hi = F(-4096),F(2)
    if not certified(lo):
        raise ArithmeticError("Could not initialize uniform lower bound")
    for _ in range(30):
        mid = (lo+hi)/2
        if certified(mid):
            lo=mid
        else:
            hi=mid
    variance=(1-MU)*(MU-FLOOR)
    return 1+variance*min(lo,0)/(MU*MU)


def candidates():
    """Rank fixed deterministic phase-ordered pulses plus reference witnesses."""
    result={'constant': np.array([11],dtype=np.int64)}
    for p in range(2,81):
        for q in range(1,p//2+1):
            if math.gcd(p,q)!=1:
                continue
            phases=(np.arange(p,dtype=np.int64)*q)%p
            result[f'phase-{p}-{q}']=np.where(phases<p//4,32,
                np.where(phases==p//4,4+7*(p%4),4))
    for n in (10,100):
        result[f'block-{n}']=np.array(([4,32,4,4,4,4]*(3*n)
            +[4,32,32,4,4,4,4,32,32,4,4,4,4]*(2*n)),dtype=np.int64)
    result['block-136']=np.array([4,4,4,32,4,4]*10+
        [32 if t in (3,4,9,10,15,16) else 4 for t in range(19)]*4)
    result['three']=np.array([25,4,4])
    for key,g in result.items():
        if np.min(g)<4 or np.max(g)>32 or sum(map(int,g)) != 11*len(g):
            raise ArithmeticError(key)
    return result


def packed(gains):
    groups = {}
    for key,g in gains.items():
        p=len(g)
        e=np.abs(np.fft.rfft(g)/(p*11))**2
        e[1:]*=2
        if p%2==0:
            e[-1]/=2
        groups.setdefault(p,[]).append((key,e))
    return [(np.cos(np.arange(p//2+1)*2*np.pi/p),
             [key for key,_ in rows],np.stack([e for _,e in rows]))
            for p,rows in groups.items()]


def winner(groups, c, rho):
    a=float(rho);c=float(c);z=1+a*a
    best_score, best_name=float('inf'),None
    for x,keys,rows in groups:
        h=(z-2*a*c)*(z*x-2*a*c)/((z-2*a*c*x)**2-4*a*a*(1-c*c)*(1-x*x))
        scores=rows@h
        i=int(np.argmin(scores))
        if scores[i]<best_score:
            best_score,best_name=float(scores[i]),keys[i]
    return best_name


def score_interval(gain,c,err,rho,nlags=160):
    """Direct lag sum using integer-domain correlations; gain is in units of 1/32."""
    p=len(gain)
    mean=F(sum(map(int,gain)),32*p)
    bound=F(int(np.dot(gain,gain)),1024*p)
    prev,cur=F(0),F(1)
    power,total=F(1),F(0)
    for lag in range(1,nlags+1):
        correlation=F(int(np.dot(gain,np.roll(gain,lag))),1024*p)
        total+=power*cur*correlation
        prev,cur=cur,2*c*cur-prev
        power*=rho
    fac=(1-2*rho*c+rho*rho)/(mean*mean)
    answer=fac*total
    # U_(l-1)(cos w)=sin(lw)/sin(w), bounded in magnitude by l.
    # Expand U as a sum of l unit exponentials, paired into cosines.
    # |T'_k|=k|sin(kw)/sin(w)| <= k², so |U'_(l-1)| <= l³.
    tail=power*((nlags+1)-nlags*rho)/(1-rho)**2
    first=1/(1-rho)**2
    cubic=(1+4*rho+rho*rho)/(1-rho)**4
    error=bound*(fac*tail+err*(2*rho*first+(1+rho)**2*cubic)/(mean*mean))
    return answer-error,answer+error


def summarize(label, c, err, freq, rho, groups, gains):
    key=winner(groups,c,rho)
    lo,hi=score_interval(gains[key],c,err,rho, 520 if rho>F(9,10) else 180)
    energy = energy_bound(c,err,rho)
    lb = max(energy, individual_lower_cos_interval(rho,FLOOR,c-err,c+err,mean=MU))
    if hi<lb:
        raise ArithmeticError("Certificate/witness mismatch")
    status='witness' if hi<0 else ('excluded' if lb>=0 else 'unknown')
    # Round the public bounds outward, conservatively across platforms.
    return dict(label=label,frequency_cycles_per_frame=freq,rho=float(rho),
                energy_lower=math.floor(energy*10**8)/10**8,
                certified_lower=math.floor(lb*10**8)/10**8,
                witness_upper=math.ceil(hi*10**8)/10**8,
                witness_score=round(float((hi+lo)/2),9),period=len(gains[key]),
                witness=key,status=status)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    gains=candidates()
    groups=packed(gains)
    rows=[]
    for n in range(1,50):
        f=F(n,100); c,err=cos_enclosure(2*PI_LO*f,2*PI_HI*f)
        rows.append(summarize(f'grid-{n:02}',c,err,float(f),RHO,groups,gains))
    sensitivity=[]
    for name,c in [('A',F(2,3)),('B',F(-1,3))]:
        freq = math.acos(float(c))/(2*math.pi)
        rows.append(summarize(name,c,0,freq,RHO,groups,gains))
        lo,hi=acos_bounds(c)
        for ratio in (F(9,10),F(11,10)):
            cp,err=cos_enclosure(lo*ratio,hi*ratio)
            sensitivity.append(summarize(f'{name}-carrier-{ratio}',cp,err,
                               freq*float(ratio),RHO,groups,gains))
        for rho in map(F,('0.774','0.859','0.875','0.946','0.95')):
            sensitivity.append(summarize(f'{name}-retention',c,0,freq,rho,groups,gains))
    strobe=[]
    for p in (5,6,12):
        gain=np.zeros(p,dtype=np.int64)
        gain[0]=32
        for rho in map(F,('0.5','0.7','0.86','0.95')):
            data=dict(period=p,rho=float(rho),mean_gain=str(F(1,p)))
            for s,c in [('A',F(2,3)),('B',F(-1,3))]:
                lo,hi=score_interval(gain,c,0,rho,480)
                data[s]=round(float((lo+hi)/2),8)
                if hi>=0: raise ArithmeticError("Flash reversal failed")
            strobe.append(data)
    result=dict(rho=float(RHO),floor=str(FLOOR),mean=str(MU),
          endpoint_note='At zero and Nyquist the sine-weighted constant control vanishes.',
          tested_waveforms=len(gains),rows=sorted(rows,key=lambda r:r['frequency_cycles_per_frame']),
          sensitivity=sensitivity,strobe=strobe)
    data=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(data,encoding='utf-8')
    else:
        print(data,end='')


if __name__=='__main__':
    main()
