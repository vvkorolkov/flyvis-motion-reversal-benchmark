"""Propose and certify reversals from concatenated periodic pulse trains.

Each motif is a rational gain rotating through equally spaced phase bins.
Two or three long runs with rational duration shares impose exactly the
target mean. Cyclic junctions have a rigorous absolute cost in the score.
"""
import math
from fractions import Fraction as Q
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
from map_certificates import COSINES, MU

@lru_cache(None)
def motifs():
    out = [(1, 1, 0), (1, 1, 1)]
    for p in range(2, 29):
        for step in range(1, p//2+1):
            if math.gcd(p, step)==1:
                out.extend((p,step,high) for high in range(1,p))
    return out


@lru_cache(None)
def powers():
    result = {}
    for j,(p,step,high) in enumerate(motifs()):
        pulse = (np.arange(p)*step % p < high)
        spectrum = abs(np.fft.rfft(pulse)/p)**2
        spectrum[1:] *= 2
        if p % 2 == 0: spectrum[-1] /= 2
        result.setdefault(p,[]).append((j,spectrum))
    return {p:(np.array([j for j,_ in v]), np.stack([s for _,s in v])) for p,v in result.items()}


@lru_cache(None)
def raw_scores(rho):
    r=float(rho); z=1+r*r
    result=np.zeros((2,len(motifs())))
    for p,(ids,spec) in powers().items():
        x=np.cos(2*np.pi*np.arange(p//2+1)/p)
        for i,c in enumerate(COSINES):
            c=float(c)
            h=(z-2*r*c)*(z*x-2*r*c)/((z-2*r*c*x)**2-4*r*r*(1-c*c)*(1-x*x))
            result[i,ids]=spec@h
    return result


def pick(rho,floor,scenes=(0,)):
    density=(MU-floor)/(1-floor)
    means=np.array([high/p for p,step,high in motifs()])
    x=float(floor); scores=(raw_scores(rho)*(1-x)**2+x*x+2*x*(1-x)*means)/float(MU)**2
    aeq=np.vstack((np.ones_like(means),means))
    if len(scenes)==1:
        res=linprog(scores[scenes[0]],A_eq=aeq,b_eq=[1,float(density)],bounds=(0,None))
        shares=res.x
    else:
        res=linprog(np.r_[np.zeros_like(means),1],A_eq=np.c_[aeq,[0,0]],
                    b_eq=[1,float(density)],A_ub=np.c_[scores,[-1,-1]],b_ub=[0,0],
                    bounds=[(0,None)]*len(means)+[(None,None)])
        shares=res.x[:-1]
    if not res.success: raise RuntimeError(res.message)
    ids=np.flatnonzero(shares>1e-8)
    if res.fun>=0: return None
    # Rationalize one free share, then solve the mean and sum exactly.
    ids=sorted(ids,key=lambda i:means[i])
    sel=[motifs()[i] for i in ids]
    dens=[Q(high,p) for p,_,high in sel]
    extra=[Q(round(shares[ids[1]]*10**7),10**7)] if len(ids)==3 else []
    if len(ids)==1: q=[Q(1)]
    else:
        u=(density-sum(v*y for v,y in zip(extra,dens[1:-1]))-(1-sum(extra))*dens[0])/(dens[-1]-dens[0])
        q=[1-u-sum(extra),*extra,u]
    return [[p,step,high,str(v)] for (p,step,high),v in zip(sel,q)]


@lru_cache(None)
def motif_score(p,step,high,rho,c,floor):
    g=[Q(1) if (j*step)%p<high else floor for j in range(p)]
    a,b=Q(1),Q(0)
    re=im=Q(0)
    for lag in range(1,p+1):
        a,b=rho*(c*a-(1-c*c)*b),rho*(a+c*b)
        corr=sum(y*g[(i-lag)%p] for i,y in enumerate(g))/p
        re+=a*corr; im+=b*corr
    return (im*(1-a)+re*b)*(1-2*rho*c+rho*rho)/((1-a)**2+(1-c*c)*b*b)/rho/MU**2


def finite_bound(witness,rho,floor,scene):
    c=COSINES[scene]
    for p,step,high,_ in witness:
        if (any(type(v) is not int for v in (p, step, high)) or p < 1
                or math.gcd(step,p) != 1 or not 0 <= high <= p):
            raise ValueError("Invalid integer pulse train")
    q=[Q(s) for _,_,_,s in witness]
    if (not all(v>0 for v in q) or sum(q)!=1 or
        sum(v*(floor+(1-floor)*Q(high,p)) for (p,_,high,_),v in zip(witness,q))!=MU):
        raise ValueError("Invalid time shares or mean")
    ideal=sum(v*motif_score(p,step,high,rho,c,floor)
              for (p,step,high,_),v in zip(witness,q))
    unit=math.lcm(*[(v/p).denominator for (p,_,_,_),v in zip(witness,q)])
    period=unit*math.ceil(Q(10**9,unit))
    junction=2*len(q)*(1-2*rho*c+rho*rho)/(MU**2*period*(1-rho)**2)
    return ideal+junction
