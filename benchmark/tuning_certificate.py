"""A3: exact all-period bounds for specified second-order motion detectors.

A tuning table supplies signed constant-gain motion responses on the positive
half of the display band, in Hz. Treat decimal observations as exact knots of
an explicit odd periodic *interpolant*. No certificate applies to a neural
network merely because its constant-gain tuning supplied those observations.
"""
from bisect import bisect_right
import csv
from fractions import Fraction as Q
from itertools import combinations
import json
from pathlib import Path

from map_certificates import (COSINES, MU, WEIGHT, add, gain_bounds,
                              mixed_energy_kernels, product, ratio_bound, scale,
                              shared_lower, transfer)
from verify_lowpass import ALPHA


def load_curve(path, display):
    if path.suffix.lower()=='.csv':
        with path.open(newline='') as fp:
            rows=list(csv.DictReader(fp))
    else:
        rows=json.loads(path.read_text(),parse_float=str)['rows']
    knots={}
    for row in rows:
        f=Q(str(row['frequency_hz']))
        value=Q(str(row['D']))
        if f in knots or not 0<=f<=display/2:
            raise ValueError("Tuning knots must be distinct and lie in [0,display/2].")
        knots[f]=value
    if not any(0<f<display/2 for f in knots):
        raise ValueError("Need measured tuning in the open positive half-band.")
    ends={str(f):str(knots[f]) for f in (Q(0),display/2) if f in knots}
    knots[Q(0)]=knots[display/2]=Q(0)
    return knots,ends


def evaluate_curve(knots, xs, display, f):
    f=f%display
    sign=1
    if f>display/2:
        sign,f=-1,display-f
    if f in knots:
        return sign*knots[f]
    i=bisect_right(xs,f)
    a,b=xs[i-1],xs[i]
    return sign*((b-f)*knots[a]+(f-a)*knots[b])/(b-a)


def curve_certificate(path, display, nu, floor, mean, peak):
    if not (display>0 and 0<nu<display/2 and 0<=floor<=mean<=peak and mean>0):
        raise ValueError("Require positive display and carrier, positive mean and 0<=floor<=mean<=peak.")
    knots,ends=load_curve(path,display)
    xs=sorted(knots)
    t=lambda f: evaluate_curve(knots,xs,display,f)
    baseline=t(nu)
    if baseline<=0:
        raise ValueError("The carrier's odd fitted control must be positive.")
    breaks={Q(0),display/2}
    for f in xs:
        for mirror in (f,-f):
            for shifted in (mirror-nu,nu-mirror):
                u=shifted%display
                if 0<=u<=display/2:
                    breaks.add(u)
    def h(u):
        return (t(nu+u)+t(nu-u))/(2*baseline)
    min_theta=min(sorted(breaks),key=h)
    hmin=h(min_theta)
    cap=(peak-mean)*(mean-floor)/mean**2
    lower=1+cap*min(Q(0),hmin)
    return dict(display_hz=str(display),carrier_hz=str(nu),floor=str(floor),
                mean=str(mean),peak=str(peak),control=str(baseline),
                endpoint_measurements=ends,minimum_kernel=str(hmin),
                minimum_modulation_hz=str(min_theta),variance_over_mean_squared=str(cap),
                exact_bound=str(lower),lower_decimal=float(lower),
                evaluated_breakpoints=len(breaks),scope='specified second-order detector with odd periodic piecewise-linear tuning')


def candidate_moments():
    # Component order: variance, negative lag moments, triangle inequalities,
    # and the six-sample pair constraint. A term maps Chebyshev order to weight.
    constraints=[('variance',{0:1})]
    constraints.extend(('negative',{i:-1}) for i in range(1,19))
    for i,j in combinations(range(1,19),2):
        for neg in range(3):
            terms={}
            for k,lag in enumerate([i,j,j-i]):
                terms[lag]=terms.get(lag,0)+(1 if k!=neg else -1)
            constraints.append(('triangle',{k:v for k,v in terms.items() if v}))
    constraints.append(('window',{l:l-6 for l in range(1,6)}))
    return constraints


def check_dual(active):
    var,neg,window=gain_bounds(Q(1,8),MU)
    caps={'variance':var,'negative':neg,'triangle':var,'window':window}
    poly=[[1],[0,1]]
    for k in range(2,19):
        poly.append(add(product([0,2],poly[-1]),scale(-1,poly[-2])))
    penalty=Q(0)
    terms=[[Q(0)]]
    dictionary=candidate_moments()
    for ident,value in active:
        eta=Q(value)
        if not 0<=ident<len(dictionary) or eta<0:
            raise ValueError('Invalid moment multiplier')
        family, coeff=dictionary[ident]
        penalty+=eta*caps[family]
        terms.extend(scale(eta*v,poly[k]) for k,v in coeff.items())
    na,da=transfer(ALPHA,COSINES[0]);nb,db=transfer(ALPHA,COSINES[1])
    den=product(da,db)
    num=add(scale(WEIGHT,product(na,db)),scale(1-WEIGHT,product(nb,da)),product(add(*terms),den))
    eps=ratio_bound(num,den,6)
    return 1-penalty+min(0,eps)*var


def discover_dual(count):
    import numpy as np
    from scipy.optimize import linprog
    if count<64:
        raise ValueError('Use at least 64 frequency intervals.')
    theta=np.linspace(0,np.pi,count+1)
    x=np.cos(theta)
    theta_cos=np.cos(np.outer(np.arange(19),theta))
    mixed=np.zeros_like(x)
    for c,w in zip(COSINES,(WEIGHT,1-WEIGHT)):
        n,d=transfer(ALPHA,c)
        mixed+=float(w)*np.polynomial.polynomial.polyval(x,np.asarray(n,float))/np.polynomial.polynomial.polyval(x,np.asarray(d,float))
    var,neg,win=map(float,gain_bounds(Q(1,8),MU))
    cap={'variance':var,'negative':neg,'triangle':var,'window':win}
    dictionary=candidate_moments()
    lhs=np.array([sum(v*theta_cos[lag] for lag,v in d.items()) for _,d in dictionary])
    result=linprog([cap[k] for k,_ in dictionary],A_ub=-lhs.T,b_ub=mixed,
                   bounds=(0,None),method='highs')
    if not result.success:
        raise RuntimeError(result.message)
    active=[[i,str(Q(round(v*10**7),10**7))] for i,v in enumerate(result.x) if round(v*10**7)>0]
    lower=check_dual(active)
    return {'grid_intervals':count,'lambda':str(WEIGHT),'dictionary_size':len(dictionary),
            'active':active,'certified_bound':str(lower),'decimal':float(lower)}


def energy_sign(rho):
    c=COSINES[0];var_cap=gain_bounds(Q(1,8),MU)[0]
    num,den=transfer(rho,c)
    p=add(scale(var_cap,num),den)
    c0,b,a=p
    x=max(Q(-1),min(Q(1),-b/(2*a)))
    return c0+b*x+a*x*x


def crossing(lo,hi):
    sign=energy_sign(lo)>0
    if sign==(energy_sign(hi)>0):
        raise ValueError("Bracket does not straddle zero")
    for _ in range(35):
        mid=(lo+hi)/2
        if (energy_sign(mid)>0)==sign:lo=mid
        else:hi=mid
    return [float(lo),float(hi)]


def upper_energy_brackets():
    """Isolate every crossing of the energy relaxation for the reference A carrier.

    With y=rho+1/rho>2 and d=mu^2/variance the sign of H+d at a
    modulation cosine x is the sign of a quadratic 4*d*x*x + B*x + C.
    The displayed root count is established by endpoint signs and Descartes'
    rule for its vertex discriminant 16*d*C-B^2.
    """
    d=Q(121,147)
    c=COSINES[0]
    k=2*c*(1+2*d)
    # Ascending coefficients of 16*d*C(y)-B(y)^2.
    quartic=[16*d*(4*c*c-4*d*(1-c*c)), -32*d*c,16*d*d-k*k,2*k,-1]
    if [x>0 for x in quartic]!=[False,False,False,True,False]:
        raise ArithmeticError('Unexpected sign variations')
    def val(y):
        return sum(t*y**i for i,t in enumerate(quartic))
    if not (val(2)<0<val(Q(21,10)) and val(6)>0>val(7)):
        raise ArithmeticError('Failed to bracket positive roots')
    # The higher y root has x*<-1; the lower y root has x* in (0,1).
    vertex=lambda y: -y*(y-k)/(8*d)
    if not (vertex(6)<-1 and 0<vertex(2)<1 and 0<vertex(Q(21,10))<1):
        raise ArithmeticError('Vertex regime changed')
    return crossing(Q(1,50),Q(1,5)),crossing(Q(7,10),Q(86,100))


def witness_crossings(rho):
    """Signs bracketing a zero of each specific slow-scene gain, with a rigorous tail."""
    from verify_lowpass import LOW,block
    c=COSINES[0]
    patterns=(10*block(6,{3})+4*block(19,{3,4,9,10,15,16}),
              300*block(6,{1})+200*block(13,{1,2,7,8}))
    intervals=[]
    for g in patterns:
        # Precompute centered autocorrelations and Chebyshev sine factors once.
        highs={j for j,v in enumerate(g) if v==1}
        p=len(g); old,cur=Q(0),Q(1)
        coeff=[]
        for ell in range(1,221):
            overlap=sum((j-ell)%p in highs for j in highs)
            corr=2*LOW*MU-LOW**2+(1-LOW)**2*Q(overlap,p)
            coeff.append(cur*corr);old,cur=cur,2*c*cur-old
        def bounded_sign(r):
            score=Q(0)
            for term in reversed(coeff):
                score=term+r*score
            tail=2*((1+LOW)*MU-LOW)*r**len(coeff)/(1-r)
            if abs(score)<=tail: return 0
            return 1 if score>0 else -1
        a,b=rho
        assert bounded_sign(a)==1 and bounded_sign(b)==-1
        for _ in range(20):
            mid=(a+b)/2
            sign=bounded_sign(mid)
            if sign==0:break
            if sign<0:b=mid
            else:a=mid
        intervals.append([float(a),float(b)])
    return intervals


def reference(data):
    from map_individual import energy_bound
    from verify_lowpass import LOW
    fitted=json.loads((data/'discovered-dual.json').read_text())
    improved=check_dual(fitted['active'])
    if improved!=Q(fitted['certified_bound']):
        raise ValueError('Dual artifact and re-verified value disagree')
    var=gain_bounds(LOW,MU)[0]
    # A certified mixture lower bound valid for the energy relaxation.
    joint_energy=1+var*min(0,mixed_energy_kernels(ALPHA,COSINES))
    long=json.loads((data/'block-witnesses.json').read_text())
    rows=[r for r in long if Q(r['rho'])==ALPHA and Q(r['floor'])==LOW and Q(r['mean'])==MU]
    upper=min(max(r['hi']) for r in rows)
    original=shared_lower(ALPHA,LOW)
    lo,hi=upper_energy_brackets()
    return dict(energy_upper_zero_bracket=hi,energy_lower_zero_bracket=lo,
                witness_root_brackets=witness_crossings((Q(85,100),Q(86,100))),
                discovered_active_counts=[len(fitted['active']),fitted['dictionary_size']],
                individual_A_energy=float(energy_bound(COSINES[0],Q(0),ALPHA)),
                joint_energy_lower=float(joint_energy),reference_dual=str(original),
                original_joint_lower=float(original),fitted_joint_lower=float(improved),attained_joint_upper=upper)
