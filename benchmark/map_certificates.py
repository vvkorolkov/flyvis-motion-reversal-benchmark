"""Rigorous all-period exclusions for the A2 parameter maps (standard library).

The Fourier kernel H is the numerator/denominator below. Polynomial inequalities
are certified on all frequencies, not sampled frequencies. Inputs are Fractions.
A negative lower bound does not decide whether there exists a reversing gain.
"""
import argparse
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, factorial, log

from verify_lowpass import COSINES, MU, WEIGHT, add, gain_constraints, midpoint_children, product, scale


def transfer(rho, c):
    if not (0 < rho < 1 and -1 < c < 1):
        raise ValueError("Expected retention in (0,1) and carrier cosine in (-1,1)")
    z = 1 + rho*rho
    n = scale(z-2*rho*c, [-2*rho*c, z])
    d = [z*z-4*rho*rho*(1-c*c), -4*rho*z*c, 4*rho*rho]
    return n, d


@lru_cache(None)
def basis(degree):
    # Column i holds the Bernstein coefficients of x^i, with x=2u-1.
    return [[sum(Q(comb(k,j)*comb(i,j)*2**j*(-1)**(i-j), comb(degree,j))
                 for j in range(min(k,i)+1)) for k in range(degree+1)]
            for i in range(degree+1)]


def bernstein(p, degree):
    transforms = basis(degree)
    return [sum(v*transforms[i][k] for i,v in enumerate(p)) for k in range(degree+1)]


def leaves(p, degree, depth):
    cells = [bernstein(p, degree)]
    for _ in range(depth):
        cells = [child for cell in cells for child in midpoint_children(cell)]
    return cells


def ratio_bound(num, den, depth):
    # Where the denominator coefficients are positive the ratio is a convex
    # combination of coefficient ratios. Use the common, elevated degree.
    n = max(len(num),len(den))-1
    nc, dc = leaves(num,n,depth), leaves(den,n,depth)
    bounds = []
    pending = list(zip(nc,dc))
    while pending:
        top,bottom = pending.pop()
        if min(bottom) > 0:
            bounds.append(min(v/w for v,w in zip(top,bottom)))
        else:
            # Strict analytic positivity of D guarantees eventual termination.
            pending.extend(zip(midpoint_children(top),midpoint_children(bottom)))
    return min(bounds)


@lru_cache(None)
def kernel_bound(rho, cosine):
    return ratio_bound(*transfer(rho,cosine),depth=5)


@lru_cache(None)
def mixed_energy_kernels(rho, cosines):
    na, da = transfer(rho,cosines[0])
    nb, db = transfer(rho,cosines[1])
    a,b,den = product(na,db),product(nb,da),product(da,db)
    return max(ratio_bound(add(scale(lam,a),scale(1-lam,b)),den,depth=5)
               for lam in [Q(i,20) for i in range(0,21)])


@lru_cache(None)
def moment_polynomial():
    # Reuse the published 13 multipliers, but recompute the proof for the
    # actual retention and carrier cosines. No parameter is rounded in this step.
    polynomials = [[1], [0,1]]
    for k in range(2,19):
        polynomials.append(add(product([0,2],polynomials[k-1]),scale(-1,polynomials[k-2])))
    g = add(*(scale(Q(w,100000)*v, polynomials[k])
              for w,terms,_ in gain_constraints() for k,v in terms.items()))
    return g


@lru_cache(None)
def correction(rho, cosines):
    g = moment_polynomial()
    na,da = transfer(rho,cosines[0])
    nb,db = transfer(rho,cosines[1])
    den = product(da,db)
    num = add(scale(WEIGHT,product(na,db)),scale(1-WEIGHT,product(nb,da)),product(g,den))
    return ratio_bound(num,den,3)


def gain_bounds(floor,mean):
    if not (Q(0) <= floor <= mean < 1 and mean > 0):
        raise ValueError("Expected 0 <= floor <= mean < 1 and mean > 0")
    d = (mean-floor)/(1-floor)
    s = (1-floor)**2/mean**2
    # M_l = s(E[u_t u_{t-l}]-d^2), 0 <= u <= 1 and E[u]=d.
    # Triangle xy+xz-yz <= x; the last bound uses (K-1)(K-2)>=0
    # for six binary samples (multiaffine extension to the cube).
    return s*d*(1-d),s*d*d,s*(15*d*d-6*d+1)


# Fixed nonnegative dual weights, proposed by a sampled linear program and
# rechecked exactly at every requested carrier. Each row gives the multiplier
# for M0 and the multipliers for -M_l (integers divided by 10^5).
INDIVIDUAL_WEIGHTS = (
    (36690, {3:30884,4:17047,5:15159,6:4529,11:1776,13:1559,19:4042,21:3110}),
    (32777, {2:34738,3:40572,4:27911,5:8494,9:2555,10:3737,12:1986,
             16:529,17:3047,18:5741,19:1001,23:2466}),
    (37569, {2:39427,3:32833,4:12527,9:12465,10:16436,11:5088,17:4221,18:6200,23:120})
)


@lru_cache(None)
def individual_residuals(rho,cosine):
    n,d = transfer(rho,cosine)
    cheb = [[1],[0,1]]
    for k in range(2,24):
        cheb.append(add(product([0,2],cheb[k-1]),scale(-1,cheb[k-2])))
    result = []
    for w0,lags in INDIVIDUAL_WEIGHTS:
        g = add([Q(w0,100000)],*(scale(Q(-w,100000),cheb[l]) for l,w in lags.items()))
        residual = ratio_bound(add(n,product(g,d)),d,depth=5)
        result.append((Q(w0,100000),Q(sum(lags.values()),100000),residual))
    return result


def individual_lower(rho, floor, cosine, mean=MU):
    var,negative,_ = gain_bounds(floor,mean)
    lower = 1 + var*min(0,kernel_bound(rho,cosine))
    for w0,wneg,residual in individual_residuals(rho,cosine):
        lower = max(lower,1-w0*var-wneg*negative+var*min(0,residual))
    return lower



def shared_lower(rho, floor, mean=MU, cosines=COSINES):
    var,negative,window = gain_bounds(floor,mean)
    penalty = Q(0)
    for w,terms,_ in gain_constraints():
        if len(terms) == 1 and 0 not in terms:
            bound = negative
        elif len(terms) == 5:
            bound = window
        else:
            bound = var
        penalty += Q(w,100000)*bound
    # If Hmix+G has lower bound t<0, then sum e(Hmix+G) >= t*Var_cap.
    moment = 1 - penalty + min(0,correction(rho,cosines))*var
    energy = 1 + min(0,mixed_energy_kernels(rho, cosines))*var
    return max(moment,energy)


def cosine_interval(turns):
    """Enclose cos(2*pi*turns) rigorously for rational turns in (0,1/2)."""
    if not 0 < turns < Q(1,2):
        raise ValueError("expected 0 < cycles/frame < 1/2")
    pi_mid, pi_radius = pi_interval()
    x = 2*turns*pi_mid
    center = sum((-1)**k*x**(2*k)/factorial(2*k) for k in range(25))
    error = x**50/factorial(50) + 2*turns*pi_radius
    unit = 10**21
    lo = (center-error)*unit
    hi = (center+error)*unit
    return Q(lo.numerator//lo.denominator,unit), Q(-(-hi.numerator//hi.denominator),unit)


@lru_cache(None)
def pi_interval():
    # Machin's identity and the alternating arctan series.
    def at(inv):
        return sum(Q((-1)**k, (2*k+1)*inv**(2*k+1)) for k in range(22))
    center = 16*at(5)-4*at(239)
    error = Q(16,45*5**45)+Q(4,45*239**45)
    return center,error


def individual_lower_cos_interval(rho,floor,clo,chi,mean=MU):
    if not -1 < clo <= chi < 1:
        raise ValueError("Expected an ordered cosine interval inside (-1,1)")
    c = (clo+chi)/2
    # D=|1-rho exp(i(omega+theta))|² |1-rho exp(i(omega-theta))|².
    # D >= (1-rho)^4, |N| <= (1+rho)^4, |dN/dc|,|dD/dc|<=4rho(1+rho)^2.
    den_min=(1-rho)**4
    lip=4*rho*(1+rho)**2*(1+(1+rho)**4/den_min)/den_min
    var = gain_bounds(floor,mean)[0]
    return individual_lower(rho,floor,c,mean) - var*lip*(chi-clo)/2



def tensor_exclusion(lo=Q(859,1000),hi=Q(861,1000)):
    """Certify a continuum of retention values at b=1/8 (and larger floors).

    The numerator has degree <= 8 in rho and <= 22 in x. Interpolating the
    nine exact slices, then converting to the tensor Bernstein basis, covers
    the entire rectangle without assuming monotonicity in retention.
    """
    cushion = Q(1,100)
    degree = 8
    poly_g = moment_polynomial()
    samples = []
    for i in range(degree+1):
        rho = lo+(hi-lo)*Q(i,degree)
        na,da = transfer(rho,COSINES[0])
        nb,db = transfer(rho,COSINES[1])
        ns = add(scale(WEIGHT,product(na,db)),scale(1-WEIGHT,product(nb,da)),
                 product(add(poly_g,[cushion]),da,db))
        samples.append([v for cell in leaves(ns,22,3) for v in cell])
    interpolation = []
    for i in range(degree+1):
        lagrange = [Q(1)]
        for j in range(degree+1):
            if i != j:
                lagrange = product(lagrange,[Q(-j,i-j),Q(degree,i-j)])
        interpolation.append([sum(v*Q(comb(k,t),comb(degree,t))
                                   for t,v in enumerate(lagrange[:k+1]))
                              for k in range(degree+1)])
    lower_coeff = min(sum(values[i]*interpolation[i][k] for i in range(degree+1))
                      for values in zip(*samples) for k in range(degree+1))
    if lower_coeff <= 0:
        raise ArithmeticError("uniform Bernstein certificate failed")
    return Q(49671,3025000) - cushion*gain_bounds(Q(1,8), MU)[0]


def uniform_witness(c, gain, lo, hi, cutoff=140):
    """Bound the numerator from above on intervals; control is strictly positive."""
    p = len(gain)
    if sum(gain) != p*MU or min(gain)<Q(1,8) or max(gain)>1 or 1-c*c < Q(1,4):
        raise ValueError("invalid witness or tail assumption")
    # Only a bounded set of lags is needed even for the long waveform.
    nonlow = {j: x-Q(1,8) for j,x in enumerate(gain) if x != Q(1,8)}
    coeffs = []
    u,v = Q(0),Q(1)
    for l in range(1,cutoff+1):
        corr = 2*Q(1,8)*MU-Q(1,8)**2+sum(d*nonlow.get((j-l)%p,0) for j,d in nonlow.items())/p
        coeffs.append(v*corr)
        u,v = v,2*c*v-u
    max_corr = (1+Q(1,8))*MU-Q(1,8)
    pending = [(lo,hi,0)]
    count = 0
    while pending:
        a,b,depth = pending.pop()
        # For l>=1, a^(l-1)<=rho^(l-1)<=b^(l-1); account for coefficient sign.
        positive,negative = Q(0),Q(0)
        for coeff in reversed(coeffs):
            positive = b*positive+max(0,coeff)
            negative = a*negative+min(0,coeff)
        upper = positive+negative + 2*max_corr*b**cutoff/(1-b)
        if upper < 0:
            count += 1
        elif depth < 16:
            midpoint = (a+b)/2
            pending.extend([(a,midpoint,depth+1),(midpoint,b,depth+1)])
        else:
            raise ArithmeticError("uniform individual sign cannot be certified")
    return count


def separation_interval():
    from verify_lowpass import block
    lo,hi = Q(859,1000),Q(861,1000)
    joint = tensor_exclusion(lo,hi)
    ga = 300*block(6,{1})+200*block(13,{1,2,7,8})
    gb = [Q(25,32),Q(1,8),Q(1,8)]
    counts = [uniform_witness(c,g,lo,hi) for c,g in zip(COSINES,(ga,gb))]
    return lo,hi,joint,counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rho",type=Q,default=Q(43,50))
    ap.add_argument("--floor",type=Q,default=Q(1,8))
    ap.add_argument("--frequency",type=Q,help="single carrier in cycles/frame")
    ap.add_argument("--interval",action="store_true",help="prove the whole reference separation interval")
    args = ap.parse_args()
    if args.interval:
        lo,hi,bound,cells = separation_interval()
        print(f"retentions [{lo}, {hi}], joint lower bound {bound} ({float(bound):.9f}), "
              f"individual verification cells {cells}")
        print(f"20 ms/display frame: {-20/log(lo):.3f} to {-20/log(hi):.3f} ms")
        raise SystemExit(0)
    if args.frequency is None:
        lower = shared_lower(args.rho,args.floor)
    else:
        lower = individual_lower_cos_interval(args.rho,args.floor,*cosine_interval(args.frequency))
    print(f"all-period lower bound = {lower} ({float(lower):.9f})")
