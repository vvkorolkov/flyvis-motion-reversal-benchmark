"""A2. Finite periodic witnesses made of long runs of three six-frame blocks.

Use the infinite-run mixture only to propose block counts. Test the actual cyclic
sequence including all junctions, at exact mean, and bound the omitted causal tail.
Run from any directory: python3 benchmark/block_witnesses.py
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import ceil
import json

MU = Q(11,32)
COS = (Q(2,3),Q(-1,3))
PATTERNS = ((0,), (0,1), (0,3))
LAGS = 320


@lru_cache(None)
def weights(rho,c):
    previous, current, power = Q(0), Q(1), Q(1)
    coeff = []
    for _ in range(LAGS):
        coeff.append(power*current)
        previous,current = current,2*c*current-previous
        power *= rho
    return coeff


def bounds(floor,rho,nums,mean=MU):
    period = 6*sum(nums)
    position = mask = 0
    for count,pattern in zip(nums,PATTERNS):
        motif=sum(1 << k for k in pattern)
        if count:
            mask |= (motif*((1 << (6*count))-1)//63) << position
        position += 6*count
    ones=mask.bit_count()
    if min(nums)<0 or floor+(1-floor)*Q(ones,period) != mean:
        raise ArithmeticError("Invalid mean or block counts")
    full=(1<<period)-1
    lag_products=[]
    for lag in range(1,LAGS+1):
        shift=lag%period
        rotated=((mask<<shift)&full)|(mask>>(period-shift))
        lag_products.append(2*floor*mean-floor**2+(1-floor)**2*Q((mask&rotated).bit_count(),period))
    result=[]
    for c in COS:
        # sin(omega) > 1/2 on both carriers; 0 <= r_l <= E[g^2] <= U.
        norm=(1-2*rho*c+rho*rho)/mean**2
        partial=norm*sum(w*r for w,r in zip(weights(rho,c),lag_products))
        U=(1+floor)*mean-floor
        tail=norm*2*U*rho**LAGS/(1-rho)
        result.append((partial-tail,partial+tail))
    return result


def ideal_pattern(rho,c,floor,pattern,mean):
    import cmath, math
    g=[1.0 if j in pattern else float(floor) for j in range(6)]
    z=float(rho)*cmath.exp(1j*math.acos(float(c)))
    series=sum(z**l*sum(v*g[(j-l)%6] for j,v in enumerate(g))/6 for l in range(1,7))/(1-z**6)
    return series.imag*(1-2*float(rho*c)+float(rho**2))/(float(rho)*math.sqrt(1-float(c*c))*float(mean)**2)


def row(rho,floor,mean=MU):
    low_fraction=2-6*(mean-floor)/(1-floor)
    if not 0<=low_fraction<=1:
        raise ValueError("The required density is outside this three-block family")
    ideals=[[ideal_pattern(rho,c,floor,pattern,mean) for c in COS] for pattern in PATTERNS]
    low=float(low_fraction)
    a,b=[low*ideals[0][s]+(1-low)*ideals[1][s] for s in range(2)]
    da,db=[ideals[2][s]-ideals[1][s] for s in range(2)]
    candidates=[0,1-low]
    if da!=db:
        candidates.append(max(0,min(1-low,(b-a)/(da-db))))
    three=min(candidates,key=lambda t:max(a+t*da,b+t*db))
    # A long enough period keeps the junction contribution small even near zero.
    count=low_fraction.denominator*ceil(16000/low_fraction.denominator)
    n0=int(count*low_fraction);n2=min(count-n0,max(0,round(three*count)))
    nums=(n0,count-n0-n2,n2)
    intervals=bounds(floor,rho,nums,mean)
    quant=10**9
    # Convert exact rational endpoints outward onto the decimal reporting grid.
    upper=[ceil(y*quant)/quant for _,y in intervals]
    lower=[(x*quant).__floor__()/quant for x,_ in intervals]
    return dict(rho=str(rho),floor=str(floor),mean=str(mean),blocks=nums,period=6*count,
                lo=lower,hi=upper,shared=max(upper)<0)


def main():
    floor=Q(1,8);rho=Q(43,50)
    cases=[(rho,b,MU) for b in (Q(1,32),Q(1,16),Q(3,32),Q(9,80),floor,Q(11,80))]
    cases.extend((Q(i,1000),floor,MU) for i in (850,859,861,862,863,864,865,870,875,880))
    cases.extend((rho,floor,MU*f) for f in (Q(9,10),Q(11,10)))
    print(json.dumps([row(*case) for case in cases],indent=2))


if __name__=='__main__':
    main()
