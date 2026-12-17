"""Certify a uniform slow-grating magnitude bound over the retention band."""
import argparse
import json
from fractions import Fraction as Q
from math import comb
from pathlib import Path
from map_certificates import COSINES, add, leaves, product, scale, transfer
from word_certificate import score_bound, spectral_polynomial

DIRECTORY=Path(__file__).resolve().parent/'data'
LO,HI=Q(859,1000),Q(861,1000)
FLOOR=Q(1,8)


def rho_coefficients(values):
    """Interpolate quartic samples at 0,1/4,1/2,3/4,1 into Bernstein form."""
    degree=len(values)-1
    result=[Q(0)]*(degree+1)
    for i,value in enumerate(values):
        cardinal=[Q(1)]
        for j in range(degree+1):
            if j!=i:
                cardinal=product(cardinal,[Q(-j,i-j),Q(degree,i-j)])
        for k in range(degree+1):
            result[k]+=value*sum(v*Q(comb(k,t),comb(degree,t)) for t,v in enumerate(cardinal[:k+1]))
    return result


def uniform_margin(proof):
    """Bound H(rho,x) minus the polynomial throughout the rectangular band."""
    if Q(proof['weight'])!=1: raise ValueError("Expected a single-carrier dual")
    coeff=[Q(v,proof["scale"]) for v in proof['multipliers'][2:]]
    poly=spectral_polynomial(coeff)
    degree=len(poly)+1
    num=[]; den=[]
    for i in range(5):
        rho=LO+(HI-LO)*i/4
        n,d=transfer(rho,COSINES[0])
        p=add(n,scale(-1,product(poly,d)))
        num.append([v for cell in leaves(p,degree,6) for v in cell])
        den.append([v for cell in leaves(d,degree,6) for v in cell])
    samples=list(zip(*num)); scales=list(zip(*den))
    # Interpolation is linear; compute the small transformation only once.
    transform=[rho_coefficients([int(j==i) for j in range(5)]) for i in range(5)]
    margins=[]
    for n,d in zip(samples,scales):
        for col in zip(*transform):
            nc=sum(s*c for s,c in zip(n,col));dc=sum(s*c for s,c in zip(d,col))
            if dc<=0: raise ArithmeticError("Nonpositive denominator coefficient")
            margins.append(nc/dc)
    return min(margins)


def calculate(proof):
    bound=score_bound(proof,FLOOR,uniform_margin(proof))
    percentage=-bound*100
    ceiling=(percentage*10).__ceil__()
    return dict(interval=[str(LO),str(HI)],floor=str(FLOOR),all_period_lower=str(bound),
                lower_decimal=float(bound),maximum_reversal_percent_outward=ceiling/10)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--discover',action='store_true')
    cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    p=DIRECTORY/'amplitude-dual.json'
    if args.discover:
        from propose_word_certificate import propose
        proof=propose(HI,FLOOR,13)
        p.write_text(json.dumps(proof,separators=(',',':'))+'\n')
    data=calculate(json.loads(p.read_text()))
    if args.output: args.output.write_text(json.dumps(data,indent=2)+'\n')
    print(data['lower_decimal'],data['maximum_reversal_percent_outward'])
