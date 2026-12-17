"""Construct attainable bounds for the all-period shared-reversal map (A2).

Search over explicit periods and box-constrained waveforms is heuristic. Only a
strictly negative pair of exact rational, direction-normalized scores proves
existence. No unsuccessful search is treated as a proof of exclusion.
"""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path

import numpy as np

MU = Q(11, 32)
RHOS = tuple(Q(s) for s in ".50 .70 .774 .80 .83 .85 .859 .86 .865 .87 .875 .88 .90 .946 .95".split())
FLOORS = tuple(Q(s) for s in "0 1/32 1/16 3/32 9/80 1/8 11/80 5/32 3/16 1/4".split())
COSINES = [Q(2,3),Q(-1,3)]
PERIODS = (6, 7, 12, 13, 18, 19, 25, 26, 31, 37, 38, 43, 50, 56, 62, 64, 75, 76, 80, 99, 124)
DEN = 3200


def symbols(n):
    """Frequency response multiplying the gain power spectrum, with H(0)=1."""
    r = np.asarray(RHOS, dtype=float)[:, None, None]
    c = np.asarray(COSINES, dtype=float)[None, :, None]
    x = np.cos(2*np.pi*np.arange(n//2+1)/n)
    z = 1+r*r
    h = (z-2*r*c)*(z*x-2*r*c)/((z-2*r*c*x)**2-4*r*r*(1-c*c)*(1-x*x))
    h[...,1:] *= 2
    if n % 2 == 0:
        h[...,-1] /= 2
    return h


def pulse_orders(n):
    """Put gain on the most favorable phase bins of one or two harmonics."""
    t = np.arange(n)
    features = [np.zeros(n)]
    phi = 2*np.pi*np.arange(n) / n
    for k in range(max(1,int(.135*n)-1), int(.183*n)+2):
        if k >= n/2:
            continue
        carrier = np.cos(k*phi)
        for j in sorted({2*k-1,2*k,2*k+1,round(.32*n),round(.337*n)}):
            if not (0 < j <= n//2):
                continue
            for phase in (0, .7, 1.8):
                for ratio in (0, .24, .53, .9):
                    features.append(carrier + ratio*np.cos(j*phi+phase))
    # Resolve mathematical ties deterministically. The index t is only a tiebreaker.
    return np.unique(np.argsort(-(np.round(features,11)-t*1e-14),axis=1,kind="stable"),axis=0)


def ordered_gains(orders, floor):
    """Extreme points of the gain box clipped to its fixed-mean hyperplane."""
    m,n = orders.shape
    low = int(floor*DEN)
    high_count, residual = divmod(n*(int(MU*DEN)-low),DEN-low)
    gains = np.full((m,n),low,dtype=np.int32)
    rows = np.arange(m)[:,None]
    gains[rows,orders[:,:high_count]] = DEN
    if residual:
        gains[np.arange(m),orders[:,high_count]] += residual
    return gains


def projections(n, floor, starts, all_h, optimize_at):
    """Local second-stage search with projected gradients and convex score mixing.

    Starting at the better Fourier-ranked vertices, descend whichever score is
    larger. Near a crossing, choose the convex combination of gradients that
    minimizes the gradient norm. A decreasing step keeps both scores in play.
    """
    idxs = list(optimize_at)
    x = starts.astype(float)/DEN
    low=float(floor)
    h=all_h[idxs].copy()
    h[...,1:] /= 2
    if n%2==0:
        h[...,-1] *= 2
    step=0.18
    for _ in range(20):
        ft=np.fft.rfft(x,axis=1)
        scene_grad=np.fft.irfft(ft[:,None,:]*h,n=n,axis=-1)*2/float(MU**2)
        scene_scores=np.einsum('kn,kjn->kj',x,scene_grad)/(2*n)
        ga,gb=scene_grad[:,0],scene_grad[:,1]
        delta=ga-gb
        # Solve the linearized, quadratic-proximal minimax subproblem per row.
        lam=np.clip((n*(scene_scores[:,0]-scene_scores[:,1])/step-
                     np.sum(gb*delta,axis=1))/(np.sum(delta**2,axis=1)+1e-16),0,1)
        target=x-step*(gb+lam[:,None]*delta)
        # Shift and clip to the exact capped simplex; quantization is applied at acceptance.
        lo=target.min(1)-1
        hi=target.max(1)-low
        for _ in range(24):
            mid=(lo+hi)*.5
            is_high=np.clip(target-mid[:,None],low,1).mean(1)>float(MU)
            lo=np.where(is_high,mid,lo);hi=np.where(is_high,hi,mid)
        x=np.clip(target-(lo+hi)[:,None]*.5,low,1)
        step*=.94
    scaled=np.clip(x*DEN,int(floor*DEN),DEN)
    result=np.floor(scaled).astype(np.int32)
    for row,frac in zip(result,scaled-result):
        missing=n*int(MU*DEN)-row.sum()
        if missing>0:
            order=np.argsort(-np.where(row<DEN,frac,-np.inf),kind="stable")
            row[order[:missing]]+=1
        if missing<0:
            order=np.argsort(np.where(row>int(floor*DEN),frac,np.inf),kind="stable")
            row[order[:-missing]]-=1
    return result


def search():
    best=np.full((len(FLOORS),len(RHOS)),np.inf)
    winners={}
    def update(fi,gains,h):
        n=gains.shape[1]
        power=np.abs(np.fft.rfft(gains,axis=1)/(n*DEN*float(MU)))**2
        values=(power @ h.reshape(-1,h.shape[-1]).T).reshape(-1,len(RHOS),2).max(2)
        ix=values.argmin(0);scores=values[ix,np.arange(len(RHOS))]
        for j in np.flatnonzero(scores<best[fi]-1e-12):
            best[fi,j]=scores[j];winners[fi,j]=gains[ix[j]].copy()
        return gains[ix]
    for n in PERIODS:
        orders=pulse_orders(n)
        h=symbols(n)
        for fi,floor in enumerate(FLOORS):
            g=ordered_gains(orders,floor)
            seeds=update(fi,g,h)
            refined=projections(n,floor,seeds,h,range(len(RHOS)))
            update(fi,refined,h)
    return winners


def rational_scores(wave, rho, floor):
    """Direct time-domain sum over lag classes followed by the exact geometric tail."""
    if min(wave)<floor*DEN or max(wave)>DEN or sum(wave)!=len(wave)*MU*DEN:
        raise ValueError("inadmissible witness")
    n=len(wave)
    auto=[sum(y*wave[(i-k)%n] for i,y in enumerate(wave)) for k in range(1,n+1)]
    out=[]
    for c in COSINES:
        s2=1-c*c
        zr,zi=Q(1),Q(0)
        re,im=Q(0),Q(0)
        for r_k in auto:
            zr,zi=rho*(zr*c-zi*s2),rho*(zr+zi*c)
            re+=r_k*zr;im+=r_k*zi
        # e^(i omega) represented by the pair (cos omega,1).
        norm=(1-zr)**2+s2*zi**2
        out.append((re*zi+im*(1-zr))*(1-2*rho*c+rho**2)/
                   (norm*rho*MU**2*n*DEN**2))
    return out


def fixed_period_comparison():
    """Independent focused period-80 comparison at the reference retention."""
    n = 80
    index = RHOS.index(Q(43,50))
    h = symbols(n)
    orders = pulse_orders(n)
    rows = []
    for b in (Q(0), Q(1,32), Q(1,16), Q(3,32), Q(1,8)):
        candidates = ordered_gains(orders, b)
        def scores(waves):
            power = np.abs(np.fft.rfft(waves,axis=1)/(n*DEN*float(MU)))**2
            return (power @ h[index].T).max(1)
        ranking = np.argsort(scores(candidates),kind="stable")[:12]
        seeds = candidates[ranking]
        expanded = np.concatenate([seeds,projections(n,b,seeds,h,[index]*len(seeds))])
        wave = list(map(int,expanded[np.argmin(scores(expanded))]))
        a, fast = rational_scores(wave,RHOS[index],b)
        rows.append(dict(rho=str(RHOS[index]),floor=str(b),period=n,
                         waveform=wave,score_A=float(a),score_B=float(fast),
                         shared=max(a,fast)<0))
    return rows


def make_report():
    winners=search()
    waves=[];lookup={};rows=[]
    for j,rho in enumerate(RHOS):
        for fi,b in enumerate(FLOORS):
            wave=tuple(map(int,winners[fi,j]))
            if wave not in lookup:
                lookup[wave]=len(waves);waves.append(wave)
            scores=rational_scores(wave,rho,b)
            rows.append(dict(rho=str(rho),floor=str(b),period=len(wave),wave_id=lookup[wave],
                             score_A=float(scores[0]),score_B=float(scores[1]),shared=max(scores)<0))
    return dict(rho_grid=list(map(str,RHOS)),floor_grid=list(map(str,FLOORS)),mean=str(MU),
                gain_denominator=DEN,waveforms=waves,rows=rows,period80_comparison=fixed_period_comparison())


def verify(report):
    required={(str(r),str(b)) for r in RHOS for b in FLOORS}
    if (report['gain_denominator']!=DEN or report['mean']!=str(MU) or
        len(report['rows'])!=len(required)):
        raise ValueError("wrong grid header")
    for row in report['rows']:
        key=(row['rho'],row['floor']);required.remove(key)
        wave=report['waveforms'][row['wave_id']]
        if len(wave)!=row['period'] or any(type(n) is not int for n in wave):
            raise ValueError("invalid integer waveform")
        vals=rational_scores(wave,Q(key[0]),Q(key[1]))
        if ([float(x) for x in vals]!=[row['score_A'],row['score_B']] or
            row['shared']!=(max(vals)<0)):
            raise ValueError("stored scores differ from direct rational calculation")
    for row in report["period80_comparison"]:
        if len(row["waveform"])!=80 or row["rho"]!="43/50":
            raise ValueError("wrong fixed-period comparison")
        values=rational_scores(row["waveform"], Q(row["rho"]),Q(row["floor"]))
        if [float(x) for x in values]!=[row["score_A"],row["score_B"]] or (max(values)<0)!=row["shared"]:
            raise ValueError("fixed-period score error")
    print(f"Verified {len(report['rows'])} attained scores and {len(report['waveforms'])} waveforms.")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path)
    cli.add_argument("--verify",type=Path)
    args=cli.parse_args()
    if (args.output is None)==(args.verify is None):
        cli.error("choose --output or --verify")
    if args.verify:
        verify(json.loads(args.verify.read_text()))
    else:
        report=make_report()
        args.output.write_text(json.dumps(report,indent=1)+"\n")
        print(f"Generated {len(report['rows'])} rows.")


if __name__=="__main__":
    main()

