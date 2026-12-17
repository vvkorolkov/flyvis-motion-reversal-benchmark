"""Assemble the A2 map from independent witness and certificate calculations."""
import json
import math
from fractions import Fraction as Q
from pathlib import Path

from block_witnesses import row as block_row
from map_certificates import MU, COSINES, shared_lower, separation_interval

DATA = Path(__file__).resolve().parent / 'data'


def joint_map(data=DATA):
    short=json.loads((data/'map-witnesses.json').read_text())
    blocks=json.loads((data/'block-witnesses.json').read_text())
    grid=[]
    for rr in short['rho_grid']:
        rho=Q(rr)
        candidates=[r for r in short['rows'] if r['rho']==rr]
        mixtures=[r for r in blocks if Q(r['rho'])==rho and Q(r['mean'])==MU]
        for bb in short['floor_grid']:
            floor=Q(bb)
            lower=shared_lower(rho,floor)
            # At a smaller floor all signals feasible at a higher floor remain admissible.
            short_hits=[r for r in candidates if r['shared'] and Q(r['floor'])>=floor]
            block_hits=[r for r in mixtures if r['shared'] and Q(r['floor'])>=floor]
            witness=bool(short_hits or block_hits)
            if lower>=0 and witness:
                raise ArithmeticError('Contradictory witness and certificate')
            grid.append(dict(rho=rr,floor=bb,lower=str(lower),
                             status='shared' if witness else 'excluded' if lower>=0 else 'unknown'))
    lo,hi,margin,counts=separation_interval()
    floor_yes=Q(1203,10000)
    floor_no=Q(1219,10000)
    example=block_row(Q(43,50),floor_yes)
    bound=shared_lower(Q(43,50),floor_no)
    if not example['shared'] or bound<=0: raise ArithmeticError('Floor bracket failed')
    time_ms=lambda r:-20/math.log(float(r))
    return dict(rows=grid, retentions=short['rho_grid'], floors=short['floor_grid'],
                separation=dict(lo=str(lo),hi=str(hi),margin=str(margin),
                    verification_cells=counts,time_ms=[time_ms(lo),time_ms(hi)]),
                floor_bracket=dict(inclusive_shared=str(floor_yes),wave=example,
                    inclusive_excluded=str(floor_no),bound=str(bound)),
                reference_times_ms={str(r):time_ms(r) for r in (Q(43,50),Q(7,8),Q(19,20))},
                perturbed_means=[dict(mean=str(m),lower=str(shared_lower(Q(43,50),Q(1,8),m)),
                                   witness=block_row(Q(43,50),Q(1,8),m))
                                 for m in (MU*Q(9,10),MU*Q(11,10))])
