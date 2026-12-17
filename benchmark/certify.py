"""Verify the eight-frame certificate using rational arithmetic without the scorer."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent / "data"
MU = F(11, 32)
B = F(1, 8)
FLOOR = 2 * B * MU - B*B
BEST = FLOOR / MU**2


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def lag(g, d):
    return sum((v * g[(i-d) % len(g)] for i, v in enumerate(g)), F(0)) / len(g)


def factors(c):
    """sin(3w)/sin(w), sin(4w)/sin(w) by recurrence."""
    h = [F(1), 2*c]
    for _ in (3, 4):
        h.append(2*c*h[-1] - h[-2])
    return h[-2:]


def run(folder):
    p = [factors(c) for c in (F(2, 3), -F(1, 3))]
    weights = [F(5, 12), F(7, 12)]
    coeff = [[v/(sum(row)*MU**2) for v in row] for row in p]
    require(sum(w*r[0] for w,r in zip(weights, coeff)) == 0, "lag-3 coefficient")
    require(sum(w*r[1] for w,r in zip(weights, coeff)) == 1/MU**2, "lag-4 coefficient")
    require(BEST == F(72,121), "floor")
    pulses = lambda a,b: [F(1) if i in (a,b) else B for i in range(8)]
    examples = ([MU]*8, pulses(0,4), pulses(0,3), pulses(0,1), [-F(1)]*2+[F(19,24)]*6)
    expected = [(F(1),F(1)), (F(-632,1573),F(584,143)), (F(2994,1573),F(-534,1573)),
                (BEST,BEST), (F(-760,1089),F(-760,1089))]
    for gain, exp in zip(examples,expected):
        require(sum(gain)/8 == MU, "mean gain")
        require(tuple(row[0]*lag(gain,3)+row[1]*lag(gain,4) for row in coeff)==exp, "rational scores")
    e = F(67,256)
    require(all(lag(g,0)==e for g in examples[1:4]),"gain energy")
    amp_sq = F(49*6,32**2)
    require(MU**2 + amp_sq/2 == e, "seven-frame sinusoid energy")
    require(amp_sq/(2*MU**2)==F(147,121), "sinusoid score factor")
    # cos(pi/7)>cos(pi/6)=sqrt(3)/2 >121/147 makes its score negative.
    require(F(3,4)>F(121,147)**2, "sinusoid sign")
    require(amp_sq < (1 - MU)**2 and MU**2 < amp_sq * F(3,4),
            "seven-frame witness amplitude and negative sample")

    payload = json.loads((folder/"gratings.json").read_text(encoding="ascii"))
    require((payload["width"],payload["scored_frames"],payload["past_frames"],
             payload["lags"],payload["amplitude"]) == (80,56,4,[3,4],"3/8"), "fixture dimensions")
    mats = []
    for name in ("A","B"):
        frames = [[F.from_float(float.fromhex(x)) for x in row]
                  for row in payload["unit_contrast_binary64_hex"][name]]
        require(len(frames)==60 and all(len(row)==80 for row in frames), "fixture shape")
        q = [[F(0) for _ in range(8)] for _ in range(8)]
        for t in range(56):
            now = frames[t+4]
            for d in (3,4):
                old = frames[t+4-d]
                # Reindex the spatial sum so that each current sample is used only once.
                q[t%8][(t-d)%8] += sum(now[x]*(old[x-1]-old[(x+1)%80]) for x in range(80))
        baseline = MU**2 * sum(map(sum,q))
        require(baseline>0,"clean response")
        mats.append([[v/baseline for v in row] for row in q])
    err = F(0)
    for i in range(8):
        for j in range(8):
            raw = sum(w*m[i][j] for w,m in zip(weights,mats))
            ideal = 1/(8*MU**2) if (i-j)%8==4 else F(0)
            err += abs(raw-ideal)
    require(0 <= err < F(1,10**12), "stored-array error bound")
    actual = []
    for s, matrix in enumerate(mats):
        scores = [sum(matrix[i][j]*g[i]*g[j] for i in range(8) for j in range(8)) for g in examples]
        require(scores[1+s]<0 and scores[-1]<0, "stored witness sign")
        actual.append([float(v) for v in scores])
    return {"status":"passed", "analytic_domain":"all positive integer periods",
            "exact_minimax":str(BEST),"positive_weight_certificate":[str(w) for w in weights],
            "rational_scores":[[str(a),str(b)] for a,b in expected],
            "matched_energy":"67/256","period7_score":"1-(147/121)*cos(pi/7)",
            "stored_family":"all period-eight real affine gain modulations of exact archived binary64 carriers",
            "coefficient_l1_error":str(err),"coefficient_l1_error_decimal":float(err),
            "weighted_lower_bound":str(BEST-err),"weighted_lower_bound_decimal":float(BEST-err),
            "stored_rational_schedule_scores":actual}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=BASE)
    cli.add_argument('--map',action='store_true',help='assemble the A2 all-period parameter map')
    cli.add_argument('--tuning',type=Path,help='measured signed tuning, CSV or JSON rows with frequency_hz,D')
    cli.add_argument('--display-hz',type=F,default=F(50))
    cli.add_argument('--carrier-hz',type=F)
    cli.add_argument('--floor',type=F,default=B)
    cli.add_argument('--mean',type=F,default=MU)
    cli.add_argument('--peak',type=F,default=F(1))
    cli.add_argument('--discover-dual',type=int,metavar='INTERVALS',help='run the optional SciPy LP proposal and verify its result exactly')
    cli.add_argument('--method-report',action='store_true',help='recompute the A3 reference comparison')
    args=cli.parse_args()
    if sum((args.map,args.tuning is not None,args.discover_dual is not None,args.method_report))>1:
        cli.error("Choose one calculation.")
    if args.tuning is not None:
        if args.carrier_hz is None: cli.error("--tuning requires --carrier-hz")
        from tuning_certificate import curve_certificate
        result=curve_certificate(args.tuning,args.display_hz,args.carrier_hz,args.floor,args.mean,args.peak)
    elif args.discover_dual is not None:
        from tuning_certificate import discover_dual
        result=discover_dual(args.discover_dual)
    elif args.method_report:
        from tuning_certificate import reference
        result=reference(args.data)
    elif args.map:
        from assemble_map import joint_map
        result=joint_map(args.data)
    else:
        result=run(args.data)
    print(json.dumps(result,indent=2))
