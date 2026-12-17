"""Independently simulate the development checkpoint using the prospective CPU pipeline.

Run with FlyVis 1.2.0 and the original two development phases; no other checkpoint
is accepted by this entry point. --work is resumable and --output is written only
after all selected comparisons finish (pass or fail). Each source reference feeds
the comparison only, never the simulated responses or selected peak.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np

from ensemble_engine import EnsembleEngine, file_digest
from journal_engine import grating
from measure_ensemble import drifting_movie, quarter_movie
from preregister_probes import development_calibration, slope
from probe_brightness import Stimulus, movie as original_quarter
from probe_contrast import frames

HERE = Path(__file__).resolve().parent
PHASES = (.137, .419)
WAVELENGTH = 12
CLOCKS = (20, 10, 5)
GAPS = (0, 2, 4, 8)
GAINS = (1/32, 1/16, 1/8, 11/64, 11/32, 1/2, 3/4, 1.)
CARRIERS = (2., 5.5, 50*math.acos(2/3)/(2*math.pi), 12.)
GRID = tuple(i/2 for i in range(1, 25))
CELL_TYPES = ("T4b","T5b","T4a","T5a")
# The original public-API trace check used an absolute 2e-5 activity tolerance.
# Slope and ratio tolerances apply directly in exponent/ratio units.
TOL = {"mirror_mean":2e-5, "phase_response":2e-5, "slope":2e-4, "gap_ratio":2e-4}


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def specs():
    for dt in CLOCKS:
        for f in GRID:
            yield (dt, "tuning", f, 11/32, 272)
        for f in CARRIERS:
            for gain in GAINS:
                yield (dt, "contrast", f, gain, frames(f))
        for gap in GAPS:
            period = 4 * (2 + gap)
            yield (dt, "gray_gap", gap, .5, period * math.ceil(272 / period))


def inputs(spec, columns):
    _, label, x, gain, n = spec
    if label == "gray_gap":
        new = quarter_movie(columns, WAVELENGTH, x, gain, n, PHASES)
        old = original_quarter(columns, Stimulus("quarter","","unit",4*(2+x),x,gain,n),WAVELENGTH,n)
    else:
        new = drifting_movie(columns,WAVELENGTH,x,gain,n,PHASES)
        old = np.array([grating(columns,x,[gain],phase,direction,wavelength=WAVELENGTH,scored=n)
                        for phase in PHASES for direction in (1,-1)])
    np.testing.assert_array_equal(new, old)
    return new


def references(contrast, brightness):
    rows = {}
    for name, group in [("tuning",contrast["tuning"]),("contrast",contrast["rows"])]:
        for r in group:
            if r["wavelength"] == WAVELENGTH:
                rows[(r["dt_ms"],name,r["frequency_hz"],r["gain"],r["scored_reference_frames"])] = r
    for r in brightness["rows"]:
        if r["family"] == "quarter" and r["wavelength"] == WAVELENGTH and r["background"] == .5:
            rows[(r["dt_ms"],"gray_gap",r["gap_frames"],r["background"],r["scored_frames"])] = r
    return rows


def acquire(engine, spec):
    movie = inputs(spec, engine.columns)
    data = engine.measure(movie, spec[0], adapt_frames=136)
    if not all(row["stable"] for row in data["stability"]):
        raise ValueError(f"Unexpected unstable 000 observation: {spec}")
    cells = np.array([data["means"][s] for s in CELL_TYPES]).T.reshape(2,2,4)
    opp = np.asarray(data["means"]["opponent"]).reshape(2,2)
    response = (opp[:,0]-opp[:,1])/2
    return dict(spec=spec, D_phase=response.tolist(), mean_cell_activity=cells.tolist(),
                scored_updates=data["scored_updates"], stimulus_sha256=hashlib.sha256(movie.tobytes()).hexdigest())


def comparisons(measured, archived, provenance):
    out=[]
    for dt in CLOCKS:
        cells, phase = [], []
        slopes, gaps, peaks = [], [], []
        for source in (measured, archived):
            tune = {f:source[dt,"tuning",f,11/32,272] for f in GRID}
            sign, hz, peak = development_calibration(tune, len(PHASES))
            peaks.append(dict(orientation=sign, frequency_hz=hz, response=peak))
            exponents={}
            for f in CARRIERS:
                groups = [dict(gain=g,D_phase=source[dt,"contrast",f,g,frames(f)]["D_phase"]) for g in GAINS]
                exponents[str(f)] = slope(groups,sign,peak)
            slopes.append(exponents)
            def gap_mean(k):
                period=4*(2+k)
                return np.mean(source[dt,"gray_gap",k,.5,period*math.ceil(272/period)]["D_phase"])
            gaps.append({str(20*k):gap_mean(k)/gap_mean(0) for k in GAPS if k})
        for k, r in measured.items():
            if k[0] != dt: continue
            baseline = archived[k]
            phase.extend(abs(np.array(r["D_phase"])-baseline["D_phase"]).ravel())
            cells.extend(abs(np.array(r["mean_cell_activity"])-baseline["mean_cell_activity"]).ravel())
        se = max(abs(value-slopes[1][key]) for key,value in slopes[0].items())
        ge = max(abs(value-gaps[1][key]) for key,value in gaps[0].items())
        errors = dict(mirror_mean=float(max(cells)),phase_response=float(max(phase)),slope=se,gap_ratio=ge)
        passed=(peaks[0]["orientation"]==peaks[1]["orientation"] and
                peaks[0]["frequency_hz"]==peaks[1]["frequency_hz"] and
                all(errors[k]<=TOL[k] for k in TOL))
        out.append(dict(dt_ms=dt,measured_peak=peaks[0],archived_peak=peaks[1],
                        measured_slopes=slopes[0],archived_slopes=slopes[1],measured_gray_gap_ratio=gaps[0],
                        archived_gray_gap_ratio=gaps[1],max_absolute_errors=errors,passed=passed))
    return dict(completed_utc=utc(), engine=provenance, wavelength=WAVELENGTH, phases_turns=PHASES,
                directions=[1,-1], carrier_grid_hz=GRID, gain_levels=GAINS, tolerances=TOL,
                condition_count=len(measured), phase_pairs=len(measured)*2, mirrored_movies=len(measured)*4,
                gray_gap_ratio_definition="mean D over archived phases divided by matched mean no-gap D",
                results=out, passed=all(row["passed"] for row in out))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--results",type=Path,default=HERE/"results")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--chunk-frames",type=int,default=8)
    p.add_argument("--step",type=int,choices=CLOCKS,
                   help="Run just the indicated step into --work; use an unfiltered run to finalize all steps.")
    args=p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True)
    paths=[args.results/"probe-contrast.json",args.results/"probe-brightness.json"]
    c,b=[json.loads(path.read_text()) for path in paths]
    eng=EnsembleEngine("000",threads=args.threads,chunk_frames=args.chunk_frames,include_flow=False)
    if not all(doc["model"]=="flow/0000/000" and doc["checkpoint_sha256"]==eng.provenance["checkpoint_sha256"]
               and doc["phases_turns"]==list(PHASES) for doc in (c,b)):
        raise ValueError("Wrong development archive or checkpoint")
    import inspect
    spectra_files=[HERE/n for n in ("ensemble_engine.py","prospective_readouts.py","eligibility.py",
                                    "endpoint_thresholds.py","verify_ensemble_000.py")]
    used_code={p.name:file_digest(p) for p in spectra_files}
    for func in (drifting_movie,quarter_movie):
        used_code[func.__name__]=hashlib.sha256(inspect.getsource(func).encode()).hexdigest()
    signature=dict(implementation=used_code,archive={p.name:file_digest(p) for p in paths},engine=eng.provenance,
                   phases=PHASES,wavelength=WAVELENGTH)
    stamp=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    ref=references(c,b)
    measured={}
    for dt in CLOCKS:
        if args.step is not None and args.step!=dt: continue
        journal=args.work/f"clock-{dt}.jsonl"
        if journal.exists():
            for line in journal.read_text().splitlines():
                r=json.loads(line)
                if r["stamp"]!=stamp:raise ValueError("Inputs or measurement code changed; choose new work dir.")
                key=tuple(r["spec"])
                if key in measured:raise ValueError("duplicate persisted condition")
                measured[key]=r
        for i,s in enumerate(k for k in specs() if k[0]==dt):
            if s in measured:continue
            if s not in ref:raise ValueError(f"No archival comparator for {s}")
            start=monotonic()
            row=acquire(eng,s)
            row.update(stamp=stamp,completed_utc=utc())
            with journal.open("a") as fp:
                fp.write(json.dumps(row,allow_nan=False)+"\n");fp.flush()
            measured[s]=row
            print(f"{dt}ms {i+1}/60 {s[1]} {s[2]:g} {monotonic()-start:.1f}s",flush=True)
    if set(measured)==set(specs()):
        report=comparisons(measured,ref,eng.provenance)
        report.update(source_sha256=signature["implementation"],archive_sha256=signature["archive"],
                      implementation_stamp=stamp,first_saved_utc=min(r["completed_utc"] for r in measured.values()),
                      predictor="archived values used after acquisition for paired comparison")
        write_json(args.output,report)
        print(json.dumps({"passed":report["passed"],"conditions":len(measured)}))
        if not report["passed"]:raise SystemExit(1)


if __name__=="__main__":
    main()
