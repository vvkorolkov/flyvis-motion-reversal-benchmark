"""Offline analysis of the 000 acquisition check (Python + NumPy; no FlyVis/weights).

After verify_ensemble_000.py completes, use --pack WORK --check WORK/validation.json
to make the compact raw evidence. Reanalyze published rows using only --rows and
--output. The first JSONL entry binds inputs, simulator and acquisition source digests.
"""
import argparse
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from preregister_probes import development_calibration, interpolate, slope
from endpoint_thresholds import threshold_cmp

HERE = Path(__file__).resolve().parent
DT = (20,10,5)
GRID = tuple(n/2 for n in range(1,25))
GAINS = (1/32, 1/16, 1/8, 11/64, 11/32, 1/2, 3/4, 1.)
CARRIERS = (2., 5.5, 50*math.acos(2/3)/(2*math.pi), 12.)
GAPS = (0,2,4,8)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pack(work, metadata, output):
    validation = json.loads(metadata.read_text())
    header = {k:validation[k] for k in (
        "engine","implementation_stamp","source_sha256","archive_sha256","wavelength","phases_turns",
        "directions","tolerances","condition_count","completed_utc","first_saved_utc")}
    header["type"]="acquisition_metadata"
    buffer = io.BytesIO()
    def line(obj):
        return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()+b"\n"
    totals = []
    with gzip.GzipFile(fileobj=buffer,mode="wb",mtime=0) as out:
        out.write(line(header))
        for dt in DT:
            for ln in (work/f"clock-{dt}.jsonl").read_text().splitlines():
                row=json.loads(ln)
                if row["stamp"] != header["implementation_stamp"] or row["spec"][0] != dt:
                    raise ValueError("Inconsistent acquisition stamp or clock")
                totals.append(tuple(row["spec"]))
                out.write(line(row))
    if len(set(totals)) != len(totals) or len(totals) != header["condition_count"]:
        raise ValueError("Duplicate or incomplete acquisition evidence")
    output.write_bytes(buffer.getvalue())


def expected_keys():
    for dt in DT:
        for f in GRID:yield dt,"tuning",f,11/32,272
        for f in CARRIERS:
            for g in GAINS:yield dt,"contrast",f,g,round(math.ceil(272*f/50)*50/f)
        for k in GAPS:
            period=4*(2+k)
            yield dt,"gray_gap",k,.5,period*math.ceil(272/period)


def registered_table(source, dt):
    by_freq={f:source[(dt,"tuning",f,11/32,272)] for f in GRID}
    sign,hz,peak=development_calibration(by_freq,2)
    exponents,eligible={},{}
    for f in CARRIERS:
        n=round(math.ceil(272*f/50)*50/f)
        levels=[dict(gain=g,D_phase=source[(dt,"contrast",f,g,n)]["D_phase"]) for g in GAINS]
        exponent=slope(levels,sign,peak)
        exponents[f]=exponent
        if all(threshold_cmp(sign*v/peak,.10)>=0 for v in source[(dt,"contrast",f,11/32,n)]["D_phase"]):
            eligible[f]=exponent
    derived={str(factor):interpolate(eligible,hz*factor)[0] for factor in (.5,1.,1.5)}
    gap={k:source[(dt,"gray_gap",k,.5,4*(2+k)*math.ceil(272/(4*(2+k))))]["D_phase"] for k in GAPS}
    if any(threshold_cmp(sign*v/peak,.1)<0 for v in gap[0]):raise ValueError("Weak no-gap control")
    ratios={str(k*20):[y/y0 for y,y0 in zip(gap[k],gap[0])] for k in GAPS if k}
    return dict(orientation=sign,peak_hz=hz,peak=peak,
                measured_carrier_exponents={str(k):v for k,v in exponents.items()},
                interpolated_forecast_exponents=derived,
                gray_gap_phase_ratios=ratios,gray_gap_mean_of_phase_ratios={k:mean(v) for k,v in ratios.items()},
                gray_gap_ratio_of_phase_means={str(k*20):mean(gap[k])/mean(gap[0]) for k in GAPS if k})


def get_archive(contrast,brightness):
    archive={}
    for label,rows in (("tuning",contrast["tuning"]),("contrast",contrast["rows"])):
        for r in rows:
            if r["wavelength"]==12:
                archive[r["dt_ms"],label,r["frequency_hz"],r["gain"],r["scored_reference_frames"]]=r
    for r in brightness["rows"]:
        if r["wavelength"]==12 and r["family"]=="quarter" and r["background"]==.5:
            archive[r["dt_ms"],"gray_gap",r["gap_frames"],.5,r["scored_frames"]]=r
    return archive


def analyze(rows_path, results, forecast_path):
    with gzip.open(rows_path,"rt") as stream:
        header=json.loads(next(stream)); data=[json.loads(ln) for ln in stream]
    if (header["engine"]["model"]!="flow/0000/000" or header["wavelength"]!=12 or
            header["engine"]["device"]!="cpu" or header["engine"]["flyvis"]!="1.2.0" or
            header["phases_turns"]!=[.137,.419] or header["directions"]!=[1,-1]):
        raise ValueError("Unexpected development replay metadata")
    paths=[results/"probe-contrast.json",results/"probe-brightness.json"]
    if any(digest(p)!=header["archive_sha256"][p.name] for p in paths):raise ValueError("Archived data digest")
    contrast,bright=[json.loads(path.read_text()) for path in paths]
    if any(doc["checkpoint_sha256"]!=header["engine"]["checkpoint_sha256"] for doc in (contrast,bright)):
        raise ValueError("Checkpoint digest mismatch")
    forecast=json.loads(forecast_path.read_text())
    original=get_archive(contrast,bright)
    measured={tuple(r["spec"]):r for r in data}
    if (set(measured)!=set(expected_keys()) or len(measured)!=len(data)
            or any(r["stamp"]!=header["implementation_stamp"] for r in data)):
        raise ValueError("Wrong, duplicated or mixed replay conditions")
    bounds=header["tolerances"]
    out=[]
    for dt in DT:
        fresh,prior=[registered_table(table,dt) for table in (measured,original)]
        max_error={k:0. for k in ("mirror_mean","phase_response","slope","interpolated_forecast_slope","gap_ratio")}
        def error(name,a,b):
            delta=np.max(np.abs(np.asarray(a)-np.asarray(b)))
            if not np.isfinite(delta):raise ValueError("Nonfinite error in 000 replay")
            max_error[name]=max(float(delta),max_error[name])
        for key,r in measured.items():
            if key[0]!=dt:continue
            mirror=np.asarray(r["mean_cell_activity"])
            if mirror.shape!=(2,2,4) or r["scored_updates"]!=key[-1]*(20//dt):raise ValueError("Invalid readout shape")
            reconstructed=(mirror[:,0]-mirror[:,1]) @ np.array([.25,.25,-.25,-.25])
            np.testing.assert_allclose(reconstructed,r["D_phase"],rtol=0,atol=2e-12)
            error("mirror_mean",mirror,original[key]["mean_cell_activity"])
            error("phase_response",r["D_phase"],original[key]["D_phase"])
        published_slopes={str(float(r["relative_frequency"])):r["predicted_full_range_exponent"] for
                          r in forecast["contrast_forecasts"] if r["dt_ms"]==dt and r["wavelength"]==12}
        published_gap={str(int(r["gap_ms"])):r for r in forecast["gap_forecasts"]
                       if r["dt_ms"]==dt and r["wavelength"]==12 and r["level"]=="gray"}
        for key, val in fresh["measured_carrier_exponents"].items():error("slope",val,prior["measured_carrier_exponents"][key])
        for key, val in fresh["interpolated_forecast_exponents"].items():
            error("interpolated_forecast_slope",val,published_slopes[key])
            np.testing.assert_allclose(prior["interpolated_forecast_exponents"][key],published_slopes[key],rtol=0,atol=2e-12)
        for key, value in fresh["gray_gap_phase_ratios"].items():
            error("gap_ratio",value,published_gap[key]["reference_phase_ratios"])
            np.testing.assert_allclose(prior["gray_gap_phase_ratios"][key],published_gap[key]["reference_phase_ratios"],rtol=0,atol=2e-12)
            error("gap_ratio",mean(value),published_gap[key]["predicted_gap_to_no_gap_by_phase"][0])
        ok= (fresh["orientation"]==prior["orientation"] and fresh["peak_hz"]==prior["peak_hz"]
             and all(x<=bounds["slope" if k=="interpolated_forecast_slope" else k] for k,x in max_error.items()))
        out.append(dict(dt_ms=dt,official_replay=fresh,archived_reference=prior,max_absolute_errors=max_error,passed=ok))
    return dict(model="flow/0000/000",passed=all(r["passed"] for r in out),
                completed_utc=header["completed_utc"],first_saved_utc=header["first_saved_utc"],
                scope="Development-only replay of both archived phases and mirrored directions at wavelength 12; no held-out checkpoints.",
                coverage=dict(steps_ms=DT,wavelength=12,per_clock=dict(tuning_frequencies=len(GRID),
                              constant_contrast_movies=len(CARRIERS)*len(GAINS),gray_gap_durations=len(GAPS)),
                              conditions=len(measured),phase_mirror_pairs=2*len(measured),mirrored_movies=4*len(measured)),
                landmarks=dict(full_range_exponents="OLS(log gain, log mean oriented phase response) at each archival carrier",
                               interpolated_forecasts="Registered piecewise linear interpolation of independently remeasured eligible exponents at peak-relative carriers",
                               gray_gap_mean_of_phase_ratios="mean of the two phase-matched D_gap/D_no_gap ratios, exactly as used in the registered forecast"),
                acquisition=header,source_forecast_sha256=digest(forecast_path),
                evidence_sha256=digest(rows_path),analysis_script_sha256=digest(Path(__file__)),clocks=out)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rows",type=Path,required=True)
    cli.add_argument("--pack",type=Path,help="Directory containing completed acquisition JSONL files")
    cli.add_argument("--check",type=Path,help="Validation metadata from verify_ensemble_000.py")
    cli.add_argument("--results",type=Path,default=HERE/"results")
    cli.add_argument("--forecasts",type=Path,default=HERE/"predictions/probe-forecasts.json")
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    if bool(args.pack)!=bool(args.check):cli.error("Use --pack and --check together")
    if args.pack:pack(args.pack,args.check,args.rows)
    report=analyze(args.rows,args.results,args.forecasts)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(report["passed"],report["coverage"],report["completed_utc"])
    if not report["passed"]:raise SystemExit(1)


if __name__=="__main__":
    main()
