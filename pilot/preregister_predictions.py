"""Generate the frozen C1 design from single-model control data.

python pilot/preregister_predictions.py
python pilot/preregister_predictions.py --expand --model 017 --phase .631 --csv output.csv
python pilot/preregister_predictions.py --expand --count
python pilot/preregister_predictions.py --controls independent_controls.csv --csv conditional.csv
Controls CSV columns: model,wavelength,readout,frequency_hz,phase_turns,D. Optional
acquisition_status (complete by default) and failure_reason annotate failed attempts.
Rows must include only unmodulated gain 11/32 data on the frozen calibration grid.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from c2_endpoint import build_registration
from endpoint_thresholds import EPS, TERMINAL_REASONS, threshold_cmp
from prospective_readouts import orientation, provisional_sign

ROOT=Path(__file__).resolve().parents[1]
PRE=ROOT/"pilot/predictions"
SOURCE=ROOT/"pilot/results"
RATE=50
MU=11/32
STEPS_MS=20
PHASES=(.137,.419,.631,.883)
RATIOS=(.5,1.,1.5,2.,3.)
MODELS=tuple(f"{k:03d}" for k in range(50))
WAVES=(12,16)
GRID=tuple(i/2 for i in range(25))+tuple(range(13,26))
TYPES=("T4b","T5b","T4a","T5a")
READOUTS=("opponent",)+TYPES+("rectified_opponent","flow_x")
FIELDS=("model","phase_turns","wavelength","relative_carrier","peak_hz","carrier_hz","signed_carrier_hz",
        "stimulus","regimen","readout","prediction_source","units","reference_phase_count","orientation",
        "mean_gain","rms_gain","largest_material_band_hz","in_band","tuning_at_carrier_raw",
        "predicted_raw","predicted_oriented","predicted_ratio","predicted_over_matched_rms","predicted_sign","positive_peak","predicted_over_peak",
        "forecast_mean_control_pass","forecast_rms_positive","forecast_magnitude_reversal","status")


def stimulus_grid(original):
    designs={}
    for name,gain in original["gain_schedules"].items():
        if name!="constant":designs[name]=dict(family="deposited",gain=gain)
    for period in (8,16):
        for duty in (.25,.5):
            for floor in (1/8,3/16):
                peak=floor+(MU-floor)/duty
                sizes=int(duty*period)
                vals=[peak]*sizes+[floor]*(period-sizes)
                name=f"square_P{period}_D{int(100*duty)}_floor{int(floor*32)}of32"
                designs[name]=dict(family="square",gain=vals,period=period,duty=duty,floor=floor,
                                   pulse_peak=peak,modulation_hz=RATE/period)
    for hz in (1,2,4):
        period=RATE//math.gcd(RATE,hz)
        vals=[MU+7/32*math.cos(2*math.pi*hz*n/RATE) for n in range(period)]
        designs[f"cosine_{hz}Hz"]=dict(family="cosine",gain=vals,period=period,
                                        modulation_hz=hz,amplitude=7/32)
    for v in designs.values():
        g=np.asarray(v["gain"])
        if not np.isclose(g.mean(),MU,atol=1e-14,rtol=0) or min(g)<=0 or max(g)>1:
            raise ValueError("Gain outside bounds or mean")
        v["period"]=len(g)
        v["rms_gain"]=float(np.sqrt(np.mean(g**2)))
        v["scored_reference_frames"]=len(g)*math.ceil(272/len(g))
    canonical={}
    for name,v in designs.items():
        word=tuple(round(float(x),14) for x in v["gain"])
        period=next(n for n in range(1,len(word)+1) if len(word)%n==0 and word==word[:n]*(len(word)//n))
        prim=word[:period]
        canon=min(prim[j:]+prim[:j] for j in range(period))
        v["minimal_period_frames"]=period
        v["cyclic_equivalence_representative"]=canonical.setdefault(canon,name)
    return designs


def training_controls(path):
    obj=json.loads(path.read_text())
    if (obj["model"]!="flow/0000/000" or tuple(obj["cell_order"])!=TYPES
            or tuple(obj["directions"])!=(1,-1)):
        raise ValueError("Reference must be completed 000 tuning")
    data=defaultdict(dict)
    for row in obj["tuning"]:
        f=row["frequency_hz"]
        if row["dt_ms"]!=STEPS_MS or f not in GRID or row["gain"]!=MU:continue
        cells=np.asarray(row["mean_cell_activity"])
        diff=(cells[:,0,:]-cells[:,1,:])/2
        opp=(diff[:,0]+diff[:,1]-diff[:,2]-diff[:,3])/2
        np.testing.assert_allclose(opp,row["D_phase"],rtol=0,atol=2e-12)
        for key,values in [("opponent",opp)]+list(zip(TYPES,diff.T)):
            by=data[row["wavelength"],key]
            if f in by:raise ValueError("Duplicate archived tuning frequency")
            by[f]=np.asarray(values)
    return data


def read_controls(path):
    data=defaultdict(dict)
    with path.open(newline="") as fp:
        for row in csv.DictReader(fp):
            model=row["model"];w=int(row["wavelength"]);key=row["readout"]
            f=float(row["frequency_hz"]);ph=float(row["phase_turns"])
            if model not in MODELS or w not in WAVES or key not in READOUTS or f not in GRID or ph not in PHASES:
                raise ValueError("Unregistered control coordinates")
            status = row.get("acquisition_status", "complete")
            if status == "technical_pending":
                raise ValueError("Calibration acquisition incomplete: retry the identical inputs")
            if status not in {"complete", "deterministic_failure"}:
                raise ValueError("Unknown calibration acquisition status")
            reason = row.get("failure_reason") or ""
            if status == "deterministic_failure" and reason not in TERMINAL_REASONS:
                raise ValueError("Unregistered deterministic calibration failure reason")
            if status == "complete" and reason:
                raise ValueError("A completed calibration cannot carry a failure reason")
            v = float(row["D"]) if status == "complete" else math.nan
            # The mask distinguishes an absent acquisition from a measured nonfinite value.
            series=data[model,w,key].setdefault(f,np.ma.masked_all(len(PHASES),dtype=float))
            i=PHASES.index(ph)
            if not np.ma.is_masked(series[i]):
                raise ValueError("Duplicate control")
            series[i]=v
    return data


class UnfinishedCalibration(ValueError):
    pass


class FailedCalibration(ValueError):
    pass


def curve(rows):
    # A terminal numerical failure invalidates this calibration even if the
    # remaining coordinates were intentionally skipped after that failure.
    if any(not np.all(np.isfinite(np.ma.asarray(v).compressed())) for v in rows.values()):
        raise FailedCalibration("nonfinite_or_failed_calibration")
    if set(rows) != set(GRID) or any(np.ma.getmaskarray(v).any() for v in rows.values()):
        raise UnfinishedCalibration("incomplete_calibration")
    low = np.asarray(rows[2.], dtype=float)
    raw = np.array([np.mean(rows[f]) for f in GRID], dtype=float)
    raw[[0,-1]] = 0
    sign = provisional_sign(low)
    indexes = [i for i, f in enumerate(GRID) if 0 < f <= 12]
    # GRID is sorted. argmax selects the lower frequency on an exact tie.
    winner = indexes[int(np.argmax(sign * raw[indexes]))]
    peak = float(sign * raw[winner])
    sign = orientation(low, peak, phase_count=len(low))
    return dict(orientation=sign,raw=raw,peak=peak if sign else 0.,
                frequency=float(GRID[winner]) if sign else None,n_phase=len(low))


def folded(f):
    return (np.asarray(f)+RATE/2)%RATE-RATE/2


def output_rows(data,designs,model="*",reference=True):
    for w in WAVES:
        curves={}
        missing={}
        for k in READOUTS:
            if (w,k) not in data:continue
            try:curves[k]=curve(data[w,k])
            except (FailedCalibration, UnfinishedCalibration) as err:
                if reference:raise
                missing[k]=str(err)
        if reference and "opponent" not in curves:raise ValueError("No opponent reference")
        freq=curves.get("opponent",{}).get("frequency")
        for ratio in RATIOS:
            carrier=None if freq is None else ratio*freq
            for name,spec in designs.items():
                candidate=np.array(spec["gain"]);rms=spec["rms_gain"]
                for regimen,g in (("candidate",candidate),("matched_mean",[MU]),("matched_rms",[rms])):
                    g=np.asarray(g)
                    amp=np.abs(np.fft.fft(g)/(len(g)*MU))
                    power=amp**2
                    bands=folded((0. if carrier is None else carrier)+np.fft.fftfreq(len(g),d=1/RATE))
                    largest=float(max(abs(bands[power>1e-10*max(power)])))
                    inband=bool(carrier is not None and carrier<=12 and largest<=12+1e-10)
                    for readout in READOUTS:
                        proxy=reference and readout in ("rectified_opponent","flow_x")
                        if freq is None or (not proxy and readout not in curves):
                            absent = "opponent" if freq is None else readout
                            reason = missing.get(absent, "unscorable_orientation" if absent in curves else
                                                 "incomplete_calibration")
                            yield dict(model=model,phase_turns="*",wavelength=w,relative_carrier=ratio,
                                       peak_hz=freq,carrier_hz=carrier,stimulus=name,regimen=regimen,readout=readout,
                                       prediction_source="network_readout_calibration",
                                       status=reason)
                            continue
                        cr=curves["opponent"] if proxy else curves[readout]
                        orient=cr["orientation"]
                        tar=cr["raw"]/cr["peak"] if proxy else cr["raw"]
                        T=lambda f:np.sign(f)*np.interp(abs(f),GRID,tar)
                        signed=float(folded(carrier));baseline=float(T(signed));raw=float(power@T(bands))
                        ov=raw*orient
                        peak=1. if proxy else cr["peak"]
                        mean_ok=peak>0 and threshold_cmp(orient*baseline/peak,.10)>=0
                        rms_ok=peak>0 and threshold_cmp(orient*baseline*(rms/MU)**2/peak,0)>0
                        if not orient:
                            status="unscorable_orientation"
                        elif threshold_cmp(orient*baseline/peak,0)<=0:status="nonpositive_reference_control"
                        else:status="ok"
                        normalized=raw/baseline if status=="ok" else None
                        sign=threshold_cmp(ov/peak,0) if orient else None
                        yield dict(model=model,phase_turns="*",wavelength=w,relative_carrier=ratio,peak_hz=freq,
                             carrier_hz=carrier,signed_carrier_hz=signed,stimulus=name,regimen=regimen,readout=readout,
                             prediction_source="opponent_shape_proxy" if proxy else ("000_readout_calibration" if reference else "network_readout_calibration"),
                             units="000_opponent_peak" if proxy else ("decoder_horizontal_output" if readout=="flow_x" else "model_activity"),
                             reference_phase_count=cr["n_phase"],orientation=orient,mean_gain=float(g.mean()),
                             rms_gain=float(np.sqrt(np.mean(g**2))),largest_material_band_hz=largest,in_band=int(inband),
                             tuning_at_carrier_raw=baseline,predicted_raw=raw,predicted_oriented=(ov if orient else None),
                             predicted_ratio=normalized,predicted_over_matched_rms=(normalized/(rms/MU)**2 if normalized is not None else None),
                             predicted_sign=sign,positive_peak=peak,
                             predicted_over_peak=ov/peak if peak>0 else None,forecast_mean_control_pass=int(mean_ok),
                             forecast_rms_positive=int(rms_ok),forecast_magnitude_reversal=int(
                                 regimen=="candidate" and inband and mean_ok and rms_ok and threshold_cmp(ov/peak,-.10)<=0 and orient!=0),status=status)


def csv_bytes(rows):
    memory=io.StringIO(newline="")
    writer=csv.DictWriter(memory,fieldnames=FIELDS,lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k:format(v,".15g") if isinstance(v,(float,np.floating)) else v for k,v in r.items()})
    return memory.getvalue().encode()


def write_csv(path,payload):
    if path.suffix==".gz":
        with path.open("wb") as out:
            with gzip.GzipFile(filename="",fileobj=out,mode="wb",mtime=0) as gz:gz.write(payload)
    else:path.write_bytes(payload)


def get_design(designs,source):
    count=len(WAVES)*len(RATIOS)*len(designs)*3*len(READOUTS)
    return dict(version=2,endpoint_dead_zone=EPS,model_ids=MODELS,phase_turns=PHASES,directions=[1,-1],wavelength_columns=WAVES,
                display_hz=RATE,dt_ms=STEPS_MS,gray_adapt_seconds=1,stimulus_adapt_frames=136,
                relative_carriers=RATIOS,shared_carrier_anchor="opponent",calibration_grid_hz=GRID,
                calibration_window_frames=272,calibration_gain=MU,
                stimulus_intensity="0.5 + 0.37*g[n]*cos(2*pi*(v/lambda-d*(f*n/50+phase_turns)))",
                schedule_period_start="n=0 is first scored frame; extend cyclically to negative adaptation indices",
                sign_convention="positive orientation from unanimity at 2 Hz, fixed per model/wavelength/readout before gains",
                peak_rule="Maximum positive phase-mean oriented control on the half-Hz knots 0.5 through 12 Hz inclusive, choosing the lowest frequency among exact ties. Knots above 12 Hz serve interpolation only. All oriented 2-Hz responses divided by this peak must exceed the zero dead zone. Shared opponent peak determines all physical movies. If opponent orientation fails, relative carriers cannot be scored.",
                interpolant="Set endpoints 0 and 25 Hz to 0; linear positive half-band, odd and 50 Hz periodic signed extension.",
                spectrum="DFT normalized by period length and fixed MU=11/32: draw=sum_j abs(DFT(g)[j]/(P*MU))^2*T(f+j*50/P); d_oriented=orientation*draw. Score relative to T(f) only if oriented T(f)>epsilon.",
                material_line_relative_power=1e-10,primary_absolute_frequency_hz=12,
                band_rule="Actual physical carrier must be <=12 Hz; also require every discrete-time sideband above relative line power cutoff to have folded |f|<=12 Hz. Preserve actual carrier, including above Nyquist, and its alias as diagnostics.",
                control_rule="Per readout retain a condition for primary inference if all four oriented duration-matched constant-mean phase controls reach 0.10 of the greatest positive oriented tuning knot. Use same rule for each prespecified analysis. Record weak-control and band statuses separately.",
                criterion="Primary reversal: each of the four phase-specific oriented responses <= -0.10 of its own positive tuning peak; each paired mean control >= +0.10 peak and each RMS control >0; require numerical stability, orientation and in-band stimulus. Also report sensitivity requiring all RMS controls >=0.10 peak. Sign-only reversal requires all four <0 and is diagnostic. Numerical rows forecast criteria from calibration means; actual gates and measured reversals must be reported separately.",
                rms_comparator="For each candidate, same window and carrier, unmodulated gain sqrt(mean(g^2)). It is a new measurement with independent secondary comparison. Primary ratios always use the mean-matched control. Spectral model predicts RMS control via amplitude^2 scaling from MU.",
                schedules=designs,regimens=["candidate","matched_mean","matched_rms"],readouts=READOUTS,
                reference_disclosure="000-only historical two-phase unmodulated tuning; 50 model IDs and four phases share static numerical predictions, including actual 000. This is a reference-shape transfer. No prospective ensemble outcomes were accessed.",
                proxy_disclosure="No historical 000 neuron-wise rectified or decoder calibration. Only these two reference rows transfer the signed opponent curve in units of its 000 tuning peak. Their network-conditioned predictions use their actual own calibration and units.",
                conditional_input_schema="CSV model,wavelength,readout,frequency_hz,phase_turns,D; all four phases per calibration frequency. D is raw half-difference of right/left means. One dense calibration block per readout and wavelength. By default all 50 IDs appear even if missing from input; --model limits output. acquisition_status may be complete or deterministic_failure with failure_reason; a technical_pending record blocks finalization. A measured nonfinite or terminal failure gives nonfinite_or_failed_calibration. An absent calibration is incomplete_calibration and requires retry.",
                conditional_forecast="Recompute the same formula from the future model's unmodulated controls only. The result is a prospective estimator conditional on calibration; coefficients, axes and decision rules are frozen.",
                arithmetic_zero_rule="Predicted oriented D within +/-1e-6 of zero in own-peak units has sign 0. Normalization requires an oriented reference control above the same zero band.",
                row_contract={"factored_rows":count,"expanded_rows":count*len(MODELS)*len(PHASES),
                              "broadcast_axes":["model","phase_turns"],"reference_sources_sha256":source})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=SOURCE)
    parser.add_argument("--output",type=Path,default=PRE)
    parser.add_argument("--expand",action="store_true")
    parser.add_argument("--count",action="store_true")
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--phase",type=float,choices=PHASES)
    parser.add_argument("--controls",type=Path)
    parser.add_argument("--csv",type=Path)
    args=parser.parse_args()
    if args.expand:
        cfg=json.loads((args.output/"design.json").read_text())
        with gzip.open(args.output/"reference_predictions.csv.gz","rt",newline="") as fh:base=list(csv.DictReader(fh))
        if len(base)!=cfg["row_contract"]["factored_rows"]:raise ValueError("Mismatched factored rows")
        ids=[args.model] if args.model else MODELS
        phases=[args.phase] if args.phase is not None else PHASES
        count=len(base)*len(ids)*len(phases)
        if args.count:print(count);return
        if args.csv is None:parser.error("--expand requires --csv or --count")
        write_csv(args.csv,csv_bytes(dict(r,model=i,phase_turns=p) for i in ids for p in phases for r in base))
        return
    if args.controls:
        if not args.csv:parser.error("--controls requires --csv")
        cfg=json.loads((args.output/"design.json").read_text())
        d=read_controls(args.controls)
        requested_models=[args.model] if args.model else MODELS
        rows=(r for model in requested_models for r in
              output_rows({(w,k):v for (m,w,k),v in d.items() if m==model},cfg["schedules"],model,False))
        write_csv(args.csv,csv_bytes(rows));return
    files=("run.json","probe-contrast.json")
    source={n:hashlib.sha256((args.results/n).read_bytes()).hexdigest() for n in files}
    designs=stimulus_grid(json.loads((args.results/files[0]).read_text()))
    cfg=get_design(designs,source)
    rows=list(output_rows(training_controls(args.results/files[1]),designs))
    if len(rows)!=cfg["row_contract"]["factored_rows"]:raise ValueError("Incomplete reference Cartesian product")
    cfg["c2_primary_mae"]=build_registration(rows,designs,args.results/"spectral-panel.json")
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"design.json").write_text(json.dumps(cfg,indent=2,allow_nan=False)+"\n")
    write_csv(args.output/"reference_predictions.csv.gz",csv_bytes(rows))
    print("factored rows",len(rows),"expanded rows",cfg["row_contract"]["expanded_rows"])


if __name__=="__main__":
    main()
