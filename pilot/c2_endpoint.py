"""Build and score the P1 paired-error endpoint without running a network.

Run from the root after C2:
  python pilot/c2_endpoint.py --predictions conditional.csv --observations opponent.csv --output score.json

Use the unmodified conditional-forecast CSV written before modulation. The observation
CSV contains model,wavelength,relative_carrier,stimulus,phase_turns,D,D_mean,D_rms,
controls_stable,candidate_stable,acquisition_status,attempt_count for the candidate
opponent readout at 20 ms. Include unit_id to cross-check every scored observation
with its final acquisition record. Pass --audit-report once for an ensemble report
or once per model for separate reports. D is the raw mirror
half-difference, D_mean and D_rms are the duration- and phase-matched raw control
half-differences; controls_stable is 1 only if the numerical control screen passed.
candidate_stable applies the same finite, absolute-activity <=100 screen to both
modulated mirror traces. Set acquisition_status=complete or deterministic_failure;
for the latter supply failure_reason and leave unreadable measurements blank. Both
require the observation's positive integer attempt_count from its execution log.
An unattempted observation blocked by a logged terminal prerequisite has
acquisition_status=blocked, attempt_count=0, prerequisite (ledger entry ID), and
failure_reason from that terminal entry. Empty rows do not imply a terminal failure.
Missing in-band trials and technical_pending are unfinished; retry identical inputs
before issuing a final score. Missing trials are allowed for an already failed
calibration or an ineligible band. Extra scheduled conditions outside P1 are ignored.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from acquisition_attempts import index_final_reports, read_audit_reports, verify_scored_unit
from endpoint_thresholds import EPS, TERMINAL_REASONS, threshold_cmp

ROOT = Path(__file__).resolve().parents[1]


def key(row):
    return int(row["wavelength"]), float(row["relative_carrier"]), row["stimulus"]


def observation_index(rows, keys, ids, phases, units=None):
    indexed = {}
    for row in rows:
        if row["model"] not in ids or key(row) not in keys:
            continue
        phase = float(row["phase_turns"])
        if phase not in phases:
            raise ValueError("Unregistered observation phase")
        location = (row["model"], key(row), phase)
        if location in indexed:
            raise ValueError(f"Duplicate P1 observation: {location}")
        status = row.get("acquisition_status")
        if status == "technical_pending":
            raise ValueError(f"Acquisition incomplete at {location}; retry the identical inputs")
        if status not in {"complete", "deterministic_failure", "blocked"}:
            raise ValueError(f"Invalid acquisition_status at {location}")
        count = str(row.get("attempt_count", ""))
        if status == "blocked":
            if count != "0" or not str(row.get("prerequisite") or "").strip():
                raise ValueError(f"Blocked observation needs attempt_count=0 and a prerequisite ledger ID at {location}")
        elif not (count.isascii() and count.isdecimal() and int(count) >= 1):
            raise ValueError(f"Expected a positive integer attempt_count at {location}")
        if status in {"deterministic_failure", "blocked"}:
            if row.get("failure_reason") not in TERMINAL_REASONS:
                raise ValueError(f"Unknown terminal failure_reason at {location}")
        elif any(str(row.get(k)) not in {"0", "1"} for k in ("controls_stable", "candidate_stable")):
            raise ValueError(f"Expected binary controls_stable and candidate_stable at {location}")
        audit_status = "completed" if status == "complete" else status
        verify_scored_unit(row, units, audit_status, row.get("failure_reason"))
        indexed[location] = row
    return indexed


def forecast_index(rows, keys, ids):
    indexed = {}
    for row in rows:
        if row["readout"] != "opponent" or row["regimen"] != "candidate":
            continue
        if row["model"] == "*":
            raise ValueError("Use the per-network conditional prediction file")
        if row["model"] not in ids or key(row) not in keys:
            continue
        if row.get("phase_turns") != "*" or row.get("prediction_source") != "network_readout_calibration":
            if row.get("status") not in {"missing_opponent_anchor", "missing_readout_calibration"}:
                raise ValueError("Expected a phase-independent, network-calibrated forecast")
        location = (row["model"], key(row))
        if location in indexed:
            raise ValueError(f"Duplicate conditional prediction: {location}")
        indexed[location] = row
    return indexed


def condition_errors(row, observed):
    """Return errors, final failure reason and measured threshold distances in peak units."""
    distances = []
    if row is None or row["status"] in {"incomplete_calibration", "missing_opponent_anchor",
                                        "missing_readout_calibration"}:
        raise ValueError("Calibration acquisition incomplete; retry identical inputs before final scoring")
    if row["status"] in {"nonfinite_or_failed_calibration", "unscorable_orientation"}:
        return None, row["status"], distances
    if row["status"] not in {"ok", "nonpositive_reference_control"}:
        raise ValueError(f"Unknown calibration status {row['status']}")
    if str(row.get("in_band")) != "1":
        return None, "outside_primary_band", distances
    peak, sign = float(row["positive_peak"]), int(row["orientation"])
    predicted = float(row["predicted_raw"])
    if sign not in (-1, 1) or not math.isfinite(peak) or peak <= 0 or not math.isfinite(predicted):
        return None, "invalid_forecast", distances
    if any(obs is None for obs in observed):
        raise ValueError("In-band observation acquisition incomplete; retry or supply terminal failure rows")
    errors = []
    for obs in observed:
        if obs["acquisition_status"] in {"deterministic_failure", "blocked"}:
            return None, obs["failure_reason"], distances
        if str(obs["controls_stable"]) != "1":
            return None, "unstable_control", distances
        if str(obs["candidate_stable"]) != "1":
            return None, "unstable_modulated_trial", distances
        if any(obs.get(field) in (None, "") for field in ("D", "D_mean", "D_rms")):
            raise ValueError("Completed observation lacks a response; retry or supply its terminal failure")
        actual, mean_control, rms_control = (float(obs[k]) for k in ("D", "D_mean", "D_rms"))
        if not all(map(math.isfinite, (actual, mean_control, rms_control))):
            return None, "nonfinite_readout", distances
        mean_fraction = sign * mean_control / peak
        rms_fraction = sign * rms_control / peak
        distances.extend((abs(mean_fraction - .10), abs(rms_fraction)))
        if threshold_cmp(mean_fraction, .10) < 0 or threshold_cmp(rms_fraction, 0) <= 0:
            return None, "ineligible_control", distances
        errors.append((abs(actual - predicted) / peak, abs(actual - mean_control) / peak))
    return tuple(math.fsum(x) / len(observed) for x in zip(*errors)), None, distances


def score(design, forecasts, observations, *, audit_reports=None):
    p = design["c2_primary_mae"]
    keys = [key(r) for r in p["conditions"]]
    phases = design["phase_turns"]
    ids = [model for model in design["model_ids"] if model != "000"]
    preds = forecast_index(forecasts, keys, ids)
    obs = observation_index(observations, keys, ids, phases, index_final_reports(audit_reports))
    records = []
    for model in ids:
        errors, failures, distances, attempts = [], [], [], []
        for k in keys:
            rows = [obs.get((model, k, ph)) for ph in phases]
            counts = [int(entry["attempt_count"]) if entry is not None else None for entry in rows]
            attempts.append({"wavelength": k[0], "relative_carrier": k[1], "stimulus": k[2],
                             "attempts_by_phase": counts,
                             "blocked_by_phase": [
                                 {"phase_turns": ph, "prerequisite": entry["prerequisite"],
                                  "failure_reason": entry["failure_reason"]}
                                 for ph, entry in zip(phases, rows)
                                 if entry is not None and entry["acquisition_status"] == "blocked"]})
            estimate, reason, control_distances = condition_errors(preds.get((model, k)), rows)
            distances.extend(control_distances)
            if reason:
                failures.append({"wavelength": k[0], "relative_carrier": k[1], "stimulus": k[2], "reason": reason})
            else:
                errors.append(estimate)
        result = {"model": model, "eligible_conditions": len(errors), "unavailable_conditions": failures,
                  "acquisition_attempts": attempts}
        if failures:
            result["status"] = "unavailable"
        else:
            rule, null = (math.fsum(x) / len(keys) for x in zip(*errors))
            comparison = threshold_cmp(rule, null)
            distances.append(abs(null - rule))
            result.update(spectral_mae=rule, unchanged_mae=null, paired_mae_advantage=null-rule,
                          status={-1: "win", 0: "tie", 1: "loss"}[comparison])
        result["nearest_threshold_distance_peak_units"] = min(distances, default=None)
        records.append(result)
    counts = Counter(row["status"] for row in records)
    low, high = counts["win"], counts["win"] + counts["unavailable"]
    decision = ("useful" if low >= p["useful_min_wins"] else
                "usefulness_refuted_in_band" if high <= p["refuted_max_wins"] else "inconclusive")
    return {"decision": decision, "dead_zone": EPS, "phase_turns": phases,
            "independent_networks": len(ids), "wins": low,
            "ties": counts["tie"], "losses": counts["loss"], "unavailable": counts["unavailable"],
            "possible_wins": [low, high], "models": records}


def build_registration(reference_rows, schedules, pilot_file):
    frozen = [row for row in reference_rows if row["readout"] == "opponent" and row["regimen"] == "candidate"
              and row["in_band"] == 1]
    keys = [dict(wavelength=r["wavelength"], relative_carrier=r["relative_carrier"], stimulus=r["stimulus"])
            for r in frozen]
    if len(keys) != len({key(r) for r in keys}) or not keys:
        raise ValueError("Invalid fixed condition set")
    prior = json.loads(pilot_file.read_text())
    if prior["model"] != "flow/0000/000" or prior["display_hz"] != 50:
        raise ValueError("Invalid development source")
    comparable = [r for r in prior["rows"] if r["dt_ms"] == 20 and r["group"] == "inband" and r["eligible"]]
    # That acquisition uses wavelength 12 and two phases throughout (measure_spectral_panel.py).
    def dev_mae(rows):
        paired = [(abs(d-r["predicted_raw"])/r["tuning_peak"], abs(d-c)/r["tuning_peak"])
                  for r in rows for d,c in zip(r["D_phase"], r["D_constant_phase"])]
        if not paired:
            raise ValueError("No matching development trials")
        spec, base = (math.fsum(x)/len(paired) for x in zip(*paired))
        return {"conditions": len(rows), "phases": prior["phases_turns"],
                "spectral_mae": round(spec, 12), "unchanged_mae": round(base, 12)}
    def same_wave(row, forecast):
        schedule = schedules[forecast["stimulus"]]
        return (forecast["wavelength"] == 12 and abs(forecast["carrier_hz"] - row["frequency_hz"]) < 1e-10
                and len(schedule["gain"]) == len(row["gain_values"])
                and all(abs(a-b) < 1e-12 for a,b in zip(schedule["gain"], row["gain_values"])))
    matches = [(row, f) for row in comparable for f in frozen if same_wave(row, f)]
    exact_window = [r for r,f in matches if
                    r["scored_reference_frames"] == schedules[f["stimulus"]]["scored_reference_frames"]]
    return dict(conditions=keys, condition_count=len(keys), readout="opponent", dt_ms=20,
                fixed_panel="Coordinates of all in-band candidate opponent reference forecasts from 000. "
                            "Preserve this list at each target's own calibrated peak; do not exchange unavailable cells.",
                paired_error="Average over the four phases within each condition, then equally over the registered "
                             "conditions. Scale each absolute error by the positive target opponent tuning peak for "
                             "the same wavelength. Compute the spectral error using the frozen network-conditioned "
                             "prediction; the no-change error uses that phase's directly measured mean-matched control.",
                eligibility="Complete panel and phases, stable calibrated network, material sidebands and physical "
                            "carrier within 12 Hz, measured oriented mean control >=0.10 of peak and RMS control >0 "
                            "at every phase. Keep candidate errors regardless of sign or size. Unavailable cases "
                            "are counted; no pairwise deletion, substitution or imputation.",
                dead_zone_peak_units=EPS,
                thresholds="A closed dead zone of +/-1e-6 peak units applies to MAE differences and normalized "
                           "control boundaries. Inside the zone, the >=0.10 mean-control gate passes, the >0 RMS "
                           "gate fails, and an MAE comparison is a scored tie. For each network report the "
                           "minimum absolute distance to the nominal tested control or MAE threshold.",
                acquisition="Log identical-input technical retries until complete, preserving attempt_count per "
                            "observation and the full attempt ledger. Nonfinite or over-limit modulated activity "
                            "is terminal and makes the condition unavailable even with a finite D. Missing "
                            "required rows or technical_pending prevent final scoring. If a logged terminal prerequisite "
                            "prevents an observation, emit blocked with attempt_count=0, prerequisite ledger ID "
                            "and its terminal failure_reason.",
                useful_min_wins=25, refuted_max_wins=17, independent_models="001--049",
                decision="A win requires spectral MAE lower by more than the normalized dead zone. Ties are nonwins. Call useful when W>=25; "
                         "refute usefulness in band when W+U<=17 (U unavailable); otherwise inconclusive. "
                         "Report W, losses, ties and U with the [W,W+U] bound. Wilson intervals are descriptive.",
                development_expectation="The spectral rule is expected to have larger MAE than no change. "
                                        "Checkpoint 000's analogous B2 observations cover two phases, one wavelength "
                                        "and several different carriers/windows. They are a directional rationale; "
                                        "the full prospective panel was not measured.",
                development_comparison={"source": pilot_file.name, "sha256": hashlib.sha256(pilot_file.read_bytes()).hexdigest(),
                                        "all_eligible_B2_smooth": dev_mae(comparable),
                                        "same_waveform_and_carrier": dev_mae([r for r,_ in matches]),
                                        "same_waveform_carrier_and_window": dev_mae(exact_window),
                                        "rms_control_measured_in_B2_panel": False})


def read_csv(path):
    with (gzip.open(path, "rt", newline="") if path.suffix == ".gz" else path.open(newline="")) as stream:
        return list(csv.DictReader(stream))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--design", type=Path, default=ROOT/"pilot/predictions/design.json")
    cli.add_argument("--predictions", type=Path, required=True)
    cli.add_argument("--observations", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--audit-report", type=Path, action="append",
                     help="Final acquisition audit JSON; repeat for separate model reports")
    args = cli.parse_args()
    summary = score(json.loads(args.design.read_text()), read_csv(args.predictions), read_csv(args.observations),
                    audit_reports=read_audit_reports(args.audit_report))
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
