"""Score the frozen contrast and quarter-step C3 endpoints from completed measurements.

Usage: python pilot/c3_endpoint.py --observations probes.csv --controls native-calibration-*ms.csv --output scores.json

Long CSV columns: model,dt_ms,wavelength,kind,phase_turns,relative_carrier,gain,
gap_frames,level,D,orientation,positive_peak,peak_hz,run_status,unit_id,attempt_count.
D is the signed, preorientation opponent mirror half-difference. Each condition has
one terminal row per phase, irrespective of the number of logged attempts. Rows:
  calibration: four signed 2-Hz anchors; any supplied orientation, positive_peak or
      peak_hz must agree with curve() on the independent unmodulated opponent table;
  contrast: relative_carrier and gain (the 11/32 row is also the reference);
  no_gap: one common reference per phase;
  gap: gap_frames (2/4/8), level (dark/gray/light).
Leave inapplicable fields empty. The authorized engine supplies run_status=ok or
a terminal reason (nonfinite, unstable, unscorable_orientation,
weak_control or outside_primary_band) from the matching native traces. An unresolved
technical_pending condition cannot produce a final report: retry the same inputs.
An incomplete acquisition produces provisional counts and no final majority or Wilson
conclusion. Audit the measurement log against the planned rows before interpretation.
Blocked presentations have zero attempts in the acquisition ledger and are omitted
from the C3 observation table. --controls takes the native calibration exports for all
steps and models (or their effective controls exports without an optional ledger audit).
The full registered grid and four phases are required to establish a scorable anchor.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from acquisition_attempts import index_final_reports, read_audit_reports, verify_scored_unit
from endpoint_thresholds import EPS, TERMINAL_REASONS, threshold_cmp
from preregister_predictions import GRID, curve
from preregister_probes import slope, wilson

FORECASTS = Path(__file__).with_name("predictions") / "probe-forecasts.json"
ENDPOINTS = ("subquadratic", "approximately_linear", "point_accuracy", "gray_gap_80ms")
LEVELS = ("dark", "gray", "light")
TERMINAL = TERMINAL_REASONS | {"ok"}
CONTROL_GAIN = 11 / 32


class Margins:
    """Record the closest observed boundary in each commensurate unit."""
    def __init__(self):
        self.nearest = {}

    def compare(self, value, boundary, unit, name):
        distance = abs(value - boundary)
        if unit not in self.nearest or distance < self.nearest[unit]["distance"]:
            self.nearest[unit] = dict(distance=distance, value=value, boundary=boundary, criterion=name)
        return threshold_cmp(value, boundary)


def index_rows(design, rows, units):
    settings = defaultdict(dict)
    ids = set(design["descriptive_model_ids"])
    phases = set(design["prospective_phases_turns"])
    for r in rows:
        m, dt, w, phase = r["model"], int(r["dt_ms"]), int(r["wavelength"]), float(r["phase_turns"])
        if m not in ids or dt not in (20, 10, 5) or w not in (12, 16) or phase not in phases:
            raise ValueError(f"Unexpected C3 coordinate {(m, dt, w, phase)}")
        status = r["run_status"]
        if status == "technical_pending":
            raise ValueError("Retry the interrupted acquisition before final scoring")
        if status not in TERMINAL or int(str(r["attempt_count"])) < 1:
            raise ValueError(f"Invalid attempt metadata for {(m, dt, w, phase)}")
        verify_scored_unit(r, units, "completed" if status == "ok" else "deterministic_failure", status)
        kind = r["kind"]
        if kind == "calibration" and r.get("peak_hz") not in (None, ""):
            hz = float(r["peak_hz"])
            if hz not in GRID or not 0 < hz <= 12:
                raise ValueError(f"Invalid calibration peak_hz {hz} at {(m, dt, w, phase)}")
        key = (kind, phase)
        if kind == "contrast":
            ratio, gain = float(r["relative_carrier"]), float(r["gain"])
            if ratio not in design["relative_carriers"] or gain not in design["gains"]:
                raise ValueError(f"Unexpected contrast carrier or gain: {(ratio, gain)}")
            key += (ratio, gain)
        elif kind == "gap":
            k, level = int(r["gap_frames"]), r["level"]
            if k not in design["registered_gap_frames"] or level not in LEVELS:
                raise ValueError(f"Unexpected gap or background: {(k, level)}")
            key += (k, level)
        elif kind not in {"no_gap", "calibration"}:
            raise ValueError(f"Unknown C3 row kind: {kind}")
        setting = settings[m, dt, w]
        if key in setting:
            raise ValueError(f"Duplicate C3 condition {(m, dt, w, key)}")
        setting[key] = r
    return settings


def value(setting, key):
    row = setting.get(key)
    if row is None:
        return None, f"missing_trial {key}"
    if row["run_status"] != "ok":
        return None, f"{row['run_status']} {key}"
    if row.get("D") in ("", None):
        return None, f"missing_readout {key}"
    d = float(row["D"])
    if not math.isfinite(d):
        return None, f"nonfinite {key}"
    return d, None


def index_controls(design, rows, units):
    """Index native or effective opponent data, retaining genuine whole-step failures."""
    settings = defaultdict(dict)
    exclusion_sources = {}
    exclusions = {}
    phases = design["prospective_phases_turns"]
    for r in rows:
        if r["readout"] != "opponent":
            continue
        m, dt, w = r["model"], int(r["dt_ms"]), int(r["wavelength"])
        f, phase = float(r["frequency_hz"]), float(r["phase_turns"])
        if (m not in design["descriptive_model_ids"] or dt not in (20, 10, 5) or w not in (12, 16)
                or f not in GRID or phase not in phases):
            raise ValueError(f"Unexpected calibration coordinate {(m, dt, w, f, phase)}")
        key = (f, phase)
        setting = settings[m, dt, w]
        if key in setting:
            raise ValueError(f"Duplicate calibration coordinate {(m, dt, w, f, phase)}")
        status, reason = r.get("acquisition_status", "complete"), r.get("failure_reason")
        if status not in {"complete", "blocked", "deterministic_failure"}:
            raise ValueError(f"Unresolved or invalid calibration status {status!r}")
        # Only a native numerical screen can terminate an unmodulated frequency run.
        # Orientation and control-strength decisions are downstream of those runs.
        if status != "complete" and reason not in {"nonfinite", "unstable"}:
            raise ValueError(f"Invalid native calibration failure reason {reason!r}")
        if status == "complete" and reason:
            raise ValueError("Completed calibration carries a failure reason")
        if units is not None:
            if "native_unit_id" in r:
                raise ValueError("Supply native calibration exports with --audit-report")
            verify_scored_unit(r, units, "completed" if status == "complete" else status, reason)
        excluded_by = r.get("calibration_excluded_by")
        if excluded_by:
            step = (m, dt)
            if exclusions.setdefault(step, excluded_by) != excluded_by:
                raise ValueError(f"Inconsistent calibration exclusion source at {step}")
            native_id = r.get("unit_id") or r.get("native_unit_id")
            if native_id == excluded_by and status == "deterministic_failure":
                if exclusion_sources.setdefault((m, dt, excluded_by), reason) != reason:
                    raise ValueError(f"Inconsistent failure reason for {excluded_by}")
        elif status == "blocked":
            raise ValueError("Blocked calibration has no identified failure source")
        setting[key] = r
    for (m, dt), uid in exclusions.items():
        if (m, dt, uid) not in exclusion_sources:
            raise ValueError(f"Missing originating failed calibration {uid}")
    return settings, {(m, dt): exclusion_sources[m, dt, uid] for (m, dt), uid in exclusions.items()}


def calibration(setting, controls, step_failure, phases, margins):
    """Reconstruct the frozen anchor, then cross-check its copies in probe observations."""
    anchors = {ph: setting["calibration", ph] for ph in phases if ("calibration", ph) in setting}
    if not controls:
        return None, "missing_calibration_curve"
    failure = step_failure
    raw = {}
    for (f, ph), r in controls.items():
        if r.get("acquisition_status", "complete") == "deterministic_failure":
            failure = failure or r["failure_reason"]
        elif r.get("acquisition_status", "complete") == "complete" and r.get("D") not in (None, ""):
            d = float(r["D"])
            if not math.isfinite(d):
                failure = failure or "nonfinite"
            raw[f, ph] = d

    anchor = None
    if not failure:
        if len(raw) != len(GRID) * len(phases):
            return None, "missing_calibration_curve"
        result = curve({f: [raw[f, ph] for ph in phases] for f in GRID})
        if result["orientation"]:
            anchor = (result["orientation"], result["peak"], result["frequency"])
        else:
            failure = "unscorable_orientation"
    for ph, row in anchors.items():
        status = row["run_status"]
        if status != (failure or "ok"):
            raise ValueError(f"Calibration status {status!r} disagrees with reconstructed curve ({failure or 'ok'})")
        if failure:
            if any(row.get(k) not in ("", None) for k in ("orientation", "positive_peak", "peak_hz")):
                raise ValueError("Failed calibration carries scorable anchor metadata")
            continue
        sign, peak, hz = anchor
        for field, expected in (("orientation", sign), ("positive_peak", peak), ("peak_hz", hz)):
            if row.get(field) not in (None, "") and float(row[field]) != expected:
                raise ValueError(f"Calibration {field} disagrees with reconstructed curve")
        if row.get("D") in (None, ""):
            return None, "missing_readout calibration"
        if float(row["D"]) != raw[2., ph]:
            raise ValueError("Calibration anchor D disagrees with the native 2-Hz readout")
        margins.compare(sign * raw[2., ph] / peak, 0, "peak_units", f"2Hz_orientation {ph}")
    if not anchors or (not failure and len(anchors) != len(phases)):
        return None, "missing_trial calibration"
    return anchor, failure


def decision(passed):
    return {"status": "pass" if passed else "fail"}


def unavailable(reasons):
    return {"status": "unavailable", "reasons": reasons}


def contrast(design, setting, anchor, predictions, margins):
    sign, peak, hz = anchor
    phases = design["prospective_phases_turns"]
    limits = design["approximate_linearity_endpoint"]
    lower, upper = limits["inclusive_exponent_bounds"]
    carriers, unavailable_reasons = [], []
    for ratio in design["relative_carriers"]:
        groups, reasons = [], []
        physical = ratio * hz
        out = {"relative_carrier": ratio, "carrier_hz": physical}
        if physical > 12:
            reasons.append(f"outside_primary_band {physical}Hz")
        blocked_phases = set()
        fit_ok = True
        missing = []
        for gain in design["gains"]:
            phase_responses = []
            for phase in phases:
                k = ("contrast", phase, ratio, gain)
                d, error = value(setting, k)
                if error:
                    if error.startswith(("missing_trial", "missing_readout")):
                        missing.append((phase, error))
                    else:
                        reasons.append(error)
                        if gain == CONTROL_GAIN:
                            blocked_phases.add(phase)
                    fit_ok = False
                    continue
                y = sign * d
                scaled = y / peak
                if margins.compare(scaled, 0, "peak_units", f"contrast positivity {k}") <= 0:
                    reasons.append(f"nonpositive_oriented_contrast {k}")
                    fit_ok = False
                if gain == CONTROL_GAIN and margins.compare(scaled, .10, "peak_units", f"contrast reference {k}") < 0:
                    reasons.append(f"weak_control {k}")
                    blocked_phases.add(phase)
                phase_responses.append(d)
            groups.append({"gain": gain, "D_phase": phase_responses})
        # Count no synthetic attempts for unpresented rows gated by a failed prerequisite.
        # Other scheduled phases, including diagnostic carrier series, retain their own audit.
        for phase, error in missing:
            if phase not in blocked_phases:
                reasons.append(error)
        # Slopes from complete positive series are retained even for diagnostic carriers/weak controls.
        if fit_ok:
            beta = slope(groups, sign, peak)
            pred = predictions[ratio]
            residual = beta - pred
            limit = limits["point_forecast_absolute_tolerance"]
            sub = margins.compare(beta, 1.5, "exponent", f"subquadratic {ratio}")
            lo = margins.compare(beta, lower, "exponent", f"near-linear lower {ratio}")
            hi = margins.compare(beta, upper, "exponent", f"near-linear upper {ratio}")
            acc = margins.compare(abs(residual), limit, "exponent", f"point accuracy {ratio}")
            out.update(slope=beta, forecast=pred, residual=residual, subquadratic=sub < 0,
                       approximately_linear=lo >= 0 and hi <= 0, point_accuracy=acc <= 0)
        out["unavailable_reasons"] = reasons
        unavailable_reasons.extend(reasons)
        carriers.append(out)
    result = {e: unavailable(unavailable_reasons) if unavailable_reasons else
              decision(all(c[e] for c in carriers)) for e in ENDPOINTS[:3]}
    return result, carriers


def gap(design, setting, anchor, forecasts, margins):
    sign, peak, _ = anchor
    primary = design["primary_gap_frames"]
    diagnostics, reasons, checks = [], [], []
    for index, phase in enumerate(design["prospective_phases_turns"]):
        control, anchor_error = value(setting, ("no_gap", phase))
        if not anchor_error and margins.compare(sign * control / peak, .10, "peak_units", f"no-gap {phase}") < 0:
            anchor_error = f"weak_no_gap_control {phase}"
        if anchor_error:
            reasons.append(anchor_error)
        for gap_frames in design["registered_gap_frames"]:
            ratios = {}
            for level in LEVELS:
                k = ("gap", phase, gap_frames, level)
                d, error = value(setting, k)
                row = dict(phase_turns=phase, gap_frames=gap_frames, level=level, raw_D=d, raw_no_gap_D=control)
                if d is not None:
                    row["oriented_D_over_peak"] = sign * d / peak
                if error or anchor_error:
                    row["unavailable_reason"] = anchor_error or error
                    if error and not anchor_error and gap_frames == primary:
                        reasons.append(error)
                else:
                    ratio = d / control
                    pred = forecasts[gap_frames, level][index]
                    row.update(ratio=ratio, predicted_ratio=pred, ratio_residual=ratio - pred)
                    ratios[level] = ratio
                diagnostics.append(row)
            if gap_frames == primary and len(ratios) == len(LEVELS):
                gray = ratios["gray"]
                checks.append(margins.compare(gray, -.1, "no_gap_units", f"gray {phase}") < 0)
                for level in ("dark", "light"):
                    checks.append(margins.compare(ratios[level], -.1, "no_gap_units", f"{level} {phase}") > 0)
                    checks.append(margins.compare(ratios[level] - gray, .05, "no_gap_units",
                                                  f"{level}-gray {phase}") >= 0)
    return unavailable(reasons) if reasons else decision(all(checks)), diagnostics


def summarize(statuses):
    counts = Counter(statuses)
    n, s, u = sum(counts.values()), counts["pass"], counts["unavailable"]
    if not n or set(counts) - {"pass", "fail", "unavailable"}:
        raise ValueError("Invalid endpoint counts")
    low, high = wilson(s, n), wilson(s + u, n)
    return dict(total=n, successes=s, failures=counts["fail"], unavailable=u, eligible=n-u,
                possible_successes=[s, s+u], wilson_at_observed=low, wilson_at_possible=high,
                majority="majority" if 2*s > n else "not_majority" if 2*(s+u) <= n else "unresolved",
                wilson_conclusion="majority" if low[0] > .5 else "minority" if high[1] < .5 else "unresolved")


def pair(a, b):
    if "unavailable" in (a, b):
        return "unscorable"
    return {("pass", "pass"): "both", ("pass", "fail"): "20_only", ("fail", "pass"): "5_only",
            ("fail", "fail"): "neither"}[a, b]


def score(design, rows, controls, *, audit_reports=None):
    units = index_final_reports(audit_reports) if audit_reports is not None else None
    indexed = index_rows(design, rows, units)
    curves, step_failures = index_controls(design, controls, units)
    cp, gp = defaultdict(dict), defaultdict(dict)
    for r in design["contrast_forecasts"]:
        cp[r["dt_ms"], r["wavelength"]][r["relative_frequency"]] = r["predicted_full_range_exponent"]
    for r in design["gap_forecasts"]:
        gp[r["dt_ms"], r["wavelength"]][r["gap_frames"], r["level"]] = r["predicted_gap_to_no_gap_by_phase"]
    members = design["descriptive_model_ids"]
    held = design["independent_model_ids"]
    models, statuses, patterns = {}, defaultdict(dict), defaultdict(dict)
    setting_reports = []
    phases = design["prospective_phases_turns"]
    for m in members:
        model = {"settings": {}, "pairs": {}}
        for dt, w in sorted(cp):
            setting = indexed.get((m, dt, w), {})
            margins = Margins()
            anchor, error = calibration(setting, curves.get((m, dt, w)), step_failures.get((m, dt)), phases, margins)
            record = {"dt_ms": dt, "wavelength": w, "input_rows": len(setting),
                      "attempt_count": sum(int(r["attempt_count"]) for r in setting.values())}
            if error:
                record["incomplete"] = error.startswith("missing_")
                outcomes = {e: unavailable([error]) for e in ENDPOINTS}
            else:
                outcomes, record["contrast_carriers"] = contrast(design, setting, anchor, cp[dt, w], margins)
                outcomes["gray_gap_80ms"], record["gap_phases"] = gap(design, setting, anchor, gp[dt, w], margins)
                record.update(orientation=anchor[0], positive_peak=anchor[1], peak_hz=anchor[2])
                errors = [reason for carrier in record["contrast_carriers"]
                          for reason in carrier["unavailable_reasons"]]
                errors.extend(r.get("unavailable_reason", "") for r in record["gap_phases"])
                record["incomplete"] = any(r.startswith(("missing_trial", "missing_readout")) for r in errors)
            record.update(endpoints=outcomes, closest_thresholds=margins.nearest)
            model["settings"][f"{dt}ms_w{w}"] = record
            for e in ENDPOINTS:
                statuses[dt, w, e][m] = outcomes[e]["status"]
        for w in (12, 16):
            member_pairs = {}
            for e in design["paired_endpoints"]:
                p = pair(statuses[20, w, e][m], statuses[5, w, e][m])
                member_pairs[e] = p
                patterns[w, e][m] = p
            model["pairs"][str(w)] = member_pairs
        models[m] = model
    incomplete = [dict(model=m, dt_ms=r["dt_ms"], wavelength=r["wavelength"])
                  for m in held for r in models[m]["settings"].values() if r["incomplete"]]
    for dt, w in sorted(cp):
        aggregates = {}
        for e in ENDPOINTS:
            by_model = statuses[dt, w, e]
            aggregates[e] = {"independent": summarize([by_model[m] for m in held]),
                             "all_descriptive": dict(Counter(by_model.values()))}
            if incomplete:
                aggregates[e]["independent"].update(majority=None, wilson_conclusion=None)
        overlap = {e: [m for m in held if statuses[dt, w, e][m] == statuses[dt, w, "gray_gap_80ms"][m] == "pass"]
                   for e in ENDPOINTS[:3]}
        setting_reports.append(dict(dt_ms=dt, wavelength=w, endpoints=aggregates, overlap_with_gap=overlap))
    pairs = []
    for (w, e), by_model in sorted(patterns.items()):
        counts = Counter(by_model[m] for m in held)
        categories = {k: counts[k] for k in design["paired_clock_outcomes"]}
        intervals = {k: wilson(v, len(held)) for k, v in categories.items()}
        pairs.append(dict(wavelength=w, endpoint=e, counts=categories, wilson_observed=intervals,
                          same_members_passing_both=[m for m in held if by_model[m] == "both"],
                          paired_eligible=len(held)-counts["unscorable"]))
    return dict(dead_zone=EPS, final=not incomplete, incomplete_settings=incomplete,
                settings=setting_reports, paired=pairs, models=models)


def csv_rows(paths, required):
    for path in paths:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            missing = required.difference(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path}: missing columns {sorted(missing)}")
            yield from reader


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--observations", type=Path, nargs="+", required=True)
    cli.add_argument("--controls", type=Path, nargs="+", required=True)
    cli.add_argument("--audit-report", type=Path, action="append")
    cli.add_argument("--forecasts", type=Path, default=FORECASTS)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    rows = csv_rows(args.observations, {"model", "dt_ms", "wavelength", "kind", "phase_turns",
                                        "relative_carrier", "gain", "gap_frames", "level", "D",
                                        "run_status", "attempt_count"})
    controls = csv_rows(args.controls, {"model", "dt_ms", "wavelength", "frequency_hz", "phase_turns",
                                        "readout", "D"})
    result = score(json.loads(args.forecasts.read_text()), rows, controls,
                   audit_reports=read_audit_reports(args.audit_report))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
