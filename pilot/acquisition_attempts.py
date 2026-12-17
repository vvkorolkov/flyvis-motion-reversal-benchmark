"""Audit prospective acquisition before final C2/C3 scoring; reads JSON, never runs FlyVis.

Plan: list of {unit_id, input_sha256}. Journal: chronological list of events
{unit_id, input_sha256, attempt, event, utc}, with reason on every failure.
Each attempt starts with 'started' and ends in 'completed', 'deterministic_failure'
or 'technical_failure'. A blocked unit has one 'blocked' event, attempt 0,
prerequisite (unit ID) and reason. This records a dependency without a presentation.
"""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from endpoint_thresholds import TERMINAL_REASONS


def audit(plan, events):
    records = {}
    last_time = {}
    for unit in plan:
        key, digest = unit["unit_id"], unit["input_sha256"]
        if not key or key in records or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid planned acquisition unit or digest")
        records[key] = dict(unit_id=key, input_sha256=digest, attempt_count=0, status="pending")
    if not records:
        raise ValueError("Empty acquisition plan")
    for event in events:
        key = event["unit_id"]
        record = records.get(key)
        if record is None or record["input_sha256"] != event["input_sha256"]:
            raise ValueError(f"{key}: unplanned unit or changed input digest")
        instant = datetime.fromisoformat(event["utc"].replace("Z", "+00:00"))
        if instant.utcoffset() != timezone.utc.utcoffset(None) or (key in last_time and instant < last_time[key]):
            raise ValueError(f"{key}: timestamps must be chronological UTC")
        last_time[key] = instant
        number, state, previous = event["attempt"], event["event"], record["status"]
        if type(number) is not int:
            raise ValueError(f"{key}: attempt must be an integer")
        if state == "started":
            if previous not in ("pending", "technical_failure") or number != record["attempt_count"] + 1:
                raise ValueError(f"{key}: invalid retry or start")
            record.update(attempt_count=number, status="started")
        elif state == "blocked":
            dependency = records.get(event.get("prerequisite"))
            if (previous != "pending" or number != 0 or not event.get("reason") or
                    dependency is None or dependency["status"] not in ("deterministic_failure", "blocked") or
                    instant < last_time[dependency["unit_id"]] or event["reason"] != dependency["reason"]):
                raise ValueError(f"{key}: blocked requires an earlier terminal prerequisite")
            record.update(status=state, prerequisite=dependency["unit_id"], reason=event["reason"])
        elif state in ("completed", "deterministic_failure", "technical_failure"):
            if previous != "started" or number != record["attempt_count"]:
                raise ValueError(f"{key}: outcome requires its open attempt")
            if state != "completed" and not event.get("reason"):
                raise ValueError(f"{key}: a failure requires a reason")
            record["status"] = state
            if state == "deterministic_failure":
                if event["reason"] not in TERMINAL_REASONS:
                    raise ValueError(f"{key}: unknown terminal failure reason {event['reason']!r}")
                record["reason"] = event["reason"]
        else:
            raise ValueError(f"{key}: unknown event {state}")
    unresolved = [key for key, r in records.items() if r["status"] in ("pending", "started", "technical_failure")]
    return dict(final=not unresolved, unresolved=unresolved, units=list(records.values()))


def index_final_reports(reports):
    """Index the terminal records of one audit report or disjoint per-model reports."""
    if reports is None:
        return None
    if isinstance(reports, dict):
        reports = [reports]
    if not reports:
        raise ValueError("Expected a final acquisition audit report")
    units = {}
    for report in reports:
        if report.get("final") is not True or report.get("unresolved") != [] or not report.get("units"):
            raise ValueError("Acquisition audit report must be final with no unresolved units")
        for record in report["units"]:
            key, status = record.get("unit_id"), record.get("status")
            count = record.get("attempt_count")
            if not isinstance(key, str) or not key or key in units:
                raise ValueError(f"Missing or duplicate audit unit_id {key!r}")
            if status not in {"completed", "blocked", "deterministic_failure"}:
                raise ValueError(f"{key}: nonterminal audit status {status!r}")
            if type(count) is not int or count < 0 or (count == 0) != (status == "blocked"):
                raise ValueError(f"{key}: invalid audit attempt_count for {status}")
            if status != "completed" and record.get("reason") not in TERMINAL_REASONS:
                raise ValueError(f"{key}: unknown terminal audit reason")
            units[key] = record
    # A valid journal blocks a unit only after its prerequisite failed. Follow the
    # references also when independently supplied JSON claims to be a final audit.
    resolved = {key for key, record in units.items() if record["status"] != "blocked"}
    for key in units:
        chain = set()
        while key not in resolved:
            record = units[key]
            dependency = record.get("prerequisite")
            if (key in chain or dependency not in units or
                    units[dependency]["status"] not in {"blocked", "deterministic_failure"} or
                    units[dependency]["reason"] != record["reason"]):
                raise ValueError(f"{key}: invalid blocked audit prerequisite")
            chain.add(key)
            key = dependency
        resolved.update(chain)
    return units


def read_audit_reports(paths):
    """Read repeatable --audit-report arguments; omission preserves standalone scoring."""
    return [json.loads(path.read_text()) for path in paths] if paths else None


def verify_scored_unit(row, units, status, reason=None):
    """Match one observation to its acquisition. A presentation may supply many rows."""
    if units is None:
        return
    key = row.get("unit_id")
    if key not in units:
        raise ValueError(f"Unknown or missing audit unit_id {key!r}")
    # Official acquisition IDs begin with the three-digit network identifier.
    model_prefix, slash, _ = key.partition("/")
    if slash and re.fullmatch(r"[0-9]{3}", model_prefix) and model_prefix != row["model"]:
        raise ValueError(f"{key}: audit unit_id belongs to a different model")
    record = units[key]
    if status != record["status"]:
        raise ValueError(f"{key}: acquisition status disagrees with audit")
    if str(row.get("attempt_count")) != str(record["attempt_count"]):
        raise ValueError(f"{key}: attempt_count disagrees with audit")
    if status != "completed" and reason != record["reason"]:
        raise ValueError(f"{key}: acquisition failure reason disagrees with audit")
    if status == "blocked" and row.get("prerequisite") != record["prerequisite"]:
        raise ValueError(f"{key}: acquisition prerequisite disagrees with audit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("plan", "journal", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    report = audit(json.loads(args.plan.read_text()), json.loads(args.journal.read_text()))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["final"]:
        parser.exit(1, "Incomplete acquisition. Resolve technical failures before final scoring.\n")


if __name__ == "__main__":
    main()
