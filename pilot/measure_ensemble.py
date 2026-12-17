"""Prospective FlyVis acquisition. The separate replay entry point uses checkpoint 000 only.

Use one output directory per model. Starting or resuming an ensemble acquisition
requires the already committed receipt, its service date and the final protocol
commit. See --help and the registered protocol. Outputs include the raw direction
means, calibration, frozen conditional forecasts, C2 and C3 scorer tables, the
attempt journal and its audit. A technical interruption leaves resumable work.
In acquisition.sqlite3, units.specification fixes each movie, and units.result is
JSON containing presentations[].means[readout] in phase-major right/left order,
per-lane stability evidence, and attempt_count. Each started event records the CPU
host, lane-batch and time-chunk sizes, thread count and Git revision for that attempt. The order of episodes in each C2
unit is candidate, matched mean, matched RMS. See journal.json for attempt UTCs.
"""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import math
import os
import platform
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from functools import wraps

import numpy as np

from acquisition_attempts import audit
from preregister_predictions import curve, output_rows, csv_bytes
from probe_contrast import frames as contrast_frames


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
C1 = "0df0f72e65f1794d976c550d2e5c147c16779585"
DARK_LEVELS = {"dark": 0., "gray": .5, "light": 1.}
DESIGN = HERE / "predictions/design.json"
PROBES = HERE / "predictions/probe-forecasts.json"


def drifting_movie(columns, wavelength, frequency_hz, gain, scored_frames, phases, adapt_frames=136):
    """Positive contrast gain extends cyclically backwards through adaptation."""
    n = np.arange(-adapt_frames, scored_frames)
    envelope = np.atleast_1d(gain)[n % np.size(gain)]
    space = np.asarray(columns)[None, :] / wavelength
    turns = frequency_hz * n[:, None] / 50
    return np.asarray([.5 + .37 * envelope[:, None] * np.cos(2 * np.pi * (space - direction * (turns + phase)))
                       for phase in phases for direction in (1, -1)], dtype=np.float32)


def quarter_movie(columns, wavelength, gap_frames, level, scored_frames, phases, adapt_frames=136):
    n = np.arange(-adapt_frames, scored_frames)
    cycle = 2 + gap_frames
    visible = n % cycle < 2
    turns = ((n // cycle) / 4)[:, None]
    space = np.asarray(columns)[None, :] / wavelength
    uniform = np.where(visible, .5, level)[:, None]
    return np.asarray([uniform + .37 * visible[:, None] * np.cos(2 * np.pi * (space - direction * (turns + phase)))
                       for phase in phases for direction in (1, -1)], dtype=np.float32)


def measure_lanes(engine, movie, dt_ms, *, adapt_frames=136, lane_batch_size=8):
    """Present each independent lane exactly once, retaining its complete time series."""
    if type(lane_batch_size) is not int or not 1 <= lane_batch_size <= 8:
        raise ValueError("lane_batch_size must be an integer from 1 through 8")
    if len(movie) <= lane_batch_size:
        return engine.measure(movie, dt_ms, adapt_frames=adapt_frames)
    means, stability, errors = {}, [], {}
    scored_updates = None
    for start in range(0, len(movie), lane_batch_size):
        lanes = movie[start:start + lane_batch_size]
        part = engine.measure(lanes, dt_ms, adapt_frames=adapt_frames)
        if scored_updates is None:
            scored_updates = part["scored_updates"]
            means = {key: [] for key in part["means"]}
        if part["scored_updates"] != scored_updates or means.keys() != part["means"].keys():
            raise ValueError("Inconsistent readouts or scoring window across independent batches")
        for key, values in part["means"].items():
            means[key].extend(values)
        stability.extend(part["stability"])
        errors.update(part["readout_errors"])
    # Structural failure of a decoder excludes that channel for the full presentation.
    for key in errors:
        means[key] = [None] * len(movie)
    return dict(means=means, stability=stability, readout_errors=errors, scored_updates=scored_updates)


def run_provenance(model, engine, registration, identity, phase_order, lane_batch_size):
    """Partition immutable scientific inputs from resource choices on the current worker."""
    engine = engine.copy()
    registration = registration.copy()
    execution = dict(cpu_host=platform.node(), cpu_architecture=platform.machine(),
                     cpu_platform=platform.platform(), threads=engine.pop("threads"),
                     chunk_frames=engine.pop("chunk_frames"), lane_batch_size=lane_batch_size,
                     acquisition_commit=registration.pop("acquisition_commit"))
    science = dict(model=model, engine=engine, registration=registration,
                   acquisition_sha256=identity["sha256"], source_sha256=identity["files"],
                   display_hz=50, gray_seconds=1., adaptation_frames=136,
                   phase_order=phase_order, direction_order=[1, -1])
    return science, execution


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            pending.unlink(missing_ok=True)
            raise
    try:
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def write_csv(path, records):
    fields = list(dict.fromkeys(k for row in records for k in row))
    if not fields:
        raise ValueError(f"No rows for {path.name}")
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    atomic_write(path, out.getvalue().encode())


def git(*args):
    return subprocess.check_output(["git", "-c", "core.fsmonitor=false", *args], cwd=REPO)


def driver_identity(root=HERE):
    """Digest UTF-8 compact, key-sorted JSON mapping relative names to SHA-256."""
    names = ("measure_ensemble.py", "ensemble_engine.py", "prospective_readouts.py",
             "preregister_predictions.py", "acquisition_attempts.py", "eligibility.py",
             "endpoint_thresholds.py", "probe_contrast.py", "c2_endpoint.py", "c3_endpoint.py",
             "amendment_receipt.py", "preregister_probes.py",
             "predictions/design.json", "predictions/probe-forecasts.json")
    files = {name: sha((root/name).read_bytes()) for name in names}
    return dict(sha256=sha(canonical(files)), files=files)


def require_attested_driver(status, identity):
    expected = f"N1 acquisition SHA-256: {identity['sha256']}"
    if expected not in status.splitlines():
        raise ValueError("The acquisition implementation is not the version attested in committed REVISION-STATUS.md")


def freeze_gate(amendment, receipt_url, receipt_utc, identity):
    """Author-verified URL/date, recorded in a committed receipt before acquisition."""
    from urllib.parse import urlsplit
    from amendment_receipt import is_final_amendment
    url = urlsplit(receipt_url)
    when = datetime.fromisoformat(receipt_utc.replace("Z", "+00:00"))
    if (url.scheme != "https" or not url.hostname or when.utcoffset() != timezone.utc.utcoffset(None)
            or when >= datetime.now(timezone.utc)):
        raise ValueError("A prior public HTTPS receipt and service-issued UTC date are required")
    if len(amendment) != 40 or any(c not in "0123456789abcdef" for c in amendment):
        raise ValueError("Use the full registered protocol commit SHA")
    if not is_final_amendment(amendment):
        raise ValueError("The registered SHA must be the final protocol amendment")
    git("merge-base", "--is-ancestor", amendment, "HEAD")
    status = git("show", "HEAD:REVISION-STATUS.md").decode()
    require_attested_driver(status, identity)
    if any(field not in status for field in (amendment, receipt_url, receipt_utc)):
        raise ValueError("The verified amendment hash, public URL and service date must be in committed REVISION-STATUS.md")
    tracked = ("protocol.md", "predictions/design.json", "predictions/probe-forecasts.json",
               "predictions/reference_predictions.csv.gz", "c2_endpoint.py", "c3_endpoint.py",
               "eligibility.py", "acquisition_attempts.py", "endpoint_thresholds.py", "prospective_readouts.py",
               "preregister_predictions.py", "preregister_probes.py")
    for relative in tracked:
        if (HERE / relative).read_bytes() != git("show", f"{amendment}:pilot/{relative}"):
            raise ValueError(f"Working {relative} differs from the registered protocol revision")
    return dict(original_commit=C1, protocol_commit=amendment, acquisition_commit=git("rev-parse", "HEAD").decode().strip(),
                public_receipt_url=receipt_url, public_receipt_utc=receipt_utc)


class Ledger:
    """Per-model SQLite transactions keep the terminal outcome and its event inseparable."""
    def __init__(self, folder, provenance, execution):
        self.execution = execution.copy()
        self.folder = folder
        self.db = sqlite3.connect(folder / "acquisition.sqlite3")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS units (unit_id TEXT PRIMARY KEY, input_sha256 TEXT NOT NULL,
                specification TEXT NOT NULL, attempt INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'pending',
                result TEXT);
            CREATE TABLE IF NOT EXISTS events (event_id INTEGER PRIMARY KEY, body TEXT NOT NULL);
        """)
        self.stamp = sha(canonical(provenance))
        self.model = provenance["model"]
        with self.db:
            self.pin("inputs", provenance)
            prior = self.db.execute("SELECT value FROM meta WHERE key='start_utc'").fetchone()
            self.start_utc = json.loads(prior[0]) if prior else utc()
            self.pin("start_utc", self.start_utc)
            # Only called under the exclusive per-model process lock.
            for unit_id, digest, attempt in self.db.execute(
                    "SELECT unit_id,input_sha256,attempt FROM units WHERE status='started'").fetchall():
                self.event(unit_id, digest, attempt, "technical_failure", reason="interrupted_process")
        self.provenance = dict(provenance, run_start_utc=self.start_utc)
        atomic_write(folder / "metadata.json", canonical(self.provenance))

    def pin(self, key, value):
        data = canonical(value).decode()
        old = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        if old is not None and old[0] != data:
            raise ValueError(f"Frozen {key} mismatch; refusing to resume")
        self.db.execute("INSERT OR IGNORE INTO meta VALUES (?,?)", (key, data))

    def event(self, unit, digest, number, status, **extra):
        event = dict(unit_id=unit, input_sha256=digest, attempt=number, event=status, utc=utc(), **extra)
        self.db.execute("INSERT INTO events(body) VALUES (?)", (canonical(event).decode(),))
        self.db.execute("UPDATE units SET status=?,attempt=? WHERE unit_id=?", (status, number, unit))

    def measure(self, label, specification, acquire, blocked_by=None):
        unit = self.model + "/" + label
        payload = canonical(specification).decode()
        digest = sha(canonical([self.stamp, specification]))
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO units(unit_id,input_sha256,specification) VALUES (?,?,?)",
                            (unit, digest, payload))
            old, count, status, completed = self.db.execute(
                "SELECT input_sha256,attempt,status,result FROM units WHERE unit_id=?", (unit,)).fetchone()
            if digest != old:
                raise ValueError(f"Changed inputs for {unit}")
            if completed is not None:
                return json.loads(completed)
            if blocked_by:
                if count != 0 or blocked_by["status"] not in {"deterministic_failure", "blocked"}:
                    raise ValueError("Unjustified blocked unit")
                result = dict(unit_id=unit, attempt_count=0, status="blocked",
                              prerequisite=blocked_by["unit_id"], reason=blocked_by["reason"])
                self.event(unit, digest, 0, "blocked", prerequisite=result["prerequisite"], reason=result["reason"])
                self.db.execute("UPDATE units SET result=? WHERE unit_id=?", (canonical(result).decode(), unit))
                return result
            if status not in {"pending", "technical_failure"}:
                raise ValueError(f"Illegal attempt state {status}")
            number = count + 1
            self.event(unit, digest, number, "started", execution=self.execution)
        try:
            data, reason = acquire()
            status = "deterministic_failure" if reason else "completed"
            result = dict(unit_id=unit, attempt_count=number, status=status, reason=reason, **data)
            saved = canonical(result).decode()
            with self.db:
                self.event(unit, digest, number, status, **({"reason": reason} if reason else {}))
                self.db.execute("UPDATE units SET result=? WHERE unit_id=?", (saved, unit))
            return result
        except BaseException as exc:
            # If the process is killed or the failure cannot be journalled, the
            # next lock holder recovers its durable 'started' event above.
            with self.db:
                self.event(unit, digest, number, "technical_failure", reason=f"{type(exc).__name__}: {exc}")
            raise

    def manifest_entry(self, unit_id):
        row = self.db.execute("SELECT specification,result FROM units WHERE unit_id=?", (unit_id,)).fetchone()
        if row is None or row[1] is None:
            raise ValueError(f"No terminal result for {unit_id}")
        return json.loads(row[0]), json.loads(row[1])

    def export(self):
        plan = [dict(unit_id=i, input_sha256=h) for i,h in self.db.execute(
            "SELECT unit_id,input_sha256 FROM units ORDER BY rowid")]
        journal = [json.loads(s) for s, in self.db.execute("SELECT body FROM events ORDER BY event_id")]
        checked = audit(plan, journal)
        for name, value in (("plan",plan), ("journal",journal), ("audited-units",checked)):
            atomic_write(self.folder / (name + ".json"), canonical(value))
        return checked


def difference(result, readout, phase_ix):
    if not result or result.get("means") is None:
        return None
    pair = result["means"].get(readout, [])[2*phase_ix:2*phase_ix+2]
    if len(pair) != 2 or any(value is None for value in pair):
        return None
    return (pair[0] - pair[1]) / 2


def reason_for(result, lane_count, readouts):
    if (len(result["stability"]) != lane_count or set(result["means"]) != set(readouts)
            or any(len(values) != lane_count for values in result["means"].values())):
        raise ValueError("Incomplete native readout or lane output from acquisition backend")
    kinds = [lane["reason"] for lane in result["stability"] if not lane["stable"]]
    # Native nonfinite means have already been encoded as None by the backend.
    if "nonfinite" in kinds or any(v is None for v in result["means"]["opponent"]):
        return "nonfinite"
    return "unstable" if kinds else None


def stage_task(function):
    """A registered outstanding stage remains pending while adaptive units are expanded."""
    @wraps(function)
    def run(self):
        outputs = (("conditional.csv", "conditional-freeze.json", "opponent.csv", "all-c2-readouts.csv", "controls-20ms.csv")
                   if function.__name__ == "c2" else
                   ("probes.csv", "controls-5ms.csv", "controls-10ms.csv", "controls-20ms.csv"))
        outputs += tuple(name.replace("controls-","native-calibration-") for name in outputs if name.startswith("controls-"))
        def with_checksums():
            function(self)
            return {"outputs_sha256":{name:sha((self.log.folder/name).read_bytes()) for name in outputs}}, None
        result = self.log.measure("stage/" + function.__name__, {"stage":function.__name__}, with_checksums)
        for name,digest in result["outputs_sha256"].items():
            if sha((self.log.folder/name).read_bytes()) != digest:
                raise ValueError(f"Completed {function.__name__} output changed: {name}")
        return result
    return run


class Acquisition:
    def __init__(self, engine, ledger, design, probes):
        self.engine = engine
        self.log = ledger
        self.design = design
        self.probes = probes
        self.phases = design["phase_turns"]
        self.readouts = design["readouts"]
        self.waves = design["wavelength_columns"]

    def present(self, label, dt, w, stimuli, blocked_by=None):
        """An acquisition unit holds all phases/mirrors and, for C2, its matched triplet."""
        spec = dict(model=self.log.model, dt_ms=dt, wavelength=w, phases=self.phases, directions=[1,-1],
                    readouts=self.readouts, gray_seconds=1, adaptation_frames=136, stimuli=stimuli)
        def acquire():
            records = []
            failures = []
            for stim in stimuli:
                if "gap_frames" in stim:
                    movie = quarter_movie(self.engine.columns, w, stim["gap_frames"], stim["level"],
                                          stim["scored_frames"], self.phases)
                else:
                    movie = drifting_movie(self.engine.columns, w, stim["frequency_hz"], stim["gain"],
                                           stim["scored_frames"], self.phases)
                result = measure_lanes(self.engine, movie, dt, adapt_frames=136,
                                       lane_batch_size=self.log.execution['lane_batch_size'])
                failure = reason_for(result, len(movie), self.readouts)
                if failure:
                    failures.append(failure)
                records.append(result)
            reason = ("nonfinite" if "nonfinite" in failures else "unstable") if failures else None
            return {"presentations": records}, reason
        return self.log.measure(label, spec, acquire, blocked_by)

    def calibrate(self, dt):
        curves, raw, csvrows, native_rows, gates = {}, {}, [], [], {}
        grid = self.design["calibration_grid_hz"]
        mean_gain = self.design["calibration_gain"]
        window = self.design["calibration_window_frames"]
        global_fault = None
        units = {}
        for w in self.waves:
            for f in grid:
                label = f"cal/{dt}/{w}/{f:g}"
                spec = dict(frequency_hz=f, gain=[mean_gain], scored_frames=window)
                unit = self.present(label, dt, w, [spec], global_fault)
                units[w, f] = unit
                if unit["status"] == "deterministic_failure" and global_fault is None:
                    global_fault = unit
        for w in self.waves:
            for readout in self.readouts:
                tuning = {}
                for f in grid:
                    unit = units[w, f]
                    data = unit.get("presentations", [None])[0]
                    values = [difference(data, readout, j) for j in range(len(self.phases))]
                    raw[w, f, readout] = values
                    if not global_fault and all(v is not None for v in values):
                        tuning[f] = values
                    for j, ph in enumerate(self.phases):
                        val = values[j]
                        coords = dict(model=self.log.model, wavelength=w, dt_ms=dt, readout=readout,
                                      frequency_hz=f, phase_turns=ph)
                        native_rows.append(dict(coords, D=val, unit_id=unit["unit_id"], attempt_count=unit["attempt_count"],
                                                acquisition_status={"completed":"complete","blocked":"blocked",
                                                                    "deterministic_failure":"deterministic_failure"}[unit["status"]],
                                                failure_reason=unit["reason"] or "", prerequisite=unit.get("prerequisite",""),
                                                readout_error=(data or {}).get("readout_errors",{}).get(readout,""),
                                                calibration_excluded_by=global_fault["unit_id"] if global_fault else ""))
                        # Generator input propagates a setting-wide numerical exclusion. Keep these derived
                        # eligibility flags separate from each presentation's actual ledger status.
                        reason = global_fault["reason"] if global_fault else "nonfinite" if val is None else ""
                        csvrows.append(dict(coords, D=val, acquisition_status="deterministic_failure" if reason else "complete",
                                            failure_reason=reason, native_unit_id=unit["unit_id"],
                                            calibration_excluded_by=global_fault["unit_id"] if global_fault else ""))
                if len(tuning) != len(grid):
                    tuning = {f: np.full(len(self.phases), np.nan) for f in grid}
                curves[w, readout] = tuning
            def anchor():
                if global_fault:
                    raise AssertionError("Blocked calibration invoked")
                has_data = all(np.all(np.isfinite(vals)) for vals in curves[w, "opponent"].values())
                if not has_data:
                    return {}, "nonfinite"
                curve_info = curve(curves[w, "opponent"])
                if not curve_info["orientation"]:
                    return {}, "unscorable_orientation"
                return dict(orientation=curve_info["orientation"], peak_hz=curve_info["frequency"],
                            positive_peak=curve_info["peak"]), None
            gates[w] = self.log.measure(f"derived-anchor/{dt}/{w}", {"dt_ms":dt, "wavelength":w,
                                        "prerequisites":[units[w, f]["unit_id"] for f in grid]},
                                        anchor, global_fault)
        write_csv(self.log.folder / f"native-calibration-{dt}ms.csv", native_rows)
        write_csv(self.log.folder / f"controls-{dt}ms.csv", csvrows)
        return curves, raw, units, gates

    @stage_task
    def c2(self):
        dt = self.design["dt_ms"]
        curves, raw, calibration, gates = self.calibrate(dt)
        predictions = list(output_rows(curves, self.design["schedules"], self.log.model, reference=False))
        data = csv_bytes(predictions)
        # Freeze before any modulated presentation, including after resume.
        path = self.log.folder / "conditional.csv"
        if path.exists() and path.read_bytes() != data:
            raise ValueError("Conditional predictions differ from the original freeze")
        if not path.exists():
            atomic_write(path, data)
        stamp = sha(data)
        with self.log.db:
            self.log.pin("conditional_sha256", stamp)
            prior = self.log.db.execute("SELECT value FROM meta WHERE key='conditional_utc'").fetchone()
            self.log.pin("conditional_utc", json.loads(prior[0]) if prior else utc())
        stamp_date = json.loads(self.log.db.execute("SELECT value FROM meta WHERE key='conditional_utc'").fetchone()[0])
        atomic_write(self.log.folder / "conditional-freeze.json", canonical(dict(sha256=stamp, utc=stamp_date)))
        measures, opponent = [], []
        for w in self.waves:
            anchor = gates[w]
            ratios = [(r, None) for r in self.design["relative_carriers"]]
            # Original absolute pilot carriers remain identifiable irrespective of the new tuning peak.
            carriers = ratios + ([("original_slow", 50*math.acos(2/3)/(2*math.pi)),
                                  ("original_fast", 50*math.acos(-1/3)/(2*math.pi))] if w == 12 else [])
            for ratio, original in carriers:
                if original is None:
                    frequency = ratio * anchor["peak_hz"] if anchor["status"] == "completed" else None
                else:
                    frequency = original
                for name,sched in self.design["schedules"].items():
                    if original is not None and sched["family"] != "deposited":
                        continue
                    gains = [sched["gain"], [self.design["calibration_gain"]], [sched["rms_gain"]]]
                    specs = [dict(frequency_hz=frequency, gain=g, scored_frames=sched["scored_reference_frames"])
                             for g in gains]
                    blocked = anchor if frequency is None or anchor.get('reason') in ('nonfinite', 'unstable') else None
                    unit = self.present(f"c2/{w}/{ratio}/{name}", dt, w, specs, blocked)
                    for j, phase in enumerate(self.phases):
                        key = dict(model=self.log.model, wavelength=w, relative_carrier=ratio, carrier_hz=frequency,
                                   stimulus=name, phase_turns=phase, unit_id=unit["unit_id"],
                                   attempt_count=unit["attempt_count"])
                        for readout in self.readouts:
                            if unit["status"] == "blocked":
                                row = dict(key, readout=readout, D=None, D_mean=None, D_rms=None,
                                           acquisition_status="blocked", prerequisite=unit["prerequisite"],
                                           failure_reason=unit["reason"], candidate_stable=0, controls_stable=0)
                            else:
                                candidate, mean_ctl, rms_ctl = unit["presentations"]
                                vals = [difference(v,readout,j) for v in (candidate,mean_ctl,rms_ctl)]
                                # Numerical screens are assessed across the paired presentation.
                                ctr_ok = all(v["stable"] for ctl in (mean_ctl,rms_ctl) for v in ctl["stability"])
                                cand_ok = all(v["stable"] for v in candidate["stability"])
                                reason = unit["reason"] or ("nonfinite" if None in vals else "")
                                row = dict(key, readout=readout, D=vals[0], D_mean=vals[1], D_rms=vals[2],
                                           acquisition_status="deterministic_failure" if reason else "complete",
                                           failure_reason=reason, candidate_stable=int(cand_ok), controls_stable=int(ctr_ok))
                            measures.append(row)
                            if readout == "opponent" and original is None:
                                opponent.append(row)
        write_csv(self.log.folder / "all-c2-readouts.csv", measures)
        write_csv(self.log.folder / "opponent.csv", opponent)

    @stage_task
    def c3(self):
        rows = []
        for dt in sorted(set(self.probes["paired_interpretation_steps_ms"]+self.probes["sensitivity_steps_ms"]), reverse=True):
            curves, raw, calibration, gates = self.calibrate(dt)
            for w in self.waves:
                anchor = gates[w]
                coords = dict(model=self.log.model, dt_ms=dt, wavelength=w)
                for j, ph in enumerate(self.phases):
                    anchor_unit = calibration[w, 2.]
                    ref = anchor if anchor["status"] != "completed" else anchor_unit
                    # A failed global screen may invalidate a completed local 2-Hz run.
                    if ref["status"] == "blocked":
                        parent = ref["prerequisite"]
                        ref = next((u for u in calibration.values() if u["unit_id"] == parent), None)
                        if ref is None:
                            raise ValueError("Missing failed calibration in ledger")
                    rows.append(dict(coords, kind="calibration", phase_turns=ph, D=raw[w,2.,"opponent"][j],
                                     unit_id=ref["unit_id"], attempt_count=ref["attempt_count"],
                                     orientation=anchor.get("orientation"), positive_peak=anchor.get("positive_peak"),
                                     peak_hz=anchor.get("peak_hz"), run_status=anchor["reason"] or "ok"))
                active = anchor["status"] == "completed"
                for ratio in self.probes["relative_carriers"]:
                    freq = ratio*anchor["peak_hz"] if active else None
                    for gain in self.probes["gains"]:
                        stim = dict(frequency_hz=freq, gain=[gain], scored_frames=contrast_frames(freq) if active else None)
                        label = f"c3/{dt}/{w}/contrast/{ratio}/{gain}"
                        unit = self.present(label, dt, w, [stim], None if active else anchor)
                        if active:
                            rows.extend(self.probe_rows(unit, coords, dict(kind="contrast", relative_carrier=ratio, gain=gain)))
                for gap in [0, *self.probes["registered_gap_frames"]]:
                    for level in (DARK_LEVELS if gap else ("gray",)):
                        frame_period = 4*(2+gap)
                        stim = dict(gap_frames=gap, level=DARK_LEVELS[level],
                                    scored_frames=frame_period*math.ceil(272/frame_period))
                        label = f"c3/{dt}/{w}/gap/{gap}/{level}"
                        unit = self.present(label, dt, w, [stim], None if active else anchor)
                        if active:
                            rows.extend(self.probe_rows(unit, coords, dict(kind="gap" if gap else "no_gap",
                                                                          gap_frames=gap, level=level)))
        # The scorer requires all long-form columns even when every calibration failed.
        for row in rows:
            for field in ("relative_carrier","gain","gap_frames","level"):
                row.setdefault(field,"")
        write_csv(self.log.folder / "probes.csv", rows)

    def probe_rows(self, unit, coords, extra):
        data = unit["presentations"][0]
        for j, phase in enumerate(self.phases):
            d = difference(data, "opponent", j)
            yield dict(coords, **extra, phase_turns=phase, D=d, unit_id=unit["unit_id"],
                       attempt_count=unit["attempt_count"], run_status=unit["reason"] or ("nonfinite" if d is None else "ok"))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("c2", "c3"), help="registered per-model acquisition stage")
    parser.add_argument("--model", required=True, choices=[f"{n:03d}" for n in range(50)])
    parser.add_argument("--output", required=True, type=Path, help="directory for this single model, shared across stages")
    parser.add_argument("--amendment", required=True, help="full protocol commit in the committed public receipt")
    parser.add_argument("--receipt-url", required=True)
    parser.add_argument("--receipt-utc", required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--chunk-frames", type=int, default=8)
    parser.add_argument("--lane-batch-size", type=int, choices=range(1, 9), default=8,
                        help="independent mirror/phase lanes presented together (can change on a retry)")
    args = parser.parse_args()
    identity = driver_identity()
    gate = freeze_gate(args.amendment, args.receipt_url, args.receipt_utc, identity)
    # Invoke the repository's release-specific validator as well as checking the committed receipt.
    subprocess.run([sys.executable, str(HERE / "amendment_receipt.py"), args.amendment],
                   stdout=subprocess.DEVNULL, check=True)
    if args.stage == "c3" and not (args.output / "c2-complete.json").is_file():
        parser.error("Finish the registered per-model C2 stage first")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".acquisition.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from ensemble_engine import EnsembleEngine
        engine = EnsembleEngine(args.model, threads=args.threads, chunk_frames=args.chunk_frames)
        provenance, execution = run_provenance(
            args.model, engine.provenance, gate, identity, json.loads(DESIGN.read_bytes())["phase_turns"],
            args.lane_batch_size)
        log = Ledger(args.output, provenance, execution)
        try:
            runner = Acquisition(engine, log, json.loads(DESIGN.read_bytes()), json.loads(PROBES.read_bytes()))
            if args.stage == "c3":
                # Check provenance and all frozen C2 output digests before continuing.
                log.manifest_entry(args.model + "/stage/c2")
                runner.c2()
                runner.c3()
            else:
                runner.c2()
            report = log.export()
            if not report["final"]:
                raise RuntimeError("Acquisition incomplete; resume with identical inputs")
            finished = args.output / (args.stage + "-complete.json")
            if not finished.exists():
                atomic_write(finished, canonical(dict(utc=utc(), provenance_sha256=log.stamp,
                                                       units=len(report["units"]))))
        finally:
            log.db.close()


if __name__ == "__main__":
    main()
