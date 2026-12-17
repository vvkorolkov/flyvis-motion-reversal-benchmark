"""Replay one deposited 000 movie under two resource configurations (N6-A)."""
import argparse
import gzip
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from ensemble_engine import EnsembleEngine
from measure_ensemble import measure_lanes
from prospective_readouts import CELL_TYPES, KEYS
from verify_ensemble_000 import inputs, TOL

HERE = Path(__file__).resolve().parent
SPEC = (20, "tuning", 7.0, 11 / 32, 272)


def check():
    archive = HERE / "results/ensemble-driver-000-rows.jsonl.gz"
    with gzip.open(archive, "rt") as stream:
        header = json.loads(next(stream))
        archived, = (row for row in map(json.loads, stream) if tuple(row["spec"]) == SPEC)
    expected_cells = np.asarray(archived["mean_cell_activity"]).reshape(4, len(CELL_TYPES))
    attempts = []
    for threads, lanes, chunk in [(2, 4, 8), (1, 1, 4)]:
        engine = EnsembleEngine("000", threads=threads, chunk_frames=chunk)
        movie = inputs(SPEC, engine.columns)
        digest = hashlib.sha256(movie.tobytes()).hexdigest()
        if (digest != archived["stimulus_sha256"] or
                engine.provenance["checkpoint_sha256"] != header["engine"]["checkpoint_sha256"]):
            raise ValueError("Stimulus or checkpoint differs from the archived 000 run")
        result = measure_lanes(engine, movie, SPEC[0], lane_batch_size=lanes)
        if (result["readout_errors"] or result["scored_updates"] != archived["scored_updates"]
                or len(result["stability"]) != 4 or not all(r["stable"] for r in result["stability"])):
            raise ValueError("Unusable response or changed integration window")
        values = np.asarray([result["means"][key] for key in KEYS], dtype=float)
        if values.shape != (len(KEYS), 4) or not np.all(np.isfinite(values)):
            raise ValueError("Expected four finite mirror means for every readout")
        cells = np.stack([result["means"][key] for key in CELL_TYPES], axis=1)
        pairs = np.asarray(result["means"]["opponent"]).reshape(2, 2)
        delta = (pairs[:, 0] - pairs[:, 1]) / 2 - archived["D_phase"]
        attempts.append((values, dict(threads=threads, lane_batch_size=lanes, chunk_frames=chunk,
                         max_cell_error_vs_archive=float(np.max(np.abs(cells - expected_cells))),
                         max_opponent_pair_error_vs_archive=float(np.max(np.abs(delta))))))
    difference = np.max(np.abs(attempts[0][0] - attempts[1][0]), axis=1)
    outcomes = [metadata for _, metadata in attempts]
    return dict(model="000", spec=SPEC, archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                checkpoint_sha256=header["engine"]["checkpoint_sha256"], stimulus_sha256=digest,
                lane_function_sha256=hashlib.sha256(inspect.getsource(measure_lanes).encode()).hexdigest(),
                configurations=outcomes, max_native_mean_difference=dict(zip(KEYS, difference.tolist())),
                activity_tolerance=TOL["mirror_mean"], phase_tolerance=TOL["phase_response"],
                passed=bool(np.all(difference <= TOL["mirror_mean"]) and all(
                    r["max_cell_error_vs_archive"] <= TOL["mirror_mean"] and
                    r["max_opponent_pair_error_vs_archive"] <= TOL["phase_response"] for r in outcomes)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = check()
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end="")
    raise SystemExit(0 if result["passed"] else 1)
