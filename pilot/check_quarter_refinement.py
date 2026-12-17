"""Independently replay gray and no-gap measurements with FlyVis Network.simulate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ensemble_engine import EnsembleEngine
from measure_ensemble import quarter_movie


def replay(data, threads):
    engine = EnsembleEngine("000", threads=threads, chunk_frames=6, include_flow=False)
    if engine.provenance["checkpoint_sha256"] != data["checkpoint_sha256"]:
        raise ValueError("Checkpoint mismatch")
    phases = data["phases_turns"]
    if data["dt_ms"] not in (2.5, 1.25) or data["display_hz"] != 50:
        raise ValueError("Unexpected refinement clock")
    dt = data["dt_ms"] / 1000
    held = round(1 / (dt * data["display_hz"]))
    desired = {(w, gap) for w in (12, 16) for gap in (0, 4)}
    measurements = []
    with torch.inference_mode():
        gray = engine.net.steady_state(1.0, dt, batch_size=4)
        for ref in data["rows"]:
            if ref["background"] != .5:
                continue
            w, gap, n = ref["wavelength"], ref["gap_frames"], ref["scored_frames"]
            desired.remove((w, gap))
            movie = quarter_movie(engine.columns, w, gap, .5, n, phases)
            if hashlib.sha256(movie.tobytes()).hexdigest() != ref["input_sha256"]:
                raise ValueError("Independent movie differs from the acquired stimulus")
            state = gray
            totals = np.zeros((4, 4), dtype=np.float64)
            for start in range(0, movie.shape[1], engine.chunk_frames):
                end = min(start + engine.chunk_frames, movie.shape[1])
                images = torch.from_numpy(np.take(movie[:, start:end], engine.input_index, axis=2))
                sequence = images.repeat_interleave(held, dim=1).unsqueeze(2)
                states = engine.net.simulate(sequence, dt=dt, initial_state=state, as_states=True)
                state = states[-1]
                skip = max(0, data["adaptation_frames"] - start) * held
                keep = states[skip:]
                if keep:
                    activities = torch.stack([s.nodes.activity for s in keep], dim=1).numpy()
                    for j, group in enumerate(engine.groups):
                        totals[:, j] += activities[:, :, group].mean(axis=2, dtype=np.float64).sum(axis=1)
            means = (totals / (held * n)).reshape(2, 2, 4)
            d = (means[:, 0] - means[:, 1]) @ np.array([.25,.25,-.25,-.25])
            native_error = np.max(np.abs(means - ref["mean_cell_activity"]))
            d_error = np.max(np.abs(d - ref["D_phase"]))
            measurements.append(dict(wavelength=w, gap_frames=gap, scored_updates=held*n,
                                     D_phase=d.tolist(), mean_cell_activity=means.tolist(),
                                     max_cell_error=float(native_error), max_opponent_error=float(d_error)))
            print(f"FlyVis checked wavelength {w}, gap {gap} frames", flush=True)
    if desired or any(not np.isfinite(r[k]) or r[k] > 2e-5 for r in measurements
                      for k in ("max_cell_error","max_opponent_error")):
        raise ValueError("Incomplete or discrepant public-API replay")
    return dict(model="flow/0000/000", checkpoint_sha256=data["checkpoint_sha256"], dt_ms=dt*1000,
                backend=engine.provenance, absolute_tolerance=2e-5, passed=True, rows=measurements)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path(__file__).parent/"results/quarter-refinement-2p5ms.json")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=3)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = replay(json.loads(args.input.read_text()), args.threads)
    result["reference_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
