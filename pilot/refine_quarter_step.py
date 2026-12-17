"""Measure the 2.5-ms or 1.25-ms quarter-step refinement in development checkpoint 000.

Use --dt-ms 1.25 for gray and no gap only.
Run with the FlyVis 1.2.0 environment used by journal_engine.py, then process with
python pilot/report_brightness.py --data pilot/results/probe-brightness.json
--refinement pilot/results/quarter-refinement-2p5ms.json --tex paper/probe-brightness.tex.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from journal_engine import CELLS, PHASES, SHA, FullNetwork, odd_measurement
from probe_brightness import ADAPT, LEVELS, Stimulus, movie, row, whole


def acquire(threads, dt_ms):
    backgrounds = LEVELS if dt_ms == 2.5 else (0.5,)
    engine = FullNetwork(threads)
    rows = []
    for wave in (12, 16):
        for gap, levels in [(0, (0.5,)), (4, backgrounds)]:
            period = 4 * (gap + 2)
            specs = [Stimulus("quarter", "", "unit", period, gap, level, whole(period)) for level in levels]
            inputs = [movie(engine.cols, spec, wave, spec.scored_frames) for spec in specs]
            traces = engine.run(np.concatenate(inputs), dt=dt_ms / 1000, display_hz=50, adapt=ADAPT)
            for spec, frames, result in zip(specs, inputs, np.split(traces, len(specs))):
                if result.shape != (4, spec.scored_frames, 4):
                    raise ValueError("Wrong movie or scored-window dimensions")
                phases, cells = odd_measurement(result)
                outcome = row(spec, dt_ms, wave, phases, cells, "quarter-step clock refinement")
                outcome["input_sha256"] = hashlib.sha256(frames.tobytes()).hexdigest()
                rows.append(outcome)
            print(f"Completed wavelength {wave}, gap {gap} frames", flush=True)
    scripts = [Path(__file__).parent / name for name in
               ("refine_quarter_step.py", "probe_brightness.py", "journal_engine.py")]
    return dict(model="flow/0000/000", checkpoint_sha256=SHA, dt_ms=dt_ms, display_hz=50,
                adaptation_frames=ADAPT, gray_s=1, directions=[1,-1], phases_turns=PHASES,
                cell_order=CELLS, amplitude=.37, threads=threads,
                source_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in scripts},
                rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--dt-ms", type=float, choices=(2.5, 1.25), default=2.5)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    contents = json.dumps(acquire(args.threads, args.dt_ms), indent=2, allow_nan=False) + "\n"
    with args.output.open("x") as stream:
        stream.write(contents)
