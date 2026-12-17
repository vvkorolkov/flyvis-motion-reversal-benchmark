"""Measure the B1 eight-condition refinement at a 2.5-ms Euler step and 50-Hz display."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from journal_engine import CELLS, PHASES, SHA, FullNetwork, odd_measurement
from measure_clocks import FREQ_B, INBAND, cases, get_movie, record, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    mode = "50-native"
    specs = cases(mode)
    inband = [s for s in specs if s[0] == "inband"]
    fast = [s for s in specs if s[0] == "panel" and s[2] == FREQ_B
            and s[3] == 273 and s[1] in ("memory_B3", "constant")]
    if len(inband) != 2 * len(INBAND) or len(fast) != 2:
        raise ValueError("Unexpected conditions in B1 panel")

    engine = FullNetwork(threads=4)
    rows = []
    for batch in (inband, fast):
        movies = np.concatenate([get_movie(engine.cols, s, mode) for s in batch])
        traces = engine.run(movies, dt=0.0025, display_hz=50, adapt=136)
        for spec, trial in zip(batch, np.split(traces, len(batch))):
            d, cells = odd_measurement(trial)
            rows.append(record(2.5, mode, spec, d, cells, "B1 2.5-ms refinement"))
        print(f"Finished {len(rows)} of {len(inband) + len(fast)} conditions", flush=True)

    code_dir = Path(__file__).resolve().parent
    sources = ["refine_clock.py", "measure_clocks.py", "journal_engine.py", "run_pilot.py"]
    result = dict(
        model="flow/0000/000", checkpoint_sha256=SHA,
        code_sha256={s: hashlib.sha256((code_dir / s).read_bytes()).hexdigest()
                     for s in sources},
        phases_turns=PHASES, cell_order=CELLS, gray_s=1, adapt_s=136/50,
        reference_hz=50, dt_ms=2.5, rows=summarize(rows),
    )
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with args.output.open("x") as out:
        out.write(payload)


if __name__ == "__main__":
    main()
