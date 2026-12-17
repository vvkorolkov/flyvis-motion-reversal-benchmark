"""Factor the mean level and uniform flicker while holding grating contrast fixed."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from journal_engine import CELLS, PHASES, SHA, MU, FullNetwork, odd_measurement


def retinal_input(cols, frequency, phase, direction, schedule, mean_level, flicker):
    n = np.arange(-136, 273)
    gain = np.take(schedule, n % len(schedule))
    uniform = mean_level + (0.5 if flicker else 0.0) * (gain - MU)
    carrier = np.cos(2 * np.pi * (cols[None, :] / 12 -
                    direction * (phase + frequency * n[:, None] / 50)))
    movie = uniform[:, None] + 0.185 * gain[:, None] * carrier
    if not ((movie >= 0).all() and (movie <= 1).all()):
        raise ValueError("retinal input out of range")
    return movie.astype(np.float32)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=2)
    args = cli.parse_args()
    engine = FullNetwork(args.threads)
    result = []
    for step in (10, 20):
        for cosine in (2/3, -1/3):
            frequency = 50 * math.acos(cosine) / (2 * math.pi)
            for mean in (MU / 2, 0.5):
                # Three unique inputs. Flicker of a constant gain is identically zero.
                specs = [("constant", False, [MU]), ("P3", False, [25/32, 1/8, 1/8]),
                         ("P3", True, [25/32, 1/8, 1/8])]
                movies = [retinal_input(engine.cols, frequency, phase, d, g, mean, flicker)
                          for _, flicker, g in specs for phase in PHASES for d in (1, -1)]
                traces = engine.run(movies, dt=step/1000)
                for i, (name, flicker, _) in enumerate(specs):
                    d, cells = odd_measurement(traces[4*i:4*(i+1)])
                    result.append(dict(step_ms=step, carrier_hz=frequency, mean_luminance=mean,
                                       flicker=flicker, gain=name, D_phase=d.tolist(),
                                       cell_mean=cells.tolist()))
                print(step, frequency, mean, flush=True)
    obj = dict(model="flow/0000/000", checkpoint_sha256=SHA, cell_types=CELLS,
               phases_turns=PHASES, directions=[1,-1], scored_frames=273, adapt_frames=136,
               display_hz=50, grating_amplitude=0.185, wavelength_columns=12, rows=result)
    args.output.write_text(json.dumps(obj, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
