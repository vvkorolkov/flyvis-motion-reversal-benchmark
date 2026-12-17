"""Recover signed drift directly from the released retinal luminance arrays.

Use the spatial Fourier coefficient over one wavelength. Confidence here refers
only to numerical agreement with the known displacement in a noiseless grating.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from check_results import BATCH, OMEGA, file_hash

ROOT = Path(__file__).resolve().parents[1]
WAVELENGTH = 12


def measure(folder):
    manifest = json.loads((folder / "run.json").read_text())
    path = folder / "stimuli.npz"
    if file_hash(path) != manifest["raw_file_sha256"]["stimuli.npz"]:
        raise ValueError("Retinal movie archive differs from the acquisition manifest")
    conditions = {}
    with np.load(path, allow_pickle=False) as movies:
        columns = movies["v_columns"]
        columns_to_use = (columns >= 0) & (columns < WAVELENGTH)
        if not np.array_equal(columns[columns_to_use], np.arange(WAVELENGTH)):
            raise ValueError("Expected one contiguous full spatial wavelength")
        harmonic = np.exp(-2j * np.pi * columns[columns_to_use] / WAVELENGTH)
        for name in sorted(set(movies.files) - {"v_columns"}):
            scene = name.split("__")[0]
            movie = movies[name][:, :, columns_to_use].astype(float)
            if movie.shape[0] != len(BATCH):
                raise ValueError("Movie and mirror axes disagree")
            coeff = ((movie - 0.5) @ harmonic) / WAVELENGTH
            if np.any(np.abs(coeff) < 1e-8):
                raise ValueError(f"Undefined angle in {name}")
            recovered = -np.angle(coeff[:, 1:] * coeff[:, :-1].conj())
            directions = np.array([direction for _, direction in BATCH])[:, None]
            expected = directions * OMEGA[scene]
            err = float(np.max(np.abs(recovered - expected)))
            if not np.all(recovered * expected > 0) or err > 1e-5:
                raise ValueError(f"Incorrect direction or displacement in {name}")
            conditions[name] = dict(frame_pairs=recovered.size, max_abs_error_rad=err)
    return dict(conditions=conditions, movies=len(conditions)*len(BATCH),
                frame_pairs=sum(r["frame_pairs"] for r in conditions.values()),
                max_abs_error_rad=max(r["max_abs_error_rad"] for r in conditions.values()))


def write_tex(result):
    mantissa, power = f"{result['max_abs_error_rad']:.2e}".split("e")
    return (f"\\newcommand{{\\PhaseMovieCount}}{{{result['movies']}}}\n"
            f"\\newcommand{{\\PhaseFramePairs}}{{{result['frame_pairs']:,}}}\n"
            f"\\newcommand{{\\PhaseAngleError}}{{{mantissa}\\times 10^{{{int(power)}}}}}\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "pilot/results")
    cli.add_argument("--tex", type=Path)
    args = cli.parse_args()
    report = measure(args.results)
    if args.tex:
        args.tex.write_text(write_tex(report))
    print(json.dumps({k: v for k, v in report.items() if k != "conditions"}, indent=2))
