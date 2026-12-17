"""Reproduce the paper's derived tables, figures and certificates from the release.

Requires Python 3.10+, NumPy and SciPy. Run python pilot/verify_paper.py from a
checkout, python anc/pilot/verify_paper.py from the arXiv source, or supply
--paper-dir /path/to/manuscript for a standalone copy of the companion.
TMPDIR controls the temporary output directory. No FlyVis installation is needed.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "pilot/results"
DATA = ROOT / "benchmark/data"


def equal_json(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equal_json(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equal_json(x, y) for x, y in zip(a, b))
    if type(a) is float and type(b) is float:
        return math.isclose(a, b, rel_tol=2e-11, abs_tol=2e-12)
    return type(a) is type(b) and a == b


def compare(actual, expected):
    if expected.suffix == ".json":
        matches = equal_json(json.loads(actual.read_bytes()), json.loads(expected.read_bytes()))
    else:
        matches = actual.read_bytes() == expected.read_bytes()
    if not matches:
        raise ValueError(f"Reproduction differs from {expected}")


def verify(paper, tmp):
    env = dict(os.environ, TMPDIR=str(tmp), PYTHONDONTWRITEBYTECODE="1",
               MPLCONFIGDIR=str(tmp/"mpl"), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1")
    def run(script, *args, stdout_file=None):
        print(f"Checking {script}", flush=True)
        cmd = [sys.executable, str(ROOT/script), *map(str, args)]
        done = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True)
        if done.returncode:
            raise RuntimeError(f"{script} failed:\n" + (done.stdout+done.stderr).decode(errors="replace")[-2000:])
        if stdout_file is not None:
            stdout_file.write_bytes(done.stdout)

    def derived(script, filename, *args, flag="--tex"):
        out = tmp/filename
        if flag is None:
            run(script, *args, stdout_file=out)
        else:
            run(script, *args, flag, out)
        compare(out, paper/filename)

    def data_check(script, expected, *args, flag=None):
        out = tmp/expected.name
        if flag is None:
            run(script, *args, stdout_file=out)
        else:
            run(script, *args, flag, out)
        compare(out, expected)

    b = "benchmark/"
    for name in ("check_two_delay", "verify_lowpass", "verify_spectral", "verify_transfer"):
        run(b + name + ".py")
    run(b+"motion.py", "audit")
    run(b+"map_certificates.py", "--interval")
    run(b+"map_search.py", "--verify", DATA/"map-witnesses.json")
    for name, result in [("certify", "certificate"), ("check_pair_sensitivity", "pair-sensitivity")]:
        data_check(b+name+".py", DATA/(result+".json"))
    for flag, name in [("--map", "joint-map"), ("--method-report", "certificate-method")]:
        data_check(b+"certify.py", DATA/(name+".json"), flag)
    for carrier, hz in [("A", "6.693011820030751"), ("B", "15.20433619923482")]:
        data_check(b+"certify.py", DATA/f"tuning-bound-{carrier}.json",
                   "--tuning", RESULTS/"journal-tuning.json", "--carrier-hz", hz)
    for script, name in [("map_individual", "carrier-map"), ("feasibility_map", "feasibility-map"),
                         ("band_amplitude", "band-amplitude"), ("witness_spacing", "witness-spacing")]:
        data_check(b+script+".py", DATA/(name+".json"), flag="--output")
    derived(b+"make_theory_figure.py", "theory-figure.tex", flag=None)

    p = "pilot/"
    run(p+"check_results.py")
    derived(p+"make_figure.py", "pilot-figure.tex", flag=None)
    derived(p+"make_sideband_figure.py", "sideband-figure.tex", "--json", tmp/"sideband-panel.json")
    compare(tmp/"sideband-panel.json", RESULTS/"sideband-panel.json")
    for script, name in [("report_summary", "summary-values"), ("verify_grating_phase", "phase-values"),
                         ("assess_clocks", "clock-sensitivity"), ("assess_sweep", "sweep-figure"),
                         ("accuracy_tolerance", "accuracy-tolerance"), ("report_brightness_factorial", "brightness-factorial")]:
        derived(p+script+".py", name+".tex")
    derived(p+"report_contrast.py", "probe-contrast.tex")
    derived(p+"report_fly_comparison.py", "fly-comparison.tex")
    derived(p+"report_brightness.py", "probe-brightness.tex", "--data", RESULTS/"probe-brightness.json")
    derived(p+"report_synapse.py", "synapse-ablation.tex", "--results", RESULTS)

    # report_components places one derived file beside its inputs. Stage only its three inputs.
    for name in ("probe-components.json", "clock-sensitivity.json", "probe-contrast.json"):
        shutil.copyfile(RESULTS/name, tmp/name)
    derived(p+"report_components.py", "probe-components.tex", "--results", tmp)
    compare(tmp/"component-interactions.json", RESULTS/"component-interactions.json")
    derived(p+"compare_models.py", "heldout-models.tex", "--output", tmp/"heldout-models.json")
    compare(tmp/"heldout-models.json", RESULTS/"heldout-models.json")
    derived(p+"test_interactions.py", "interaction-validation.tex",
            "--input", RESULTS/"probe-brightness.json", "--json", tmp/"interaction-validation.json")
    compare(tmp/"interaction-validation.json", RESULTS/"interaction-validation.json")
    data_check(p+"report_ensemble_000.py", RESULTS/"ensemble-driver-000-check.json",
               "--rows", RESULTS/"ensemble-driver-000-rows.jsonl.gz", flag="--output")
    predictions = ROOT/"pilot/predictions"
    run(p+"preregister_predictions.py", "--output", tmp)
    for name in ("design.json", "reference_predictions.csv.gz"):
        compare(tmp/name, predictions/name)
    run(p+"preregister_probes.py", "--json", tmp/"probe-forecasts.json", "--tex", tmp/"protocol-probes.tex")
    compare(tmp/"probe-forecasts.json", predictions/"probe-forecasts.json")

    # Reconcile the saved independent public-API responses with the full-graph experiment.
    for reference_name, replay_name in [
        ("quarter-refinement-2p5ms.json", "quarter-refinement-public-api.json"),
        ("quarter-refinement-1p25ms.json", "quarter-refinement-1p25ms-public-api.json"),
    ]:
        check_public_replay(RESULTS/reference_name, RESULTS/replay_name)


def check_public_replay(ref_path, replay_path):
    archive = json.loads(ref_path.read_bytes())
    public = json.loads(replay_path.read_bytes())
    if public["reference_sha256"] != hashlib.sha256(ref_path.read_bytes()).hexdigest():
        raise ValueError("Public replay points to a different set of gray-gap measurements")
    def key(row):
        return row["wavelength"], row["gap_frames"]
    reference = {key(r): r for r in archive["rows"] if r["background"] == .5}
    actual = public["rows"]
    if len(reference) != 4 or len(actual) != len(reference) or {key(row) for row in actual} != set(reference):
        raise ValueError("Public replay has missing or duplicate conditions")
    for row in actual:
        other = reference[key(row)]
        for field in ("D_phase", "mean_cell_activity"):
            np.testing.assert_allclose(row[field], other[field], atol=2e-5, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper-dir", type=Path)
    args = parser.parse_args()
    paper = args.paper_dir or (ROOT/"paper" if (ROOT/"paper/main.tex").is_file() else ROOT.parent)
    if not (paper/"main.tex").is_file():
        parser.error("Use --paper-dir to specify the directory containing main.tex.")
    with tempfile.TemporaryDirectory(prefix="flyvis-paper-") as scratch:
        verify(paper.resolve(), Path(scratch))
    print("Manuscript figures, derived measurements and certificates verified.")
