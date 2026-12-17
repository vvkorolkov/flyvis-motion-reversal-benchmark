"""Check the frozen FlyVis pilot without a FlyVis installation (requires NumPy).

python check_results.py --write   # produce signed frame traces and CSV tables after a new run
python check_results.py           # verify the distributed arrays and tables

Read the four per-cell-type traces in results/responses.npz. An index in the
first dimension identifies a phase and direction; the last dimension is
(T4b, T5b, T4a, T5a). All averaging after load uses double precision.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PROTOCOL_SHA = "697152e52d2fec7cb121d7a24efaa8c017218262b8ea0c7e29f7879fa91f2e89"
CHECKPOINT_SHA = "d0e42857e738d0315897c2d50fde9eb3fb1a3fb1f071d55dfc13d53d72bccc3f"
PHASES = (0.137, 0.419)
BATCH = [(phase, d) for phase in PHASES for d in (1, -1)]
CELL_TYPES = ("T4b", "T5b", "T4a", "T5a")
OMEGA = {"calibration": math.pi/12, "A": math.acos(2/3), "B": math.acos(-1/3)}
MU = 11/32
LOW = 1/8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def high_frames(period, indices):
    return tuple(1.0 if i in indices else LOW for i in range(period))


def gains():
    p13 = list(high_frames(13, {0, 6, 12}))
    p13[7] = MU
    return {
        "constant": (MU,),
        "delay_A8": high_frames(8, {0, 4}),
        "delay_B8": high_frames(8, {0, 3}),
        "delay_opt8": high_frames(8, {0, 1}),
        "memory_A136": 10*high_frames(6, {3}) + 4*high_frames(19, {3,4,9,10,15,16}),
        "memory_B3": (25/32, LOW, LOW),
        "memory_shared13": tuple(p13),
    }


def scored_length(period):
    return ((272+period-1)//period)*period


def audit_metadata(folder, protocol_sha):
    meta = json.loads((folder / "run.json").read_text())
    expected = {
        "protocol_sha256": protocol_sha, "model": "flow/0000/000",
        "checkpoint_sha256": CHECKPOINT_SHA, "device": "cpu", "dt_seconds": 0.01,
        "display_hz": 50, "pre_gray_steps": 100, "adaptation_display_frames": 136,
        "batch_order": [list(pair) for pair in BATCH], "cell_order": list(CELL_TYPES),
        "cells_per_type": 91, "input_shape": [8,721], "stimulus_columns": list(range(-15,16)),
        "gain_schedules": {k:list(v) for k,v in gains().items()},
    }
    for field, value in expected.items():
        require(meta[field] == value, f"incorrect metadata field {field}")
    require(meta["checkpoint"].split(".")[0] == "chkpt_00000", "checkpoint identifier differs")
    require(meta["packages"]["flyvis"] == "1.2.0", "unexpected FlyVis version")
    require(0 <= meta["public_forward_max_abs_difference"] <= 1e-6,
            "public simulator equivalence check exceeds tolerance")
    for name in ("stimuli.npz", "responses.npz"):
        require(file_hash(folder / name) == meta["raw_file_sha256"][name], f"hash mismatch: {name}")
    return meta


def audit_stimuli(archive, key, scene, gain, stored_n, columns):
    """Rebuild spatial/temporal factors separately and compare both directions."""
    data = archive[key]
    require(data.shape == (4,136+stored_n,31) and data.dtype == np.float32,
            f"unexpected stimulus dimensions or type for {key}")
    times = np.arange(-136, stored_n)
    envelope = np.take(gain, times % len(gain))
    cs = np.cos(math.tau * columns / 12)
    sn = np.sin(math.tau * columns / 12)
    for i, (phase, direction) in enumerate(BATCH):
        theta = OMEGA[scene]*times + math.tau*phase
        carrier = np.outer(np.cos(theta), cs) + direction*np.outer(np.sin(theta), sn)
        expected = (0.5 + 0.37*envelope[:,None]*carrier).astype(np.float32)
        require(np.allclose(expected, data[i], rtol=0, atol=6e-8), f"wrong stimulus {key}, batch {i}")
    for i in (0,2):
        require(np.allclose(data[i], data[i+1,:,::-1], rtol=0, atol=6e-8),
                f"opposing retinal stimuli are not mirrored: {key}")


def traces_by_condition(folder, meta):
    expected = {(scene,g) for scene in OMEGA for g in gains()
                if scene != "calibration" or g == "constant"}
    keys = {scene+"__"+g for scene,g in expected}
    cell_traces = {}
    with np.load(folder / "stimuli.npz", allow_pickle=False) as stim, \
         np.load(folder / "responses.npz", allow_pickle=False) as resp:
        require(set(stim.files) == keys | {"v_columns"}, "stimulus panel differs")
        require(set(resp.files) == keys, "response panel differs")
        columns = stim["v_columns"]
        require(np.array_equal(columns, meta["stimulus_columns"]), "incorrect retinal columns")
        for scene, name in sorted(expected):
            key = scene+"__"+name
            gain = gains()[name]
            n = 273 if name == "constant" else scored_length(len(gain))
            audit_stimuli(stim, key, scene, gain, n, columns)
            arr = resp[key]
            require(arr.shape == (4,n,4) and arr.dtype == np.float32, f"trace shape/type: {key}")
            require(np.isfinite(arr).all(), f"nonfinite trace: {key}")
            cell_traces[scene,name] = arr.astype(np.float64)
    return cell_traces


def mean_over_time(values):
    # fsum makes the released decimal tables independent of BLAS accumulation order.
    return math.fsum(values)/len(values)


def directional_means(traces):
    rows, odd = [], {}
    for (scene, name), arr in sorted(traces.items()):
        n = scored_length(len(gains()[name]))
        # Constants are presented once for 273 frames. Each comparison uses the
        # corresponding prefix of that independent constant-gain acquisition.
        windows = (272,273) if name == "constant" and scene != "calibration" else (n,)
        for length in windows:
            per_dir = {}
            for batch, (phase, direction) in enumerate(BATCH):
                sub = arr[batch,:length]
                require(len(sub) == length, "truncated scoring window")
                cells = [mean_over_time(sub[:,i]) for i in range(4)]
                opp = (sub[:,0]+sub[:,1]-sub[:,2]-sub[:,3])/2
                readout = mean_over_time(opp)
                require(math.isclose(readout, (cells[0]+cells[1]-cells[2]-cells[3])/2,
                                     abs_tol=1e-12, rel_tol=1e-12), "readout mismatch")
                per_dir[phase,direction] = readout
                rows.append(dict(scene=scene, gain=name, frames=length, phase_cycles=phase,
                                 direction=direction, **dict(zip(CELL_TYPES,cells)), R=readout))
            odd[scene,name,length] = tuple((per_dir[ph,1]-per_dir[ph,-1])/2 for ph in PHASES)
    return rows, odd


def summarize(odd):
    calibration = odd["calibration","constant",272]
    orientation = int(np.sign(math.fsum(calibration)))
    calibrated = all(orientation*x > 0 for x in calibration)
    rows = []
    for scene in ("A","B"):
        for name,gain in gains().items():
            n = scored_length(len(gain))
            signal = odd[scene,name,n]
            control = odd[scene,"constant",n]
            passed = calibrated and all(orientation*x > 1e-6 for x in control)
            ratio = tuple(x/y for x,y in zip(signal,control)) if passed else ()
            rows.append(dict(scene=scene,gain=name,period=len(gain),frames=n,
                             calibration_pass=calibrated,orientation=orientation,
                             control_pass=passed,
                             D_phase1=signal[0],D_phase2=signal[1],
                             D_const_phase1=control[0],D_const_phase2=control[1],
                             score_phase1=ratio[0] if passed else None,
                             score_phase2=ratio[1] if passed else None,
                             score_mean=mean_over_time(ratio) if passed else None,
                             score_min=min(ratio) if passed else None,
                             score_max=max(ratio) if passed else None,
                             reversed=all(x < 0 for x in ratio) if passed else None))
    return rows, calibration


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k:format(v, ".12g") if isinstance(v,float) else v for k,v in row.items()})
    return stream.getvalue()


def report(folder, write):
    protocol_sha = file_hash(ROOT / "protocol-000-original.md")
    require(protocol_sha == PROTOCOL_SHA, "protocol differs from the frozen protocol hash")
    meta = audit_metadata(folder, protocol_sha)
    cell_traces = traces_by_condition(folder, meta)
    means, odd = directional_means(cell_traces)
    scores, calibration = summarize(odd)
    # Distribute the signed frame traces alongside the four raw cell-type means.
    # Human-readable tables aggregate only after this linear readout.
    frame_file = folder / "signed_readouts.npz"
    expected_signed = {
        scene+"__"+name: (arr[:,:,0] + arr[:,:,1] - arr[:,:,2] - arr[:,:,3])/2
        for (scene,name), arr in cell_traces.items()
    }
    if write and not frame_file.exists():
        np.savez_compressed(frame_file, **expected_signed)
    with np.load(frame_file, allow_pickle=False) as signed:
        require(set(signed.files) == set(expected_signed), "wrong signed readout panel")
        for key, trace in expected_signed.items():
            require(np.array_equal(signed[key], trace), f"signed readout differs for {key}")
    for name, rows in (("means.csv", means), ("scores.csv", scores)):
        dst = folder / name
        expected = csv_text(rows)
        if write:
            dst.write_bytes(expected.encode("utf-8"))
        else:
            require(dst.read_bytes() == expected.encode("utf-8"),
                    f"{name} differs from independent reconstruction")
    print(f"Verified {len(cell_traces)} acquisitions and {len(scores)} score rows.")
    print("Calibration D:", ", ".join(f"{v:+.8g}" for v in calibration))
    for row in scores:
        value = "unscorable" if row["score_mean"] is None else f"{row['score_mean']:+.6f}"
        print(f"{row['scene']:1s} {row['gain']:16s}  {row['frames']} frames  "
              f"{value}  reversed={row['reversed']}")
    shared = [name for name in gains()
              if all(r["reversed"] is True for r in scores if r["gain"] == name)]
    print("Shared reversals in the specified panel:", ", ".join(shared) or "none observed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write derived traces and CSV tables")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    options = parser.parse_args()
    report(options.results, options.write)

