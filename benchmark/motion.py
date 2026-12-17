"""Two-speed contrast benchmark. All stimuli are computed from the equations below."""
import argparse
import csv
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

WIDTH, FRAMES, PAST = 80, 56, 4
A = 3 / 8
MEAN = 11 / 32
K = 2 * math.pi / 16
ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "data"
SCENES = {"A": (2 / 3, math.pi / 7), "B": (-1 / 3, -math.pi / 9)}


def pulses(high):
    return [1.0 if t in high else 0.125 for t in range(8)]


def schedules():
    return {
        "constant": [MEAN],
        "delay_four": pulses((0, 4)),
        "delay_three": pulses((0, 3)),
        "adjacent_peaks": pulses((0, 1)),
        "signed_blocks": [-1.0] * 2 + [19 / 24] * 6,
        "matched_sinusoid": [
            MEAN + 7 * math.sqrt(6) / 32 * math.cos(2 * math.pi * t / 7)
            for t in range(7)
        ],
    }


def carrier(scene, direction=1, phase=0.0, time_offset=0.0, frames=FRAMES):
    cosine, phi = SCENES[scene]
    omega = direction * math.acos(cosine)
    return [[math.cos(K * x - omega * (t + time_offset) + phi + phase)
             for x in range(WIDTH)] for t in range(-PAST, frames)]


def render(unit, gain, origin=0):
    return [[0.5 + A * gain[(t + origin) % len(gain)] * value for value in row]
            for t, row in enumerate(unit, -PAST)]


def response(movie):
    sums = []
    for t in range(PAST, len(movie)):
        now = movie[t]
        for delay in (3, 4):
            past = movie[t - delay]
            sums.append(math.fsum(past[x] * now[(x + 1) % WIDTH]
                                  - now[x] * past[(x + 1) % WIDTH] for x in range(WIDTH)))
    return math.fsum(sums) / ((len(movie) - PAST) * WIDTH)


def lag_product(gain, lag):
    return math.fsum(v * gain[(t - lag) % len(gain)] for t, v in enumerate(gain)) / len(gain)


def predicted(scene, gain):
    coeff = (21, -8) if scene == "A" else (-15, 28)
    return (coeff[0] * lag_product(gain, 3) + coeff[1] * lag_product(gain, 4)) / (13 * MEAN**2)


def new_fixture():
    return {
        "schema": "two-delay-gratings/1",
        "width": WIDTH, "scored_frames": FRAMES, "past_frames": PAST,
        "time_indices": [-PAST, FRAMES - 1], "wavelength_pixels": 16,
        "cos_temporal_frequency": {"A": "2/3", "B": "-1/3"},
        "phase_over_pi": {"A": "1/7", "B": "-1/9"},
        "amplitude": "3/8", "lags": [3, 4],
        "unit_contrast_binary64_hex": {
            s: [[v.hex() for v in row] for row in carrier(s)] for s in SCENES
        },
    }


def score(data, gains):
    rows = []
    for scene, hex_rows in data["unit_contrast_binary64_hex"].items():
        unit = [[float.fromhex(v) for v in row] for row in hex_rows]
        base = response(render(unit, [MEAN]))
        if base <= 0:
            raise ArithmeticError("Constant-gain response has the wrong sign")
        for name, gain in gains.items():
            movie = render(unit, gain)
            raw = response(movie)
            rows.append({
                "scene": scene, "schedule": name, "period": len(gain),
                "mean_gain": math.fsum(gain) / len(gain), "mean_square_gain": lag_product(gain, 0),
                "lag3": lag_product(gain, 3), "lag4": lag_product(gain, 4),
                "raw_control": base, "raw": raw, "score": raw / base,
                "analytic": predicted(scene, gain),
                "min_luminance": min(map(min, movie)), "max_luminance": max(map(max, movie)),
            })
    return rows


def phase_checks():
    gains = schedules()
    worst, left_worst, stationary = 0.0, 0.0, 0.0
    cases = 0
    for scene in SCENES:
        for direction in (-1, 1):
            for phase in (0.0, math.pi / 5):
                for time_offset in (0.0, 0.375):
                    samples = carrier(scene, direction, phase, time_offset)
                    base = response(render(samples, [MEAN]))
                    if base * direction <= 0:
                        raise ArithmeticError("Incorrect baseline sign")
                    for gain in gains.values():
                        for shift in (0, 2):
                            raw = response(render(samples, gain, shift))
                            error = abs(raw / base - predicted(scene, gain))
                            worst = max(worst, error)
                            if direction < 0:
                                left_worst = max(left_worst, error)
                            cases += 1
        still = carrier(scene, direction=0)
        for gain in gains.values():
            stationary = max(stationary, abs(response(render(still, gain))))
    return {"phase_cases": cases, "phase_max_abs_score_error": worst,
            "left_max_abs_score_error": left_worst, "stationary_cases": 2 * len(gains),
            "stationary_max_abs_raw": stationary}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def custom_gain(value):
    try:
        gain = [Fraction(v.strip()) for v in value.split(",")]
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError("Supply a nonempty list of comma-separated numbers.")
    if not gain or min(gain) < -1 or max(gain) > 1:
        raise argparse.ArgumentTypeError("Gains must lie in [-1,1].")
    if sum(gain) != len(gain) * Fraction(11, 32):
        raise argparse.ArgumentTypeError("The gain must have mean 11/32.")
    return [float(v) for v in gain]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "score", "audit"))
    parser.add_argument("--data", type=Path, default=DEFAULT)
    parser.add_argument("--gain", type=custom_gain)
    parser.add_argument("--signed", action="store_true", help="Allow custom values in [-1,1].")
    args = parser.parse_args()
    if args.signed and args.gain is None:
        parser.error("--signed requires a custom --gain")
    if args.gain is not None and min(args.gain) < 1/8 and not args.signed:
        parser.error("Positive gains must stay in [1/8,1]. Use --signed for the signed class.")
    if args.gain is not None and args.mode != "score":
        parser.error("--gain is only available in score mode")
    folder = args.data
    if args.mode == "generate":
        folder.mkdir(parents=True, exist_ok=True)
        targets = [folder / f for f in ("gratings.json", "scores.csv", "checks.json")]
        if any(p.exists() for p in targets):
            parser.error("Output already exists. Choose a fresh --data directory.")
        payload = new_fixture()
        targets[0].write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="ascii")
        rows = score(payload, schedules())
        with targets[1].open("w", encoding="ascii", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        stats = phase_checks()
        stats.update(max_main_score_error=max(abs(r["score"] - r["analytic"]) for r in rows),
                     gratings_sha256=digest(targets[0]), scores_sha256=digest(targets[1]))
        if stats["phase_max_abs_score_error"] >= 1e-10 or stats["stationary_max_abs_raw"] >= 1e-12 or stats["max_main_score_error"] >= 1e-10:
            raise ArithmeticError("Reference implementation disagrees with prediction")
        targets[2].write_text(json.dumps(stats, indent=2) + "\n", encoding="ascii")
        print(json.dumps(stats, indent=2))
    elif args.mode == "score":
        gains = {"custom": args.gain} if args.gain is not None else schedules()
        if args.gain is not None and FRAMES % len(args.gain):
            # The finite-window score has the periodic interpretation only for whole cycles.
            frames = len(args.gain) * math.ceil(FRAMES / len(args.gain))
            payload = {"unit_contrast_binary64_hex": {
                name: [[v.hex() for v in row] for row in carrier(name, frames=frames)]
                for name in SCENES}}
        else:
            frames = FRAMES
            payload = json.loads((folder / "gratings.json").read_text(encoding="ascii"))
        rows = score(payload, gains)
        if args.gain is not None:
            for row in rows:
                row["scored_frames"] = frames
        print(json.dumps(rows, indent=2))
    else:
        saved = json.loads((folder / "checks.json").read_text(encoding="ascii"))
        stats = phase_checks()
        if stats["phase_max_abs_score_error"] >= 1e-10 or stats["stationary_max_abs_raw"] >= 1e-12:
            raise ArithmeticError("Phase check failed")
        if digest(folder / "gratings.json") != saved["gratings_sha256"] or digest(folder / "scores.csv") != saved["scores_sha256"]:
            raise ValueError("Fixture hash mismatch")
        measured = score(json.loads((folder / "gratings.json").read_text(encoding="ascii")), schedules())
        with (folder / "scores.csv").open(encoding="ascii", newline="") as fp:
            archived = {(r["scene"], r["schedule"]): float(r["score"]) for r in csv.DictReader(fp)}
        expected = {(r["scene"], r["schedule"]) for r in measured}
        if set(archived) != expected or len(measured) != len(expected):
            raise ValueError("Incomplete score table")
        delta = max(abs(archived[r["scene"], r["schedule"]] - r["score"]) for r in measured)
        if delta > 1e-10:
            raise ArithmeticError("Frame scores changed")
        print(json.dumps({"status": "passed", "reference_score_delta": delta, **stats}, indent=2))


if __name__ == "__main__":
    main()
