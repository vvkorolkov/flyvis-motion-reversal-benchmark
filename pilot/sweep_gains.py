"""B2 full-network sweep of bounded, fixed-mean gains on two carriers.

For each nominal period, enumerate rotation classes of the vertices of the gain
polytope (all coordinates at a bound except possibly one). For periods 13..40
outside the exhaustive list, draw permutations with a fixed seed and rank them
by the second-order rule using the independently measured A3 tuning curve.
The ranking is frozen before measuring any B2 responses.
"""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from journal_engine import CELLS, PHASES, SHA, FullNetwork, grating

SEED = 624091
PERIOD_COUNTS = {2: 1, 3: 1, 4: 1, 5: 4, 6: 5, 7: 6, 8: 4, 9: 28,
                 10: 36, 11: 45, 12: 19, 16: 116}
FREQ = {'A': 50 * math.acos(2/3) / (2*math.pi),
        'B': 50 * math.acos(-1/3) / (2*math.pi)}
RANK_DRAWS = 2048
WEIGHTS = np.array([.5, .5, -.5, -.5])


def canon(seq):
    samples = tuple(seq)
    return min(samples[i:] + samples[:i] for i in range(len(samples)))


def vertex(p):
    # Use exact fixed-point gains in units of 1/32. Total excess is 7p.
    n_high, remain = divmod(7*p, 28)
    mid = [4 + remain] if remain else []
    return tuple([32]*n_high + mid + [4]*(p-n_high-len(mid)))


def necklaces(p):
    base = vertex(p)
    n_high = base.count(32)
    mid = next((v for v in base if 4 < v < 32), None)
    words = set()
    for high in itertools.combinations(range(p), n_high):
        slots = [j for j in range(p) if j not in high] if mid else [None]
        for j in slots:
            seq = [32 if i in high else 4 for i in range(p)]
            if mid:
                seq[j] = mid
            words.add(canon(seq))
    if len(words) != PERIOD_COUNTS[p]:
        raise RuntimeError(f'incorrect rotational count at period {p}')
    return sorted(words)


def periodic_tuning(tuning, f):
    knots = sorted((r['frequency_hz'], r['D']) for r in tuning['rows'])
    freq, response = np.asarray(knots).T
    response[[0, -1]] = 0  # odd 50-Hz-periodic continuation
    wrapped = (np.asarray(f) + 25) % 50 - 25
    return np.sign(wrapped) * np.interp(abs(wrapped), freq, response)


def ranked_words(tuning):
    rng = np.random.Generator(np.random.PCG64(SEED))
    pool = []
    for p in range(13, 41):
        if p in PERIOD_COUNTS:
            continue
        seq = vertex(p)
        words = sorted({canon(rng.permutation(seq).tolist()) for _ in range(RANK_DRAWS)})
        powers = abs(np.fft.fft(np.array(words), axis=1)/(11*p))**2
        predictions = [powers @ periodic_tuning(tuning, f + np.arange(p)*50/p)
                       / periodic_tuning(tuning, f) for f in FREQ.values()]
        pool.extend((float(a), float(b), word) for a, b, word in zip(*predictions, words))
    previous = set()
    for label, objective in [('ranked_A', lambda x: x[0]),
                             ('ranked_max', lambda x: max(x[:2]))]:
        chosen = 0
        for item in sorted(pool, key=lambda x: (objective(x), x[2])):
            word = item[2]
            if word in previous:
                continue
            previous.add(word)
            chosen += 1
            yield label, chosen, word, [item[0], item[1]]
            if chosen == 12:
                break


def schedules(tuning):
    result = []
    for p in PERIOD_COUNTS:
        for k, word in enumerate(necklaces(p), 1):
            result.append(dict(name=f'P{p:02d}_{k:03d}', origin='exhaustive',
                               period=p, gain=[x/32 for x in word], second_phase=k == 1))
    for origin, k, word, prediction in ranked_words(tuning):
        result.append(dict(name=f'{origin}_{k:02d}', origin=origin, period=len(word),
                           gain=[x/32 for x in word], second_phase=True,
                           ranking_prediction_A_B=prediction))
    assert len(result) == 290 and all(sum(s['gain'])/s['period'] == 11/32 for s in result)
    return result


def window(p):
    return p*math.ceil(272/p)


def response(traces, phases):
    cells = traces.mean(axis=1, dtype=np.float64).reshape(len(phases), 2, 4)
    directed = cells @ WEIGHTS
    d = (directed[:, 0] - directed[:, 1])/2
    return dict(phases_turns=list(phases), D_phase=d.tolist(), D=float(np.mean(d)),
                mean_cell_activity=cells.tolist())


def controls(engine, lengths):
    largest = max(lengths)
    result = {}
    for scene, f in FREQ.items():
        movie = [grating(engine.cols, f, [11/32], ph, direction, scored=largest)
                 for ph in PHASES for direction in (1, -1)]
        traces = engine.run(movie)
        for n in sorted(lengths):
            result[scene, n] = dict(scene=scene, frequency_hz=f, scored_reference_frames=n,
                                    **response(traces[:, :n], PHASES))
    return result


def run_batch(engine, part, controls_by_window):
    longest = max(window(s['period']) for s, _ in part)
    movies = []
    for s, scene in part:
        phases = PHASES if s['second_phase'] else PHASES[:1]
        movies.extend(grating(engine.cols, FREQ[scene], s['gain'], ph, di, scored=longest)
                      for ph in phases for di in (1, -1))
    traces = engine.run(movies)
    start = 0
    for s, scene in part:
        phases = PHASES if s['second_phase'] else PHASES[:1]
        end = start + 2*len(phases)
        n = window(s['period'])
        r = response(traces[start:end, :n], phases)
        ref = controls_by_window[scene, n]['D_phase'][:len(phases)]
        r.update(name=s['name'], scene=scene, frequency_hz=FREQ[scene],
                 scored_reference_frames=n, D_constant_phase=ref,
                 gain_ratio_phases=[a/b for a, b in zip(r['D_phase'], ref)])
        yield r
        start = end


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--tuning', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--threads', type=int, default=4)
    cli.add_argument('--design-only', action='store_true')
    args = cli.parse_args()
    design = schedules(json.loads(args.tuning.read_text()))
    if args.design_only:
        args.output.write_text(json.dumps(design, indent=2)+'\n')
        return
    self_path = Path(__file__)
    digest = hashlib.sha256(self_path.read_bytes() +
                            self_path.with_name('journal_engine.py').read_bytes() +
                            args.tuning.read_bytes()).hexdigest()
    progress = args.output.with_suffix('.jsonl')
    rows = {}
    if progress.exists():
        for line in progress.read_text().splitlines():
            item = json.loads(line)
            if item['code'] != digest:
                raise ValueError('Resume file belongs to a different script or tuning curve')
            r = item['row']
            rows[r['name'], r['scene']] = r
    engine = FullNetwork(args.threads)
    reference = controls(engine, {window(s['period']) for s in design})
    specs = [(s, scene) for s in design for scene in FREQ]
    remaining = [(s, scene) for s, scene in specs if (s['name'], scene) not in rows]
    while remaining:
        lanes = 0
        count = 0
        for s, _ in remaining:
            cost = 4 if s['second_phase'] else 2
            if lanes + cost > 24:
                break
            lanes += cost
            count += 1
        batch, remaining = remaining[:count], remaining[count:]
        for r in run_batch(engine, batch, reference):
            rows[r['name'], r['scene']] = r
            with progress.open('a') as fp:
                fp.write(json.dumps(dict(code=digest, row=r), allow_nan=False)+'\n')
        print(f'{len(rows)} / {len(specs)} schedule/carrier rows', flush=True)
    obj = dict(model='flow/0000/000', checkpoint_sha256=SHA, code_and_tuning_sha256=digest,
               tuning_sha256=hashlib.sha256(args.tuning.read_bytes()).hexdigest(),
               phases_turns=PHASES, cell_order=CELLS, dt_ms=10, display_hz=50,
               gray_s=1, adapt_reference_frames=136, contrast_amplitude=.37, wavelength=12,
               seed=SEED, rank_draws_per_period=RANK_DRAWS, schedules=design,
               controls=list(reference.values()), rows=[rows[s['name'], sc] for s, sc in specs])
    args.output.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
