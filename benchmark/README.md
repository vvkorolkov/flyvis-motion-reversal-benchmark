# Reproducing the correlation-detector results

Use Python 3.10 or later. The calculations and verifier use the standard library. From this directory:

```sh
python3 motion.py audit
python3 certify.py
python3 verify_transfer.py
python3 verify_spectral.py
python3 verify_lowpass.py
```

## Scoring waveforms

`motion.py score` evaluates the six built-in schedules on the two-delay detector. Enter an arbitrary positive periodic schedule in [1/8, 1] with mean 11/32 using comma-separated exact numbers. Pass `--signed` to use the larger [-1,1] class. The scorer checks the mean; the energy cap in the signed theorem is an additional condition, and each score row reports mean-square gain. To cross-evaluate several candidates, run the scorer once per waveform; each invocation scores the same waveform on both gratings. Examples:

```sh
python3 motion.py score --gain 1,1,1/8,1/8,1/8,1/8,1/8,1/8
python3 motion.py score --gain 25/32,1/8,1/8
python3 motion.py score --signed --gain=-1/8,27/64,27/64,27/64,27/64,27/64,27/64
```

The ring has 80 pixels, wavelength 16 pixels, and delays three and four. The first example yields +72/121 on both speeds. For custom schedules the scorer uses whole gain cycles covering at least 56 scored frames plus four frames of real prehistory. For periods dividing 56 it reads the original binary64 calibration arrays. Other periods use newly evaluated ideal carriers of the required length. Output includes frame-based raw and normalized responses, analytic predictions, extrema and window length.

## Fixtures and proofs

`data/gratings.json` contains method and binary64 carrier samples. `data/scores.csv` is the frame-level calibration panel. `data/checks.json` records SHA-256 and direction/phase checks. To regenerate, run `python3 motion.py generate --data fresh-data`; then `python3 motion.py audit --data fresh-data`. Floating-point trigonometry may vary in the last bits across platforms.

`certify.py` separately checks rational two-delay identities and the eight-frame bound on the archived binary64 fields; its reference output is `data/certificate.json`. `verify_transfer.py` checks the delay-weight boundaries and long-period construction. `verify_spectral.py` checks the signed period-seven witness, a simple rational lower bound, and the sharp period-eight optimum in the quadratic field. `verify_lowpass.py` checks the first-order filter certificate over all periods and the individual and shared examples, including the longer analytic amplitude controls. `make_theory_figure.py` generates the manuscript's vector figure. The neighboring `pilot/` directory contains the separate FlyVis measurements.

`MANIFEST.sha256` covers the files in this analytical companion, excluding the manifest itself. Run `shasum -a 256 -c MANIFEST.sha256` from here.

## Journal revision (A1–A2)

The parameter maps use Python 3.10+ and NumPy for candidate ranking. Positive or negative signs entering the feasibility classification are checked with exact rational arithmetic or conservative enclosures. No FlyVis installation is required. From the repository root:

```sh
python3 benchmark/check_two_delay.py
python3 benchmark/map_search.py --verify benchmark/data/map-witnesses.json
python3 benchmark/map_certificates.py --interval
python3 benchmark/certify.py --map
```

To regenerate every new plot input, run the following from the repository root. The direct score verification works with deposited waveforms even if a numerical search on another machine breaks a near tie differently.

```sh
python3 benchmark/map_search.py --output benchmark/data/map-witnesses.json
python3 benchmark/block_witnesses.py > benchmark/data/block-witnesses.json
python3 benchmark/map_individual.py --output benchmark/data/carrier-map.json
python3 benchmark/check_pair_sensitivity.py > benchmark/data/pair-sensitivity.json
python3 benchmark/certify.py --map > benchmark/data/joint-map.json
python3 benchmark/make_theory_figure.py > paper/theory-figure.tex
```

The joint map distinguishes proofs, finite witnesses and unknowns. The one-flash calculations use their actual mean, explicitly different from the fixed-mean map.

## A3 — certificates for measured tuning

From the repository root with NumPy installed, run `python3 benchmark/certify.py --method-report` to replay the exact original and rediscovered certificates and their finite upper comparison. To propose another dual with a SciPy/HiGHS installation run `python3 benchmark/certify.py --discover-dual 2048`. The runtime verifies the returned rational multipliers on the entire modulation-frequency interval.

For measured tuning, pass a JSON/CSV table with `frequency_hz` and `D`, the display rate and the positive-control carrier. For example, run `python3 benchmark/certify.py --tuning pilot/results/journal-tuning.json --display-hz 50 --carrier-hz 6.693011820030751`. The certificate is conditional on the specified odd periodic piecewise-linear tuning curve of a second-order detector. The network that produced its calibration knots can be nonlinear.

`feasibility_map.py` verifies the individual and joint classifications from the saved word inequalities and pulse-train witnesses in `data/feasibility-proofs.json`. Run `python3 benchmark/feasibility_map.py --output map-check.json` and compare with `benchmark/data/feasibility-map.json`. The optional `--discover` repeats the numerical search using SciPy. `python3 benchmark/witness_spacing.py --output spacing.json` computes the per-floor onset spacings in the paper. The map records certificates separately from explicit finite waveforms. A search for a witness cannot certify exclusion.

`python3 benchmark/band_amplitude.py --output amplitude.json` verifies the uniform slow-carrier magnitude bound directly from `data/amplitude-dual.json` using rational arithmetic. The optional `--discover` proposes replacement coefficients with SciPy. The checked score and conservative percentage are in `data/band-amplitude.json`.
