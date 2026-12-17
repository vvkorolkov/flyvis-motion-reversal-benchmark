# Analytical calibration provenance

This calibration was constructed for Vasilii Korolkov's independent motion-reversal study. The binary64 synthetic carrier arrays and their reference scores were generated on 4 December 2026 and have been retained byte-for-byte. The first revision on 5 December 2026 adds an arbitrary-period input path, exact spectral and temporal-filter verifiers and a new vector figure.

The two-delay construction starts from integer spatial and temporal indices, specified cosine frequencies and phases, and a spatial wavelength. It uses no external images or pretrained weights. The two candidate scenes share all parameters except temporal frequency and phase. Output arrays, measured responses, phase controls, and rational checks are documented in the README.

The two explicit constructions have independent checks. `verify_lowpass.py` evaluates the thirteen-frame shared reversal at retention 0.95. `verify_spectral.py` checks the sharp eight-frame signed bound and its attaining waveform. The all-period 0.86 filter certificate and longer individual witnesses were developed in the follow-up. The vector figure is generated from named analytic waveforms and the detector equations.

The new model pilot is documented separately in ../pilot/protocol.md. Its source is a fresh analytic retinal generator and public FlyVis pretrained parameters. The archived two-delay stimulus data were not input to FlyVis. This record describes material provenance and does not establish priority over other published constructions.
