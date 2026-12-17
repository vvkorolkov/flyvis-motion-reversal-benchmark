# FlyVis transfer pilot

This directory contains a deterministic experiment on official pretrained FlyVis network `flow/0000/000`. It tests seven fixed temporal gain waveforms against two drifting sinusoidal gratings on a model retina. A separate slow grating sets the coordinate orientation. The protocol was frozen before model-activity measurements.

The archived protocol retains the original terminology for a prospective ensemble study. The journal revision is the expanded study of checkpoint 000. P6–P11 and N2–N6 identify consecutive amendments to the rules for measuring and scoring the other networks. The private repository and REVISION-STATUS.md refer to the author's version history and registration log. Neither is needed to reproduce any result in this paper. The protocol text is preserved verbatim so its recorded digest remains verifiable.

## Files

- [The frozen pilot protocol](protocol-000-original.md) defines the model, physical time step, carrier frequencies, two phases, mirrored inputs and interpretation rules. Its SHA-256 is recorded in [run_pilot.py](run_pilot.py). [The extended protocol](protocol.md) includes the separate ensemble design.
- [run_pilot.py](run_pilot.py) generates fresh inputs, loads the checkpoint, integrates the FlyVis model, and records the readouts. [check_results.py](check_results.py) checks the deposited results and calculates the reported scores.
- [results/stimuli.npz](results/stimuli.npz) stores per-frame float32 retinal luminance for every condition, including the 136-frame moving adaptation prefix. The axes are phase/direction batch, display frame, horizontal column. Use `v_columns` to expand each of the 31 column luminances to all retinal locations with that axial coordinate. Uniform gray prehistory has value 0.5 and is generated separately.
- [results/responses.npz](results/responses.npz) stores cell-type means on each scored display frame. The axes are phase/direction batch, scored frame, cell type. Each frame averages two 10-ms integration steps. A batch has four entries in the order right and left at 0.137 turns, then right and left at 0.419 turns. Cell order is T4b, T5b, T4a, T5a. Raw membrane activities are float32. [results/run.json](results/run.json) records the hashes, cell count, gain vectors and software versions.
- [results/scores.csv](results/scores.csv) and [results/means.csv](results/means.csv) give the derived measurements. [Signed traces](results/signed_readouts.npz) store the derived opponent readout for every scored frame. The two fixed phases measure sensitivity to starting phase.

[verify_public_api.py](verify_public_api.py) independently replays the entire rightward A/P136 condition at phase 0.137 using the public FlyVis simulation API. All 272 scored frames and four population means agreed exactly with the deposited batch. [Verification output](results/public-api-check.json).

## Reproduction

A fresh virtual environment with the versions in [environment-linux-cpu.txt](environment-linux-cpu.txt) was used on Linux x86-64, Python 3.10.12. The following example uses uv on a CPU host. Run commands from this directory. Set the data root to a location with space for the package's derived connectome arrays.

```sh
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python --torch-backend=cpu -r environment-linux-cpu.txt
export FLYVIS_ROOT_DIR="$PWD/flyvis-data"
export CUDA_VISIBLE_DEVICES=""
export MPLBACKEND=Agg
export OPENBLAS_NUM_THREADS=1
.venv/bin/flyvis download-pretrained
.venv/bin/python run_pilot.py --threads 4 --output independent-run
.venv/bin/python check_results.py --results independent-run --write
.venv/bin/python check_results.py --results independent-run
.venv/bin/python verify_public_api.py independent-run
```

The official loader downloads an ensemble. The pilot uses only checkpoint `results/flow/0000/000/chkpts/chkpt_00000`, verified against SHA-256 `d0e42857e738d0315897c2d50fde9eb3fb1a3fb1f071d55dfc13d53d72bccc3f`. The archive `results_pretrained_models.zip` distributed by the authors has SHA-256 `71c78d4070556a536b13b23ee3139cd2788aa2a9d07d430a223b4edead281db1`. Reproduction can also extract that individual model directory from this verified archive into the chosen data root. A CPU gives a direct match to the reported implementation. Different numerical backends can introduce small floating-point differences.

The generator produces retinal luminances directly from the analytic waveforms without external stimuli, evaluation data or model tuning. The period-13 control uses the shared waveform checked by [the first-order verifier](../benchmark/verify_lowpass.py). The upstream authors separately distribute the pretrained ensemble and software under MIT terms. [FlyVis installation and models](https://turagalab.github.io/flyvis/install/) · [Official FlyVis repository](https://github.com/TuragaLab/flyvis) · [Lappalainen et al., Nature (2024)](https://doi.org/10.1038/s41586-024-07939-3).

## Single-checkpoint calibration for the journal revision

In the same Linux environment and model root as the pilot, run `python measure_tuning.py --pilot-reference results --output journal-tuning-rerun.json`. A C compiler with OpenMP is required. The CPU evaluator uses all checkpoint nodes and edges and first replays a deposited four-subtype time series. The JSON lists the frequencies, both phase-specific mirror differences, cell means, acquisition settings and validation error. No other ensemble member enters this calibration.

### Spectra of the six pilot waveforms

From the repository root, run `python3 pilot/make_sideband_figure.py --tex paper/sideband-figure.tex --json pilot/results/sideband-panel.json`. This uses the independent constant-gain tuning curve of checkpoint 000, each waveform's discrete Fourier power and the released mirror differences. The output gives every signed spectral contribution, its sum, and both phase measurements so that errors in sign and amplitude can be checked separately.

## Numerical model and prospective inclusion rules

[Clock documentation](clock-model-source.md) gives the released configuration, parameter checks and public implementation. The [protocol](protocol.md) defines the primary model clock, spectral band, control strength and divergence screen. The [initial pilot](protocol-000-original.md) retains its original scoring rules.

From the repository root in the FlyVis environment, run `python pilot/measure_clocks.py --reference pilot/results --output independent-run/clock-sensitivity.json` to generate the principal clock comparison. The output records the two directional means of each of four cell types for each phase, both phase-specific mirror differences, the matched control and provenance for each row. The 100-Hz duplicate verifies identical input frames across clocks. The native 100-Hz experiment advances the carrier at every new sample. The 20-ms model cannot process distinct 100-Hz samples one by one without changing its update rule.

Run `python pilot/measure_clocks_inband.py --output independent-run/clock-inband-100.json` for the 100-Hz in-band control sweep and `python pilot/refine_clock.py --output independent-run/refinement-2p5ms.json` for the four 2.5-ms probe/control pairs. After acquisition, `python pilot/assess_clocks.py --measurements independent-run/clock-sensitivity.json --inband-100 independent-run/clock-inband-100.json --refinement independent-run/refinement-2p5ms.json --tex independent-run/clock-sensitivity.tex` rebuilds the manuscript tables and verifies each signed response from the measured subtype means.

## Sign and amplitude prediction on new gains

The panel generator tests the six archived gains at three carriers and adds smooth, frequency-limited modulations at two depths. The sweep generator enumerates one representative for every cyclic rotation class of a fixed-mean vertex at each chosen period. It selects 24 further gains using only spectral scores calculated from the constant-gain tuning experiment. The high-contrast positions for the ranked candidates are set before measuring their modulated responses. The primary first-phase sweep and its smaller two-phase subset have different denominators; the release records them per row.

From the repository root, run the following in the FlyVis environment with the released 000 weights available:

```sh
python pilot/measure_spectral_panel.py --clocks pilot/results/clock-sensitivity.json --output independent-run/spectral-panel.json
python pilot/sweep_gains.py --tuning pilot/results/journal-tuning.json --output independent-run/gain-sweep.json
```

To reproduce just the 290 waveform definitions from the measured tuning curve use the sweep command with `--design-only`. The generator verifies the exact rotation-class count at every exhaustive period. The full sweep reuses its own constant-gain controls, with each score evaluated over the same number of frames as its candidate.

`python pilot/assess_sweep.py` rebuilds the pilot and sweep scatterplots, compares the sign with measurements, and recalculates raw responses from the subtype means. Its default input is the released result directory. Changing the nominal period can repeat a shorter waveform, so the analysis reports the number of distinct fundamental cycles alongside the nominal schedule count.

## Contrast, component and brightness probes

Each experiment uses two mirrored directions at each of two phases on checkpoint 000, with a 50-Hz display. The raw records retain subtype means, phase, wavelength, integration step and stimulus definition. The contrast probe uses eight gains at five carrier frequencies. The component probe measures the carrier, the individual sidebands, their pairs and their sum. The brightness probe includes a contrast/luminance comparison, isolated grating frames in uniform backgrounds, and quarter-cycle displacements separated by uniform frames. A further two-by-two experiment independently changes the steady luminance and zero-mean flicker at a fixed grating amplitude.

```sh
python pilot/probe_contrast.py measure --clocks pilot/results/clock-sensitivity.json --output independent-run/probe-contrast.json
python pilot/probe_components.py --output independent-run/probe-components.json
python pilot/probe_brightness.py measure --clocks pilot/results/clock-sensitivity.json --output independent-run/probe-brightness.json
python pilot/brightness_factorial.py --output independent-run/brightness-factorial.json
```

The three step sizes are 5, 10 and 20 ms. The wavelength is 12 or 16 projected retinal columns per cycle. The two-by-two control uses wavelength 12 and steps 10 and 20 ms. Run the clocks experiment first when reproducing everything from model weights.

The corresponding analysis commands are below. `report_components.py` reads both clock calibrations and the contrast probe in the same result directory, verifies the measured subtype means and writes `component-interactions.json` next to the raw files.

```sh
python pilot/report_contrast.py --input pilot/results/probe-contrast.json --tex paper/probe-contrast.tex
python pilot/report_components.py --results pilot/results --tex paper/probe-components.tex
python pilot/report_brightness.py --data pilot/results/probe-brightness.json --tex paper/probe-brightness.tex
python pilot/report_brightness_factorial.py
```

## Held-out predictions and perturbation of the model rectifier

`python pilot/accuracy_tolerance.py` checks the joint sign and amplitude criterion in both phases. `python pilot/compare_models.py` reports held-out performance of spectral and fitted models, recording membership of the training folds. `python pilot/test_interactions.py --input pilot/results/probe-brightness.json --json pilot/results/interaction-validation.json --tex paper/interaction-validation.tex` evaluates quarter-step responses at held-out wavelengths and delays. `python pilot/ablate_synapse.py --output independent-run/synapse-ablation.json` re-runs 000 with intact, leaky and gray-state linearized synaptic transmission.

Use `python pilot/report_synapse.py --results pilot/results --tex paper/synapse-ablation.tex` to verify the unmodified arm against the original B3 trials, tabulate control quality and generate the intervention section.

## Quarter-cycle refinement and comparison with fly behavior

The 1.25-ms measurements use checkpoint 000 only. To repeat them in the FlyVis environment, run the following commands from the companion root with an existing output directory named independent-run.

~~~sh
python pilot/refine_quarter_step.py --dt-ms 1.25 --output independent-run/quarter-refinement-1p25ms.json
python pilot/check_quarter_refinement.py --input independent-run/quarter-refinement-1p25ms.json --output independent-run/quarter-refinement-1p25ms-public-api.json
~~~

To reproduce the discussion table without weights, run
~~~sh
python pilot/report_fly_comparison.py --tex independent-run/fly-comparison.tex
~~~
The fly observations are qualitative summaries from Wu, Gou and Clark (2026), Figures 1 and 5. All network percentages come from the archived phase pairs in results/probe-brightness.json. They are signed percentages of the matched no-gap control.

## Prospective prediction freeze

The registration and scoring order are in [protocol.md](protocol.md). The source files in `predictions/` are forecast data. To reproduce from the development data without running FlyVis, run `python pilot/preregister_predictions.py` and `python pilot/preregister_probes.py` from the root. Use `python pilot/preregister_predictions.py --expand --count` to verify the full design size. Use `python pilot/preregister_predictions.py --expand --model 017 --phase .631 --csv reference-017.csv` to materialize one set of reference rows. The emitted row count includes each candidate and its two controls for each readout. Distinct trial counts are smaller because many controls can share the same movie and every model presentation supplies multiple readouts.

The reference file factors identical forecast values across the model and phase axes. The measured outcomes retain all phases. For conditional forecasts in C2, input only the future unmodulated tuning measurements in the frozen format and write the conditioned CSV before evaluating the corresponding modulated stimuli. The two uncalibrated references for rectified and flow outputs are scaled shape proxies. The registration states this explicitly in their units and semantics.

The amended design lists the exact conditions for the paired absolute-error comparison under `c2_primary_mae`. Run `python pilot/test_c2_endpoint.py` to check the decision rule on synthetic rows. After acquisition, score the frozen conditional predictions and the measured opponent responses with `python pilot/c2_endpoint.py --predictions conditional.csv --observations opponent.csv --audit-report audited-units.json --output score.json`. The module docstring specifies the observation columns and units. The summary retains unavailable networks in the 49-member denominator.

The prospective ensemble study requires a dated registration receipt before calibration. The amendment receipt script operates on the author's Git history. Reproducing the checkpoint 000 results requires only the archived files.

## Final pre-acquisition checks (P6–P11 and N2–N6)

Run `python3 pilot/test_c3_endpoint.py` and `python3 pilot/test_acquisition_attempts.py` along with the P1 test above. They require only synthetic measurements and the frozen forecast data. The P1 tests also check calibrated peak selection using NumPy. For eventual C3 scoring, supply the probe tables and the native unmodulated calibration tables for the same models and steps. For example, run `python3 pilot/c3_endpoint.py --observations probes.csv --controls native-calibration-*ms.csv --audit-report audited-units.json --output scores.json` from the repository root, substituting the paths to the exported files. The scorer reconstructs orientation, normalization and peak frequency from these controls. A reported peak outside the registered grid or a disagreement with the curve raises an error. Its module docstring specifies the long-format table and units. Each signed mirror difference enters in its native orientation; the scorer applies the setting's calibrated sign. Preserve the four 2-Hz calibration rows and terminal acquisition statuses. Report provisional output as such.

Reconcile the frozen unit plan, every attempt and the scored observations before releasing an endpoint result. The plan and event schema are in `pilot/acquisition_attempts.py`. Run `python3 pilot/acquisition_attempts.py --plan plan.json --journal attempts.json --output audited-units.json` to generate the final report. Pass it to each scorer with `--audit-report`. Repeat this flag for each model when combining reports. The scorers check each observation's unit ID, status, number of attempts and applicable reason. Technical interruptions require resumption with identical inputs. Record terminally blocked dependent presentations in the ledger with count zero and a reference to the prerequisite. The C3 probe table omits unpresented dependent observations. Store the ledger and exported scoring inputs with the result.

## Prospective acquisition and development replay

`measure_ensemble.py` takes one official checkpoint ID and an output directory for both stages. It presents the same generated retinal movies to the seven registered readouts. The engine uses FlyVis 1.2.0 on CPU and its public `Network.simulate` API. Each candidate retains the mean output from each mirrored presentation before the directional difference is computed. Stage C2 writes `conditional.csv` and its timestamped digest before the first modulated presentation. Stage C3 uses the per-model C2 completion record. For arguments and output metadata, see `python pilot/measure_ensemble.py --help`. The acquisition entry point checks the registered protocol, recorded public receipt and attested implementation before loading a checkpoint. The SQLite table `units` stores each input specification, the per-presentation native readout means in phase-major right/left order and the attempt count. The exported journal records the corresponding unit IDs, UTC times and outcomes. Each attempt records its actual host, thread count, independent lane batch size, temporal chunk size and checkout. To resume on another compatible CPU host, finish or stop the previous process and copy the closed per-model output directory with its SQLite ledger. Reuse the directory and the registered inputs. The resource options are `--threads`, `--lane-batch-size` (1–8) and `--chunk-frames`. Preserve `native-calibration-<step>ms.csv` for the original acquisition status of every calibration and `controls-<step>ms.csv` for the effective inputs to the conditional forecast.

The development verification entry point accepts only checkpoint 000. It can run independently of prospective acquisition. In the existing FlyVis CPU environment, with `FLYVIS_ROOT_DIR` set to its data root, use:

```sh
python pilot/verify_ensemble_000.py --work independent-run/000-replay --output independent-run/000-replay/check.json
```

It compares the two archived phases at wavelength 12 on the 5-, 10- and 20-ms updates. The 24 in-band tuning frequencies are presented independently before locating the maximum. The contrast series spans eight gains at each of four archived in-band frequencies. The gray-gap comparison covers the no-gap reference and 40-, 80- and 160-ms gaps. The development check uses the two phases that have stored comparators. The four prospective phases and each setting's calibrated carrier frequencies are defined in the protocol and covered by synthetic acquisition tests. Test startup, journal handling, recovery, chronological prediction freezing and score exports without model weights with `python pilot/test_measure_ensemble.py`; use `python pilot/test_ensemble_engine.py` for per-lane screening, window and state-carry checks.

To recompute the published development comparison from the compact measured rows, run `python pilot/report_ensemble_000.py --rows pilot/results/ensemble-driver-000-rows.jsonl.gz --output independent-run/000-replay/check-from-rows.json` with an existing output directory. The resulting report compares the new and archived peaks, exponents and phase-matched gray-gap ratios, including the slopes used in the frozen forecasts.

The [retry check on 000](verify_retry_000.py) replays a deposited 7-Hz unmodulated grating with two combinations of CPU thread count, phase/mirror batch size and temporal chunk size. Run `python pilot/verify_retry_000.py` in the same FlyVis environment to reproduce the [native readout differences](results/retry-portability-000.json).

To reproduce the stimulus-only direction check, run `python pilot/verify_grating_phase.py` with NumPy. It reads the archived luminance arrays, extracts the spatial phase on twelve columns and checks every adjacent frame pair against the known signed drift. The optional `--tex` path writes the numerical values used in the paper.
