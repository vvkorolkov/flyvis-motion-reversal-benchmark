# Can Contrast Modulation Reverse the Estimated Direction of Rightward Motion at Two Speeds?

**Correlation Detectors and the FlyVis Optic Flow Model**  
[Vasilii Korolkov](https://orcid.org/0009-0003-3605-0392) · 16 December 2026

[Paper (PDF)](motion-reversal-preprint.pdf) · [LaTeX](paper/main.tex) · [Reproduction guide](COMPANION.md) · [Pilot scores](pilot/results/scores.csv) · [License](LICENSE)

A grating keeps moving right while its contrast varies. Can a single waveform make a detector report leftward motion at two different speeds?

For the two-delay detector, each speed admits its own reversal. For every shared admissible gain, at least one normalized response is at least 72/121. This bound is sharp. A first-order filter also excludes a shared reversal over the certified retention interval 0.859–0.861. At retention 0.95 a 13-frame waveform reverses both estimates.

The FlyVis experiment measures a horizontal T4/T5 population signal in **one pretrained network**, checkpoint `flow/0000/000`. The sign stayed positive at both starting phases for all 18 in-band sinusoidal modulations at the configured 20 ms update. In a separate apparent-motion experiment, the response after an 80 ms gray interval was negative at 20 ms and positive at both 2.5 and 1.25 ms. The other 49 networks have no measurements in this study.

## Reproduce the results

Use Python 3.10 or later with NumPy and SciPy. From the repository root, run the following command to verify the analytical certificates and regenerate the paper’s quantitative comparisons, tables and figures from archived inputs. This check runs offline without model weights.

```sh
python3 pilot/verify_paper.py
```

For a shorter check, run `python3 benchmark/verify_lowpass.py` with the Python standard library or `python3 pilot/check_results.py` with NumPy. To rebuild the manuscript, run `pdflatex main.tex` three times from [paper/](paper/).

| Directory | Contents |
| --- | --- |
| [benchmark/](benchmark/README.md) | Pixel scorer, synthetic gratings, exact certificates and signed-gain controls |
| [pilot/](pilot/README.md) | Retinal stimuli, saved responses, independent replay comparisons and analysis scripts |
| [pilot/results/](pilot/results/) | Per-frame arrays, pilot tables and measurements for the expanded experiments |
| [pilot/predictions/](pilot/predictions/) | Forecasts for a separate prospective study |
| [paper/](paper/main.tex) | LaTeX source, tables, TikZ figures and references |

The [frozen pilot protocol](pilot/protocol-000-original.md) describes the initial experiment. The [extended protocol](pilot/protocol.md) records follow-up plans. See [analytical calibration](benchmark/PROVENANCE.md) and [model and integration settings](pilot/clock-model-source.md) for the provenance of the inputs.

## Citation and reuse

Korolkov, Vasilii (2026). *Can Contrast Modulation Reverse the Estimated Direction of Rightward Motion at Two Speeds? Correlation Detectors and the FlyVis Optic Flow Model*. Preprint.

The original software is available under MIT. The original benchmark data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [license](LICENSE) defines the scope and attribution. These terms exclude the manuscript, third-party material and FlyVis weights.
