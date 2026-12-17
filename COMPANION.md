# Motion direction under positive contrast modulation

This is the executable companion to Vasilii Korolkov's *Can Contrast Modulation Reverse the Estimated Direction of Rightward Motion at Two Speeds? Correlation Detectors and the FlyVis Optic Flow Model*. Run the commands below from the directory containing this file. In the arXiv source distribution that directory is `anc/`. The standalone benchmark archive has the same directory contents at its root.

The archived protocol retains the original terminology for a prospective ensemble study. The journal revision is the expanded study of checkpoint 000. P6–P11 and N2–N6 identify consecutive amendments to the rules for measuring and scoring the other networks. The private repository and REVISION-STATUS.md refer to the author's version history and registration log. Neither is needed to reproduce any result in this paper. The protocol text is preserved verbatim so its recorded digest remains verifiable.

For the full offline check, run `python3 pilot/verify_paper.py` from this directory with Python, NumPy and SciPy. In the standalone archive, provide `--paper-dir /path/to/latex` pointing at the manuscript sources for byte-for-byte comparisons.

| Scientific result | Verification command | Inputs |
| --- | --- | --- |
| Individual witnesses and the sharp two-delay minimax | `python3 benchmark/check_two_delay.py` | Detector equations and admissible gain constraints |
| First-order filter exclusion and a common reversal at longer retention | `python3 benchmark/verify_lowpass.py` | Exact filter certificate and periodic waveforms |
| Continuous interval with individual but no shared reversal | `python3 benchmark/map_certificates.py --interval` | Rational bounds for the whole interval |
| Feasibility map and upper bound on slow-grating reversal magnitude | `python3 benchmark/feasibility_map.py` and `python3 benchmark/band_amplitude.py` | Archived witnesses, rational certificates |
| Direction encoded in the retinal pixels | `python3 pilot/verify_grating_phase.py` | Stored stimulus luminances |
| Direction measured by the trained network | `python3 pilot/check_results.py` | Stored T4/T5 responses, phase/direction pairs and controls |
| Contrast slopes and errors of the amplitude predictors | `python3 pilot/report_summary.py --tex summary-values.tex` | Archived single-tone, smooth modulation and component responses |
| Gray-interval result including the 2.5-ms and 1.25-ms updates | `python3 pilot/report_brightness.py --data pilot/results/probe-brightness.json --tex gray-gap.tex` | Subtype means and independent public-API replays |
| Fly behavior and model comparison | `python3 pilot/report_fly_comparison.py --tex comparison.tex` | Published fly observations and checkpoint 000 phase pairs |

The archive includes the measurements needed to reproduce the paper without downloading network weights. Use Python 3.10 or later, NumPy and SciPy for the full verification. The original two-delay and first-order checks use the Python standard library. The [analytic guide](benchmark/README.md) and [FlyVis guide](pilot/README.md) describe the available data, computational dependencies and acquisition commands. [Model and clock provenance](pilot/clock-model-source.md) identifies the official model, release configuration and independent clock checks.

The unit of neural observation in the paper is one trained network, FlyVis checkpoint 000. Mirror presentations, starting phases and time steps are repeated conditions of that same network. The [separate ensemble design](pilot/protocol.md) is supplied for provenance. It contributes no additional measured networks to this article.

## License

The author's original software is available under MIT and the original benchmark data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [LICENSE](LICENSE) for the scope and attribution. The manuscript, FlyVis weights and third-party materials are excluded.
