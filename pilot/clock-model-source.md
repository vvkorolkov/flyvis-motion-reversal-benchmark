# Integration clock of the released FlyVis model

The configured training interval for `flow/0000/000` is 20 ms. The model's released metadata records its dataset interval. The FlyVis 1.2.0 training configuration sets the stepwise scheduler's starting and ending interval to 20 ms. Lappalainen et al. used 5 ms in “Circular flash stimuli” and “Moving-edge stimuli” and 10 ms for central-column responses to naturalistic Sintel scenes in “Uniform manifold approximation and projection and clustering”. In “Model training” they report that steps below 20 ms gave no qualitative improvement in task performance or in the realism of tuning predictions. Our gray-gap measurement asks whether the direction-selective readout keeps its sign as the step decreases. The released task and scheduler configurations identify the 20-ms training setting. The exported checkpoint contains the network and decoder parameters. It carries no per-update training history. [Dataset configuration](https://github.com/TuragaLab/flyvis/blob/v1.2.0/flyvis/config/task/task.yaml) · [Scheduler configuration](https://github.com/TuragaLab/flyvis/blob/v1.2.0/flyvis/config/scheduler/scheduler.yaml) · [Lappalainen et al., Nature, Methods](https://doi.org/10.1038/s41586-024-07939-3)

For the released ReLU dynamics, each Euler update uses the effective denominator `max(nodes_time_const, integration_dt)`. In checkpoint 000 this floor changes 51 of the 65 type-level time constants at 20 ms. At 10, 5, 2.5 and 1.25 ms all four calculations use the same raw time constants. Comparing these four steps therefore tests numerical refinement of the same differential equations under a fixed movie. Comparing with 20 ms also changes the effective dynamics. A separate change in display rate can change the sampled movie even at the same integration step. [State derivative](https://github.com/TuragaLab/flyvis/blob/v1.2.0/flyvis/network/dynamics.py#L169-L201) · [Euler update](https://github.com/TuragaLab/flyvis/blob/v1.2.0/flyvis/network/network.py#L352-L384)

## Released-model audit

The following JSON records values read from the public model package. Time constants are counted by checkpoint parameter (cell type), before expansion to individual neurons.

```json
{
  "flyvis_version": "1.2.0",
  "model": "flow/0000/000",
  "case_relative_to_model_results": "flow/0000/000",
  "meta_file": "_meta.yaml",
  "meta_sha256": "2aa8a9505324c82bbb4011ee2f7c375b5f8b1bddde1a5281e038baecf91fc5dd",
  "config.task.dataset.dt_s": 0.02,
  "config.network.dynamics": {"type": "PPNeuronIGRSynapses", "activation": {"type": "relu"}},
  "checkpoint_file": "chkpts/chkpt_00000",
  "checkpoint_sha256": "d0e42857e738d0315897c2d50fde9eb3fb1a3fb1f071d55dfc13d53d72bccc3f",
  "checkpoint_keys": ["network", "decoder"],
  "network.nodes_time_const": {
    "count": 65,
    "min_s": 0.01943179965019226,
    "max_s": 0.3162950873374939,
    "strictly_below_dt_by_step_ms": {"20": 51, "10": 0, "5": 0, "2.5": 0, "1.25": 0}
  }
}
```

To verify in FlyVis 1.2.0, set `FLYVIS_ROOT_DIR` to the public release root and run the block below. It reads the model's metadata and parameter tensor without running the network.

```python
import hashlib
from pathlib import Path
import torch
import yaml
from flyvis.network import NetworkView

view = NetworkView("flow/0000/000")
meta = Path(view.dir.path) / "_meta.yaml"
checkpoint = Path(view.get_checkpoint())
for path in (meta, checkpoint):
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
config = yaml.safe_load(meta.read_text())["config"]
print(config["task"]["dataset"]["dt"], config["network"]["dynamics"])
state = torch.load(checkpoint, map_location="cpu", weights_only=True)
tau = state["network"]["nodes_time_const"].flatten()
print(list(state), tau.numel(), tau.min().item(), tau.max().item())
for step_ms in (20, 10, 5, 2.5, 1.25):
    print(step_ms, (tau < step_ms / 1000).sum().item())
```

## Clock-table reconstruction

Run `python pilot/assess_clocks.py` to regenerate the development clock tables. The current table evaluates the full-range gain exponent at the same-step tuning peak. For the 20-ms, wavelength-12 case the peak is 7 Hz, between the measured contrast carriers at approximately 6.693 and 12 Hz. Linear interpolation in carrier frequency gives 0.79015. The separately measured slope at 5.5 Hz rounds to 0.82. It describes a different carrier frequency. The 5.5-Hz measurement and interpolation at 7 Hz can both be regenerated from `probe-contrast.json`. The separate official replay of the contrast series in `ensemble-driver-000-check.json` also gives 0.79015 at 7 Hz.

## Reproduce the 2.5-ms and 1.25-ms quarter-step experiments

With the released 000 checkpoint in `FLYVIS_ROOT_DIR`, the pinned CPU environment and an OpenMP-capable C compiler, run these commands from the root. Each acquisition uses the compiled full-graph evaluator. The 2.5-ms run includes all three gap luminances. The 1.25-ms run covers only the gray gap and its no-gap control. Each check initializes the released FlyVis network independently and calls its public `Network.simulate` method for the two gray-gap and two no-gap conditions, using independently generated movies with checked SHA-256 hashes. Both steps use identical display frames. Use a fresh output directory for each reproduction.

```sh
out=/path/to/new
mkdir -p "$out"
for step in 2.5 1.25; do
    python pilot/refine_quarter_step.py --dt-ms "$step" --output "$out/$step.json"
    python pilot/check_quarter_refinement.py --input "$out/$step.json" --output "$out/$step-api.json"
done
python pilot/report_brightness.py --data pilot/results/probe-brightness.json \
    --refinement "$out/2.5.json" --public-api "$out/2.5-api.json" \
    --fine-refinement "$out/1.25.json" --fine-public-api "$out/1.25-api.json" \
    --tex "$out/probe-brightness.tex"
```

Omit the four refinement and replay arguments to rebuild from the deposited files. The archived 2.5-ms measurement retains the source digest of the original fixed-step acquisition script. New runs record the digest of the parameterized version.

The acquisition stores the subtype means for each phase and mirror direction. The within-phase half-difference can therefore be recalculated from the file. The no-gap condition has 272 scored display frames. Each four-frame gap uses 288 scored display frames, covering complete cycles at the same duration as in the previous step comparisons. All conditions use the same preceding 136 display frames of adaptation and one second of gray initialization.
