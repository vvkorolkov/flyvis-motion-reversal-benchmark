"""Official CPU FlyVis 1.2.0 acquisition backend for the registered motion stimuli.

Each lane is one movie. The caller supplies the complete 50-Hz luminance series
(including adaptation) in sorted retinal v coordinates. Output means stay in
native units and lane order so both mirror means remain individually auditable.
"""
from hashlib import sha256
from importlib.metadata import version
import math
from pathlib import Path

import numpy as np

from eligibility import MAX_CONTROL_ACTIVITY
from prospective_readouts import CELL_TYPES, KEYS, cellular_series, central_cells, flow_decoder, flow_series


def file_digest(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for piece in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(piece)
    return digest.hexdigest()


def screen_chunk(status, traces, first_update, held, adapt_frames):
    """Screen each lane's *unrectified subtype means* at every Euler update."""
    for lane, record in enumerate(status):
        values = traces[lane]
        finite = np.isfinite(values)
        if finite.any():
            peak = float(np.max(np.abs(values[finite])))
            prior = record["max_abs_activity"]
            record["max_abs_activity"] = peak if prior is None else max(peak, prior)
        unsafe = ~finite | (np.abs(values) > MAX_CONTROL_ACTIVITY)
        if record["stable"] and unsafe.any():
            local, cell = np.argwhere(unsafe)[0]
            update = first_update + int(local)
            record.update(stable=False,
                          reason="unstable" if finite[local, cell] else "nonfinite",
                          first_bad_update=update, first_bad_cell=CELL_TYPES[cell],
                          stage="gray" if update == 0 else
                                "adaptation" if update <= held * adapt_frames else "scored")


class EnsembleEngine:
    """One strictly recovered released network and its identically keyed flow head."""

    def __init__(self, model_id, *, threads=2, chunk_frames=8, include_flow=True):
        if model_id not in {f"{i:03d}" for i in range(50)}:
            raise ValueError("Expected an official three-digit checkpoint ID from 000 through 049")
        if not all(type(v) is int and v > 0 for v in (threads, chunk_frames)):
            raise ValueError("threads and chunk_frames must be positive integers")
        if version("flyvis") != "1.2.0":
            raise RuntimeError("The frozen simulator requires flyvis==1.2.0")
        import flyvis
        import torch
        from flyvis.network import NetworkView
        from flyvis.utils.chkpt_utils import get_from_state_dict

        if flyvis.device.type != "cpu":
            raise RuntimeError("The frozen acquisition backend requires FlyVis CPU")
        torch.set_num_threads(threads)
        model = f"flow/0000/{model_id}"
        view = NetworkView(model)
        checkpoint = view.get_checkpoint("best")
        if checkpoint is None:
            raise FileNotFoundError(f"Missing best checkpoint for {model}")
        checkpoint = Path(checkpoint)
        self.net = view.init_network(checkpoint="best").cpu().eval()
        weights = get_from_state_dict(checkpoint, "network")
        if not weights:
            raise ValueError(f"Missing trained network weights for {model}")
        self.net.load_state_dict(weights, strict=True)
        self.net.clamp()
        nodes = self.net.connectome.nodes
        u, v = nodes.u[:].astype(int), nodes.v[:].astype(int)
        self.groups = central_cells(nodes.type[:], u, v)
        phot = np.asarray(self.net.stimulus.input_index)
        if phot.shape != (8, 721) or not np.all(v[phot] == v[phot[0]][None, :]):
            raise ValueError("Unexpected retinal coordinates")
        self.columns, self.input_index = np.unique(v[phot[0]], return_inverse=True)
        self.extent = int(np.maximum.reduce([abs(u), abs(v), abs(u + v)]).max())
        self.decoder = None
        self.readout_errors = {}
        if include_flow:
            try:
                self.decoder = flow_decoder(view)
            except (KeyError, ValueError) as err:
                self.readout_errors["flow_x"] = str(err)
            except RuntimeError as err:
                # Strict parameter mismatches exclude the head. Resource failures must retry.
                if "load" not in str(err).lower() or "state_dict" not in str(err).lower():
                    raise
                self.readout_errors["flow_x"] = str(err)
        self.chunk_frames = chunk_frames
        self.include_flow = include_flow
        self.gray = {}
        self.provenance = dict(model=model, checkpoint=checkpoint.name,
                               checkpoint_sha256=file_digest(checkpoint),
                               simulator="flyvis.network.Network.simulate", device="cpu",
                               flyvis=version("flyvis"), torch=str(torch.__version__),
                               numpy=np.__version__, threads=threads, chunk_frames=chunk_frames,
                               display_hz=50, gray_seconds=1, input_dtype="float32",
                               reduction_dtype="float64", flow_requested=include_flow,
                               connectome_sha256=file_digest(flyvis.connectome_file),
                               model_config_sha256=file_digest(Path(view.dir.path) / "_meta.yaml"),
                               decoder_config=view.dir.config.task.decoder.to_dict(),
                               backend_sha256=file_digest(__file__))

    def measure(self, movies, dt_ms, *, adapt_frames=136):
        import torch

        movies = np.asarray(movies, dtype=np.float32)
        if (movies.ndim != 3 or not movies.shape[0] or movies.shape[2] != len(self.columns)
                or type(adapt_frames) is not int or not 0 <= adapt_frames < movies.shape[1]
                or dt_ms not in (5, 10, 20)):
            raise ValueError("Invalid lane, frame, column, adaptation window or integration step")
        if not np.isfinite(movies).all() or np.min(movies) < 0 or np.max(movies) > 1:
            raise ValueError("Expected finite display luminance in [0,1]")
        batch, nframes, _ = movies.shape
        held = int(20 / dt_ms)
        dt = dt_ms / 1000
        scored = (nframes - adapt_frames) * held
        status = [dict(stable=True, reason=None, first_bad_update=None, first_bad_cell=None,
                       max_abs_activity=None, stage=None) for _ in range(batch)]
        keys = KEYS if self.include_flow else KEYS[:-1]
        errors = self.readout_errors.copy()
        sums = {key: np.zeros(batch, dtype=np.float64) for key in keys}
        with torch.inference_mode(), np.errstate(invalid="ignore", over="ignore"):
            if (batch, dt_ms) not in self.gray:
                self.gray[batch, dt_ms] = self.net.steady_state(1.0, dt, batch)
            state = self.gray[batch, dt_ms]
            initial = cellular_series(state.nodes.activity.numpy()[:, None, :], self.groups)
            screen_chunk(status, np.stack([initial[k] for k in CELL_TYPES], axis=-1), 0, held, adapt_frames)
            for start in range(0, nframes, self.chunk_frames):
                stop = min(start + self.chunk_frames, nframes)
                frames = np.take(movies[:, start:stop], self.input_index, axis=2)
                movie = torch.from_numpy(frames).repeat_interleave(held, dim=1).unsqueeze(2)
                states = self.net.simulate(movie, dt=dt, initial_state=state, as_states=True)
                state = states[-1]
                activity = torch.stack([s.nodes.activity for s in states], dim=1).numpy()
                del states
                channels = cellular_series(activity, self.groups)
                screen_chunk(status, np.stack([channels[k] for k in CELL_TYPES], axis=-1),
                             start * held + 1, held, adapt_frames)
                first = max(0, (adapt_frames - start) * held)
                if first >= activity.shape[1]:
                    continue
                for key, values in channels.items():
                    sums[key] += values[:, first:].sum(axis=1, dtype=np.float64)
                if self.decoder is not None and "flow_x" not in errors:
                    try:
                        flow = flow_series(activity[:, first:], self.decoder, self.extent)
                    except ValueError as err:
                        errors["flow_x"] = str(err)
                    else:
                        sums["flow_x"] += flow.sum(axis=1, dtype=np.float64)
        means = {key: [float(x) if key not in errors and math.isfinite(x) else None
                       for x in total / scored] for key, total in sums.items()}
        return dict(means=means, stability=status, scored_updates=scored, readout_errors=errors)
