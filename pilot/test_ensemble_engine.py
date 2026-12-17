"""Offline boundary checks for the acquisition backend. No weights or FlyVis runs."""
import importlib.util
import unittest
from types import SimpleNamespace

import numpy as np

from ensemble_engine import EnsembleEngine, screen_chunk


class EngineTest(unittest.TestCase):
    def test_stability_records_first_subtype_and_window_for_each_lane(self):
        lanes = [dict(stable=True, max_abs_activity=None) for _ in range(3)]
        traces = np.zeros((3, 4, 4))
        traces[0, 1, 3] = np.nan
        traces[0, 3, 0] = 128
        traces[1, 2, 1] = -100.01
        traces[2, 1, 0] = 100
        screen_chunk(lanes, traces, first_update=1, held=2, adapt_frames=1)
        self.assertEqual((lanes[0]["reason"], lanes[0]["first_bad_cell"], lanes[0]["stage"]),
                         ("nonfinite", "T5a", "adaptation"))
        self.assertEqual((lanes[1]["first_bad_update"], lanes[1]["stage"]), (3, "scored"))
        self.assertEqual(lanes[0]["max_abs_activity"], 128)
        self.assertTrue(lanes[2]["stable"])
        screen_chunk(lanes, np.zeros((3, 1, 4)), 5, 2, 1)
        self.assertEqual(lanes[0]["first_bad_update"], 2)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Torch is needed for the lane/chunk test")
    def test_chunking_preserves_gray_state_lanes_and_post_update_window(self):
        import torch

        def state(x):
            return SimpleNamespace(nodes=SimpleNamespace(activity=x))

        class SumNetwork:
            def steady_state(self, duration, dt, batch):
                return state(torch.zeros(batch, 4))
            def simulate(self, movie, *, dt, initial_state, as_states):
                signal = movie[:, :, 0]
                steps = signal.cumsum(dim=1) + initial_state.nodes.activity[:, None, :]
                return [state(steps[:, i]) for i in range(steps.shape[1])]

        engine = object.__new__(EnsembleEngine)
        engine.net = SumNetwork()
        engine.groups = [np.array([i]) for i in range(4)]
        engine.gray = {}
        engine.columns = np.arange(4)
        engine.input_index = np.arange(4)
        engine.readout_errors = {"flow_x": "missing checkpoint head"}
        engine.include_flow, engine.decoder = True, None
        movies = np.array([np.tile([1, .75, .25, 0], (5, 1)),
                           np.tile([0, .25, .75, 1], (5, 1))], dtype=np.float32)
        for chunk in (1, 3, 8):
            engine.chunk_frames = chunk
            result = engine.measure(movies, 10, adapt_frames=2)
            self.assertEqual(result["scored_updates"], 6)
            self.assertEqual(result["means"]["flow_x"], [None, None])
            self.assertTrue(all(lane["stable"] for lane in result["stability"]))
            np.testing.assert_allclose(result["means"]["opponent"], [5.625, -5.625])


if __name__ == "__main__":
    unittest.main()
