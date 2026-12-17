"""Synthetic edge checks for the P1 error endpoint; no FlyVis acquisition."""
import importlib.util
import json
import math
import unittest
from io import StringIO
from unittest.mock import Mock
from pathlib import Path
from c2_endpoint import score
from endpoint_thresholds import EPS, threshold_cmp

DESIGN = Path(__file__).with_name("predictions") / "design.json"


def example(design, wins, ties=0, missing=0):
    forecasts, observed = [], []
    ids = [m for m in design["model_ids"] if m != "000"]
    for j, model in enumerate(ids):
        for k in design["c2_primary_mae"]["conditions"]:
            identity = dict(model=model, **k)
            forecasts.append(dict(identity, regimen="candidate", readout="opponent", phase_turns="*",
                                  prediction_source="network_readout_calibration", orientation=-1,
                                  status="ok", in_band=1, positive_peak=2., predicted_raw=-1.5))
            for ph in design["phase_turns"]:
                failed = j >= len(ids)-missing and ph == design["phase_turns"][-1]
                actual = -1.5 if j < wins else -1.25 if j < wins + ties else -1.
                observed.append(dict(identity, phase_turns=ph, controls_stable=1,
                                     candidate_stable=1, attempt_count=1,
                                     acquisition_status="deterministic_failure" if failed else "complete",
                                     failure_reason="nonfinite" if failed else "",
                                     D=actual, D_mean=-1., D_rms=-1.25))
    return forecasts, observed


class EndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = json.loads(DESIGN.read_text())

    def test_registered_boundaries(self):
        for wins, missing, expected in ((25, 10, "useful"), (24, 0, "inconclusive"),
                                        (18, 0, "inconclusive"), (17, 0, "usefulness_refuted_in_band"),
                                        (16, 1, "usefulness_refuted_in_band"), (17, 1, "inconclusive")):
            with self.subTest(wins=wins, missing=missing):
                out = score(self.design, *example(self.design, wins, ties=2, missing=missing))
                self.assertEqual(out["decision"], expected)
                self.assertEqual([out["wins"], out["ties"], out["unavailable"]], [wins, 2, missing])

    def test_each_phase_and_gate_required(self):
        estimates, observed = example(self.design, 49)
        observed[0]["D_mean"] = -0.2  # inclusive 10% boundary of peak 2
        self.assertEqual(score(self.design, estimates, observed)["wins"], 49)
        for field, bad in (("D_rms", 0.), ("D_mean", -.19), ("D", float("nan")),
                           ("controls_stable", 0)):
            with self.subTest(field=field):
                records = [dict(observed[0], **{field: bad}), *observed[1:]]
                out = score(self.design, estimates, records)
                self.assertEqual(out["unavailable"], 1)
                self.assertEqual(out["models"][0]["eligible_conditions"],
                                 self.design["c2_primary_mae"]["condition_count"] - 1)
        estimates[0]["in_band"] = 0
        self.assertEqual(score(self.design, estimates, observed)["unavailable"], 1)

    def test_dead_zone_and_distance(self):
        forecasts, observations = example(self.design, 0)
        for margin, expected in ((-1.01*EPS, "loss"), (-EPS, "tie"), (0., "tie"),
                                 (EPS, "tie"), (1.01*EPS, "win")):
            # The positive peak is 2, baseline is -1 and the prediction is -1.5.
            # The difference of the two absolute normalized errors is the margin.
            for row in observations:
                row["D"] = -1.25 - margin
            with self.subTest(margin=margin):
                result = score(self.design, forecasts, observations)["models"][0]
                self.assertEqual(result["status"], expected)
                self.assertAlmostEqual(result["paired_mae_advantage"], margin)
                self.assertAlmostEqual(result["nearest_threshold_distance_peak_units"], abs(margin))
        self.assertEqual(threshold_cmp(.1-EPS, .1), 0)
        self.assertEqual(threshold_cmp(.1+EPS, .1), 0)
        self.assertLess(threshold_cmp(.1-1.01*EPS, .1), 0)
        self.assertGreater(threshold_cmp(.1+1.01*EPS, .1), 0)

    def test_numerical_gates_and_retries(self):
        forecasts, observations = example(self.design, 0)
        for fraction, field, expected in ((.10-EPS,"D_mean","loss"), (.10-1.01*EPS,"D_mean","unavailable"),
                                         (.99*EPS,"D_rms","unavailable"),(1.01*EPS,"D_rms","loss")):
            with self.subTest(field=field, fraction=fraction):
                trial = dict(observations[0], **{field: -2*fraction}, attempt_count="2")
                network = score(self.design, forecasts, [trial, *observations[1:]])["models"][0]
                self.assertEqual(network["status"], expected)
                self.assertEqual(network["acquisition_attempts"][0]["attempts_by_phase"][0], 2)
        trial = dict(observations[0], candidate_stable=0)
        self.assertTrue(math.isfinite(trial["D"]))
        result = score(self.design, forecasts, [trial, *observations[1:]])["models"][0]
        self.assertEqual(result["unavailable_conditions"][0]["reason"], "unstable_modulated_trial")
        with self.assertRaisesRegex(ValueError, "retry"):
            score(self.design, forecasts, observations[1:])
        with self.assertRaisesRegex(ValueError, "retry"):
            score(self.design, forecasts, [dict(trial, acquisition_status="technical_pending"), *observations[1:]])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            score(self.design, [dict(forecasts[0],status="incomplete_calibration"),*forecasts[1:]], observations)
        with self.assertRaisesRegex(ValueError, "attempt_count"):
            score(self.design, forecasts, [dict(trial,attempt_count=0), *observations[1:]])
        for code in ("unscorable_orientation","nonfinite_or_failed_calibration"):
            result = score(self.design, [dict(forecasts[0],status=code),*forecasts[1:]], observations[4:])
            self.assertEqual(result["unavailable"], 1)
            self.assertEqual(result["models"][0]["unavailable_conditions"][0]["reason"], code)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "calibration reader requires NumPy")
    def test_calibration_reader_rejects_invalid_failure_reason(self):
        from preregister_predictions import read_controls
        fields = "model,wavelength,readout,frequency_hz,phase_turns,D,acquisition_status,failure_reason\n"
        for status, reason in [("deterministic_failure", "out of memory"), ("complete", "unstable")]:
            source = Mock()
            source.open.return_value = StringIO(fields + f"001,12,opponent,2,.137,1,{status},{reason}\n")
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, "failure reason"):
                read_controls(source)

    def test_technical_reason_cannot_exclude_a_network(self):
        design = dict(self.design, model_ids=["001"])
        forecasts, observed = example(design, 1)
        for status, count in (("blocked", 0), ("deterministic_failure", 1)):
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, "failure_reason"):
                bad = dict(observed[0], acquisition_status=status, attempt_count=count,
                           failure_reason="out of memory", prerequisite="cal")
                score(design, forecasts, [bad, *observed[1:]])

    def test_audited_observations_reuse_unit_across_phases(self):
        design = dict(self.design, model_ids=["001", "002"])
        forecasts, observed = example(design, 2)
        per_model = {model: {} for model in design["model_ids"]}
        for row in observed:
            unit = "{model}/c2/{wavelength}/{relative_carrier}/{stimulus}".format(**row)
            row["unit_id"] = unit
            per_model[row["model"]][unit] = dict(unit_id=unit, status="completed", attempt_count=1)
        reports = [dict(final=True, unresolved=[], units=list(records.values())) for records in per_model.values()]
        expected = score(design, forecasts, observed)
        self.assertEqual(score(design, forecasts, observed, audit_reports=reports), expected)
        for change, error in ((dict(attempt_count=7), "attempt_count"), (dict(unit_id=""), "unit_id"),
                              (dict(unit_id=reports[1]["units"][0]["unit_id"]), "different model"),
                              (dict(acquisition_status="deterministic_failure", failure_reason="unstable"), "status")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                score(design, forecasts, [dict(observed[0], **change), *observed[1:]], audit_reports=reports)
        with self.assertRaisesRegex(ValueError, "final"):
            score(design, forecasts, observed, audit_reports=[dict(reports[0], final=False), reports[1]])

    def test_blocked_observation_needs_terminal_evidence(self):
        forecasts, observations = example(self.design, 0)
        blocked = dict(observations[0], acquisition_status="blocked", attempt_count=0,
                       prerequisite="001/20ms/matched-control/attempt-2", failure_reason="weak_control")
        network = score(self.design, forecasts, [blocked, *observations[1:]])["models"][0]
        self.assertEqual(network["status"], "unavailable")
        self.assertEqual(network["unavailable_conditions"][0]["reason"], "weak_control")
        attempts = network["acquisition_attempts"][0]
        self.assertEqual(attempts["attempts_by_phase"][0], 0)
        self.assertEqual(attempts["blocked_by_phase"][0]["prerequisite"], blocked["prerequisite"])
        for change in ({"prerequisite":""}, {"failure_reason":""}, {"attempt_count":1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                score(self.design, forecasts, [dict(blocked, **change), *observations[1:]])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "calibration tests require NumPy")
    def test_peak_anchor_and_numerical_trace(self):
        import numpy as np
        from eligibility import numerical_screen
        from preregister_predictions import GRID, curve, output_rows
        observations = {f: np.full(4,-.25) for f in GRID}
        observations[6.5][:] = -1
        observations[12][:] = -1
        observations[19][:] = -3
        calibrated = curve(observations)
        self.assertEqual(calibrated["orientation"], -1)
        self.assertEqual(calibrated["frequency"], 6.5)
        self.assertEqual(calibrated["peak"], 1.)
        self.assertEqual(calibrated["raw"][GRID.index(19)], -3.)  # retained for interpolation
        schedule = {"plain":{"gain":[11/32],"rms_gain":11/32}}
        forecast = next(output_rows({(12,"opponent"):observations}, schedule, model="001", reference=False))
        self.assertEqual(forecast["peak_hz"], calibrated["frequency"])
        observations[6.5][:] = -.5
        self.assertEqual(curve(observations)["frequency"], 12.)
        observations[2][0] = -.9*EPS
        self.assertEqual(curve(observations)["orientation"], 0)
        observations[2][0] = -1.01*EPS
        self.assertEqual(curve(observations)["orientation"], -1)
        # A terminal bad subtype trace can have a perfectly finite mirror mean.
        trace = np.array([0.,101.,0.,-101.])
        self.assertEqual(np.mean(trace), 0.)
        self.assertFalse(numerical_screen(trace)[0])

    def test_no_duplicates_or_reference_only(self):
        estimates, observed = example(self.design, 0)
        with self.assertRaises(ValueError):
            score(self.design, estimates, observed + [observed[0]])
        estimates[0]["model"] = "*"
        with self.assertRaises(ValueError):
            score(self.design, estimates, observed)


if __name__ == "__main__":
    unittest.main()
