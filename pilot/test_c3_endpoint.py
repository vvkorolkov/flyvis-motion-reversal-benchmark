"""Synthetic C3 endpoint and boundary checks. This module does not run a network."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from c3_endpoint import ENDPOINTS, EPS, FORECASTS, GRID, pair, score, summarize


def observations(design, slopes=(1., 1., 1.), sign=-1, hz=6., dt=20, model="001",
                 gray=-.14, dark=-.08, light=-.08):
    rows = []
    for phase in design["prospective_phases_turns"]:
        common = dict(model=model, dt_ms=dt, wavelength=12, phase_turns=phase,
                      run_status="ok", attempt_count=1)
        rows.append(dict(common, kind="calibration", D=sign*.25, orientation=sign, positive_peak=1., peak_hz=hz))
        for ratio, exponent in zip(design["relative_carriers"], slopes):
            for gain in design["gains"]:
                rows.append(dict(common, kind="contrast", relative_carrier=ratio,
                                 gain=gain, D=sign*gain**exponent))
        rows.append(dict(common, kind="no_gap", D=sign*.25))
        for k in design["registered_gap_frames"]:
            for level, ratio in (("dark", dark), ("gray", gray), ("light", light)):
                rows.append(dict(common, kind="gap", gap_frames=k, level=level, D=sign*.25*ratio))
    return rows


def calibration_grid(design, rows):
    controls = []
    settings = {}
    for row in rows:
        if row["kind"] == "calibration":
            key = (row["model"], row["dt_ms"], row["wavelength"])
            settings.setdefault(key, {})[row["phase_turns"]] = row
    for (m, dt, w), by_phase in settings.items():
        anchor = next(iter(by_phase.values()))
        sign = anchor.get("orientation", -1)
        for f in GRID:
            for ph in design["prospective_phases_turns"]:
                # The high out-of-band maximum must never supply the calibration peak.
                d = sign * (100. if f == 14. else 1. if f == anchor.get("peak_hz", 6.) else .125)
                if f == 2.:
                    d = by_phase.get(ph, {}).get("D", sign*.25)
                controls.append(dict(model=m, dt_ms=dt, wavelength=w, frequency_hz=f, phase_turns=ph,
                                     readout="opponent", D=d, acquisition_status="complete",
                                     failure_reason="", unit_id=f"{m}/cal/{dt}/{w}/{f:g}", attempt_count=1))
    return controls


class C3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.design = json.loads(FORECASTS.read_text())

    def setting(self, rows, design=None, controls=None, **kwargs):
        design = design or self.design
        if controls is None:
            controls = calibration_grid(design, rows)
        return score(design, rows, controls, **kwargs)["models"]["001"]["settings"]["20ms_w12"]

    def test_negative_orientation_and_four_phase_log_fit(self):
        rows = observations(self.design)
        for r in rows:
            if r["kind"] == "contrast" and r["phase_turns"] == .137:
                # Mix two power laws: the average of log responses would give a different answer.
                r["D"] *= r["gain"] ** .5
        from math import fsum, log
        from statistics import mean
        x = [log(g) for g in self.design["gains"]]
        y = [log((3*g + g**1.5)/4) for g in self.design["gains"]]
        expected = fsum((a-mean(x))*(b-mean(y)) for a,b in zip(x,y)) / fsum((a-mean(x))**2 for a in x)
        got = self.setting(rows)
        self.assertEqual(got["orientation"], -1)
        self.assertAlmostEqual(got["contrast_carriers"][0]["slope"], expected, places=12)
        self.assertEqual(got["endpoints"]["gray_gap_80ms"]["status"], "pass")
        self.assertAlmostEqual(got["gap_phases"][0]["ratio"], -.08)
        self.assertIn("no_gap_units", got["closest_thresholds"])

    def test_exponent_thresholds(self):
        for e, boundary, direction, inside, outside in (
            ("subquadratic", 1.5, -1, "fail", "pass"),
            ("approximately_linear", .7, -1, "pass", "fail"),
            ("approximately_linear", 1.3, 1, "pass", "fail")):
            for distance, status in [(0, inside), (.5*EPS, inside), (2*EPS, outside)]:
                with self.subTest(e=e, bound=boundary, distance=distance):
                    exponent = boundary + direction*distance
                    got = self.setting(observations(self.design, slopes=(exponent, 1., 1.)))
                    self.assertEqual(got["endpoints"][e]["status"], status)
        design = deepcopy(self.design)
        for row in design["contrast_forecasts"]:
            row["predicted_full_range_exponent"] = 1.
        for delta, status in [(0., "pass"), (.5*EPS, "pass"), (2*EPS, "fail")]:
            for sign in (-1, 1):
                got = self.setting(observations(design, slopes=(1+sign*(.30+delta), 1., 1.)), design)
                self.assertEqual(got["endpoints"]["point_accuracy"]["status"], status)

    def test_gap_thresholds(self):
        for gray, dark, status in [(-.10, .1, "fail"),(-.10-.5*EPS, .1, "fail"),
                                   (-.10-2*EPS, .1, "pass"),(-.2,-.10,"fail"),
                                   (-.2,-.10+.5*EPS,"fail"),(-.2,-.10+2*EPS,"pass"),
                                   (-.14,-.09,"pass"),(-.14,-.09-.5*EPS,"pass"),
                                   (-.14,-.09-2*EPS,"fail")]:
            with self.subTest(gray=gray, dark=dark):
                got = self.setting(observations(self.design, gray=gray, dark=dark, light=dark))
                self.assertEqual(got["endpoints"]["gray_gap_80ms"]["status"],status)
        rows = observations(self.design)
        for row in rows:
            if row["kind"] == "gap" and row["gap_frames"] != 4:
                row["D"] = 10.
        self.assertEqual(self.setting(rows)["endpoints"]["gray_gap_80ms"]["status"], "pass")

    def test_control_band_phase_and_failure_gates(self):
        rows = observations(self.design)
        for x, status in [(.1,"pass"),(.1-.5*EPS,"pass"),(.1-2*EPS,"unavailable")]:
            edited = [dict(r,D=-x) if r["kind"] == "no_gap" else r for r in rows]
            # Keep phase ratios unchanged when manipulating reference strength.
            for i, r in enumerate(edited):
                if r["kind"] == "gap":
                    edited[i] = dict(r,D=r["D"]*x/.25)
            self.assertEqual(self.setting(edited)["endpoints"]["gray_gap_80ms"]["status"], status)
        missing = [r for r in rows if not (r["kind"]=="gap" and r["phase_turns"]==.137 and
                                            r["gap_frames"]==4 and r["level"]=="gray")]
        out = score(self.design, missing, calibration_grid(self.design, missing))
        self.assertFalse(out["final"])
        self.assertIsNone(out["settings"][0]["endpoints"]["gray_gap_80ms"]["independent"]["majority"])
        record = out["models"]["001"]["settings"]["20ms_w12"]
        self.assertIn("missing_trial",str(record["endpoints"]["gray_gap_80ms"]["reasons"]))
        failed = [dict(r, run_status="unstable",attempt_count=3) if r["kind"]=="gap" and
                  r["gap_frames"]==4 and r["level"]=="gray" else r for r in rows]
        record = self.setting(failed)
        self.assertFalse(record["incomplete"])
        self.assertIn("unstable", str(record["endpoints"]["gray_gap_80ms"]["reasons"]))
        self.assertGreater(record["attempt_count"],len(rows))
        err = self.setting(observations(self.design,hz=8.5))
        self.assertEqual(err["endpoints"]["subquadratic"]["status"],"unavailable")
        self.assertIn("outside_primary_band",str(err["endpoints"]["subquadratic"]["reasons"]))
        self.assertIn("slope",err["contrast_carriers"][2])
        good = self.setting(observations(self.design,hz=8.))
        self.assertEqual(good["endpoints"]["subquadratic"]["status"],"pass")
        for field, changed, reason in [
            ("reference", lambda r:dict(r,D=-.099), "weak_control"),
            ("gain", lambda r:dict(r,D=1.), "nonpositive_oriented_contrast"),
            ("gain", lambda r:dict(r,D=float("nan")), "nonfinite"),
        ]:
            gain = 11/32 if field=="reference" else .5
            changed_rows = [changed(r) if r["kind"]=="contrast" and r["gain"]==gain else r for r in rows]
            self.assertIn(reason,str(self.setting(changed_rows)["endpoints"]["subquadratic"]["reasons"]))
        bad = [dict(r, D=0) if r["kind"] == "calibration" and r["phase_turns"] == .137 else r for r in rows]
        controls = calibration_grid(self.design, bad)
        failed = [dict(r, run_status="unscorable_orientation", orientation="", positive_peak="", peak_hz="")
                  for r in bad if r["kind"] == "calibration"]
        record = self.setting(failed, controls=controls)
        self.assertFalse(record["incomplete"])
        self.assertTrue(all(e["status"] == "unavailable" for e in record["endpoints"].values()))

    def test_missing_components_and_terminal_prerequisites(self):
        rows = observations(self.design)
        # A deterministic zero on a later calibration phase remains terminal when other phases are absent.
        r = next(r for r in rows if r["kind"] == "calibration" and r["phase_turns"] == .883)
        controls = calibration_grid(self.design, [dict(r, D=0.)])
        terminal = dict(r, D=0., run_status="unscorable_orientation", orientation="", positive_peak="", peak_hz="")
        self.assertFalse(self.setting([terminal], controls=controls)["incomplete"])
        self.assertTrue(self.setting([terminal], controls=[])["incomplete"])
        self.assertTrue(self.setting([r])["incomplete"])
        with self.assertRaisesRegex(ValueError, "attempt metadata"):
            self.setting([dict(r, run_status="missing_calibration")])
        # A failed phase-specific reference excuses its dependent rows only.
        kept = []
        for r in rows:
            if r["phase_turns"] == .137:
                if r["kind"] == "gap":
                    continue
                if r["kind"] == "no_gap":
                    r = dict(r, D=-.01)
                if r["kind"] == "contrast" and r["relative_carrier"] == .5:
                    if r["gain"] != 11/32:
                        continue
                    r = dict(r, run_status="nonfinite")
            kept.append(r)
        result = self.setting(kept)
        self.assertFalse(result["incomplete"])
        self.assertEqual(result["attempt_count"], len(kept))
        self.assertTrue(all(v["status"] == "unavailable" for v in result["endpoints"].values()))

    def test_reconstructs_peak_sign_scale_and_lower_tie(self):
        rows = observations(self.design)
        controls = calibration_grid(self.design, rows)
        for field, value in (("peak_hz", 14), ("peak_hz", 7), ("orientation", 1), ("positive_peak", 2), ("D", -.125)):
            with self.subTest(field=field, value=value):
                altered = [dict(r, **{field: value}) if r["kind"] == "calibration" else r for r in rows]
                with self.assertRaisesRegex(ValueError, "peak_hz|orientation|positive_peak|anchor D"):
                    self.setting(altered, controls=controls)
        metadata_free = [{k: v for k, v in r.items() if k not in {"orientation", "peak_hz", "positive_peak"}}
                         for r in rows]
        tie = [dict(c, D=-1.) if c["frequency_hz"] == 5.5 else c for c in controls]
        record = self.setting(metadata_free, controls=tie)
        self.assertEqual((record["orientation"], record["peak_hz"], record["positive_peak"]), (-1, 5.5, 1.))
        for grid in ([], controls[:-1], [dict(c, D="") if i == 10 else c for i, c in enumerate(controls)]):
            record = self.setting(rows, controls=grid)
            self.assertTrue(record["incomplete"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.setting(rows, controls=[*controls, controls[-1]])
        with self.assertRaisesRegex(ValueError, "invalid calibration status"):
            self.setting(rows, controls=[dict(controls[0], acquisition_status="technical_pending")])
        with self.assertRaisesRegex(ValueError, "disagrees"):
            self.setting([dict(rows[0], run_status="unstable")], controls=controls)

    def test_effective_exports_and_propagated_cross_wavelength_fault(self):
        rows = observations(self.design)
        controls = calibration_grid(self.design, rows)
        def effective(r):
            out = dict(r, native_unit_id=r["unit_id"], calibration_excluded_by="")
            del out["unit_id"], out["attempt_count"]
            return out
        self.assertEqual(self.setting(rows, controls=map(effective, controls))["peak_hz"], 6.)
        fault = controls[0]["unit_id"]
        failed = [dict(r, run_status="unstable", orientation="", peak_hz="", positive_peak="")
                  for r in rows if r["kind"] == "calibration"]
        failed.extend([dict(r, wavelength=16) for r in failed])
        controls16 = [dict(c, wavelength=16, unit_id=c["unit_id"].replace("/12/", "/16/")) for c in controls]
        derived = [dict(effective(c), acquisition_status="deterministic_failure", failure_reason="unstable",
                        calibration_excluded_by=fault) for c in controls + controls16]
        report = score(self.design, failed, derived)
        for w in (12, 16):
            record = report["models"]["001"]["settings"][f"20ms_w{w}"]
            self.assertFalse(record["incomplete"])
            self.assertEqual(record["endpoints"]["subquadratic"]["reasons"], ["unstable"])
        with self.assertRaisesRegex(ValueError, "Missing originating failed calibration"):
            score(self.design, failed, [c for c in derived if c["native_unit_id"] != fault])
        with self.assertRaisesRegex(ValueError, "Invalid native calibration failure reason"):
            self.setting(failed, controls=[dict(derived[0], failure_reason="out of memory")])

    def test_optional_audit_checks_controls_and_probes(self):
        rows = observations(self.design)
        for index, r in enumerate(rows):
            r["unit_id"] = f"001/observation/{index}"
        controls = calibration_grid(self.design, rows)
        units = {r["unit_id"]: dict(unit_id=r["unit_id"], status="completed", attempt_count=1) for r in rows+controls}
        report = dict(final=True, unresolved=[], units=list(units.values()))
        self.assertFalse(self.setting(rows, controls=controls, audit_reports=[report])["incomplete"])
        for table in (rows, controls):
            table[-1]["attempt_count"] = 7
            with self.assertRaisesRegex(ValueError, "attempt_count"):
                self.setting(rows, controls=controls, audit_reports=report)
            table[-1]["attempt_count"] = 1
        with self.assertRaisesRegex(ValueError, "must be final"):
            self.setting(rows, controls=controls, audit_reports=dict(report, final=False))

    def test_paired_patterns_and_missing_aware_majority(self):
        rows = observations(self.design)+observations(self.design,dt=5, gray=-.05)
        paired = score(self.design, rows, calibration_grid(self.design, rows))["models"]["001"]["pairs"]["12"]
        self.assertEqual(paired["subquadratic"],"both")
        self.assertEqual(paired["gray_gap_80ms"],"20_only")
        self.assertEqual(pair("fail","pass"),"5_only")
        self.assertEqual(pair("fail","fail"),"neither")
        self.assertEqual(pair("pass","unavailable"),"unscorable")
        for s,u,m,w in [(15,20,"unresolved","unresolved"), (15,2,"not_majority","minority"),
                        (15,3,"not_majority","unresolved"),(20,4,"not_majority","unresolved"),
                        (20,5,"unresolved","unresolved"),(25,1,"majority","unresolved"),
                        (32,17,"majority","majority")]:
            got = summarize(["pass"]*s+["unavailable"]*u+["fail"]*(49-s-u))
            self.assertEqual((got["majority"],got["wilson_conclusion"]),(m,w))
        # All nonmeasured settings here have an explicit deterministic failure.
        rows = []
        for m in self.design["independent_model_ids"]:
            for dt in (5,10,20):
                for w in (12,16):
                    rows.append(dict(model=m, dt_ms=dt, wavelength=w, phase_turns=.137,
                                     kind="calibration",run_status="unstable",attempt_count=2))
        controls = [dict(r, frequency_hz=2., readout="opponent", acquisition_status="deterministic_failure",
                         failure_reason="unstable", D=None) for r in rows]
        out = score(self.design, rows, controls)
        self.assertTrue(out["final"])
        for setting in out["settings"]:
            for endpoint in ENDPOINTS:
                self.assertEqual(setting["endpoints"][endpoint]["independent"]["possible_successes"], [0,49])

    def test_csv_roundtrip_and_attempt_metadata(self):
        rows = observations(self.design)
        with self.assertRaisesRegex(ValueError,"Retry"):
            self.setting([dict(rows[0],run_status="technical_pending")])
        with self.assertRaisesRegex(ValueError,"attempt"):
            self.setting([dict(rows[0],attempt_count=0)])
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            self.setting([*rows,rows[0]])
        columns = ("model dt_ms wavelength kind phase_turns relative_carrier gain gap_frames level D "
                   "orientation positive_peak peak_hz run_status attempt_count").split()
        with tempfile.TemporaryDirectory() as temp:
            src,out = Path(temp)/"data.csv",Path(temp)/"out.json"
            with src.open("w", newline="") as f:
                writer=csv.DictWriter(f,fieldnames=columns); writer.writeheader(); writer.writerows(rows)
            ctl = Path(temp)/"controls.csv"
            controls = calibration_grid(self.design, rows)
            with ctl.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(controls[0]))
                writer.writeheader()
                writer.writerows(controls)
            subprocess.run([sys.executable,str(FORECASTS.parent.parent/"c3_endpoint.py"),
                            "--observations",str(src),"--controls",str(ctl),"--output",str(out)],check=True)
            result=json.loads(out.read_text())
            self.assertEqual(result["models"]["001"]["settings"]["20ms_w12"]["orientation"],-1)


if __name__ == "__main__":
    unittest.main()
