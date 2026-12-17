"""Offline integration checks for the prospective acquisition driver (no FlyVis)."""
import csv
import json
from pathlib import Path
import tempfile
import shutil
import unittest

import numpy as np

from c2_endpoint import score as c2_score
from c3_endpoint import score as c3_score
from measure_ensemble import (Acquisition, DESIGN, PROBES, HERE, Ledger, drifting_movie,
                              quarter_movie, driver_identity, require_attested_driver, measure_lanes, run_provenance)


class FakeEngine:
    columns = np.array([-1, 0, 1])
    def __init__(self, fields, output):
        self.fields = fields
        self.output = output
        self.calls = 0
        self.fail = False

    def measure(self, movies, dt_ms, *, adapt_frames):
        if self.fail:
            self.fail = False
            raise OSError("temporary I/O failure")
        self.calls += 1
        n = len(movies)
        assert movies.shape == (n, movies.shape[1], 3) and movies.dtype == np.float32
        means = {key:[(1. if i % 2 == 0 else -1.) for i in range(n)] for key in self.fields}
        return dict(means=means, stability=[dict(stable=True,reason=None) for _ in range(n)],
                    scored_updates=(movies.shape[1] - adapt_frames)*20//dt_ms, readout_errors={})


def csvrows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class DriverTest(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.out = Path(self.work.name)
        self.design = json.loads(DESIGN.read_text())
        self.probes = json.loads(PROBES.read_text())
        self.meta = dict(model="001", checkpoint_sha256="synthetic")
        self.worker = dict(cpu_host="test-A", cpu_architecture="arm64", threads=2,
                           lane_batch_size=8, chunk_frames=8, acquisition_commit="synthetic")
        self.engine = FakeEngine(self.design["readouts"],self.out)

    def controls(self):
        return [row for dt in (5, 10, 20)
                for row in csvrows(self.out / f"native-calibration-{dt}ms.csv")]

    def test_lane_partition_preserves_order_and_measurements(self):
        movie = np.arange(8 * 4 * 3, dtype=np.float32).reshape(8, 4, 3) / 100
        class ReadFirst:
            def measure(self, lanes, dt_ms, *, adapt_frames):
                # Every lane is identifiable; any reordering or skipped frames changes the output.
                self.sizes.append(len(lanes))
                means = {k: lanes[:, adapt_frames:, i].mean(axis=1).tolist() for i,k in enumerate(("x","y"))}
                return dict(means=means, stability=[dict(stable=True, first=float(v)) for v in lanes[:, 0, 0]],
                            readout_errors={}, scored_updates=(lanes.shape[1]-adapt_frames)*20//dt_ms)
        backend = ReadFirst()
        backend.sizes = []
        reference = measure_lanes(backend, movie, 5, adapt_frames=2)
        for limit in (1, 3, 4, 7):
            with self.subTest(limit=limit):
                backend.sizes.clear()
                self.assertEqual(reference, measure_lanes(backend, movie, 5, adapt_frames=2, lane_batch_size=limit))
                self.assertEqual(sum(backend.sizes), 8)
                self.assertLessEqual(max(backend.sizes), limit)

    def test_nonfinite_opponent_matches_ledger_reason(self):
        original = self.engine.measure
        def missing_mean(movies, dt_ms, *, adapt_frames):
            result = original(movies, dt_ms, adapt_frames=adapt_frames)
            result["means"]["opponent"][1] = None
            return result
        self.engine.measure = missing_mean
        log = Ledger(self.out, self.meta, self.worker)
        self.addCleanup(log.db.close)
        unit = Acquisition(self.engine, log, self.design, self.probes).present(
            "fixture", 20, 12, [dict(frequency_hz=2., gain=[.3], scored_frames=4)])
        self.assertEqual((unit["status"], unit["reason"]), ("deterministic_failure", "nonfinite"))
        self.assertEqual(log.export()["units"][0]["reason"], "nonfinite")

    def test_retry_host_threads_lanes_and_scientific_digest(self):
        versions = dict(model="flow/0000/001", checkpoint_sha256="abc", torch="test", device="cpu",
                        threads=4, chunk_frames=8)
        registration = dict(acquisition_commit="old-head", protocol_commit="amendment")
        identity = {"sha256":"stamp", "files":{"measure_ensemble.py":"h"}}
        science, first = run_provenance("001", versions, registration, identity, [.137,.419], 8)
        science2, second = run_provenance("001", dict(versions, threads=1,chunk_frames=2),
                                          dict(registration, acquisition_commit="new-head"), identity, [.137,.419], 1)
        second["cpu_host"] = "retry-worker"
        self.assertEqual(science, science2)
        log = Ledger(self.out, science, first)
        def interrupted():
            raise MemoryError("reserve exhausted")
        with self.assertRaises(MemoryError):
            log.measure("retry", {"window":272}, interrupted)
        log.db.close()
        log = Ledger(self.out, science2, second)
        result = log.measure("retry", {"window":272}, lambda: ({"score":.5}, None))
        self.assertEqual(result["attempt_count"], 2)
        self.assertTrue(log.export()["final"])
        starts = [e for e in json.loads((self.out/"journal.json").read_text()) if e["event"]=="started"]
        self.assertEqual([e["execution"] for e in starts], [first, second])
        self.assertEqual(starts[0]["input_sha256"], starts[1]["input_sha256"])
        with self.assertRaisesRegex(ValueError,"Changed inputs"):
            log.measure("retry", {"window":271}, lambda: ({},None))
        log.db.close()
        changed, _ = run_provenance("001", dict(versions, torch="different"),
                                    registration, identity, [.137,.419], 8)
        with self.assertRaisesRegex(ValueError, "Frozen inputs mismatch"):
            Ledger(self.out, changed, second)

    def test_implementation_attestation(self):
        original = driver_identity()
        status = "Report\nN1 acquisition SHA-256: " + original["sha256"]
        require_attested_driver(status, original)
        for p in original["files"]:
            target = self.out / p
            target.parent.mkdir(exist_ok=True)
            shutil.copy2(HERE / p, target)
        self.assertEqual(driver_identity(self.out), original)
        with (self.out/"ensemble_engine.py").open("a") as f:
            f.write("# different backend\n")
        with self.assertRaisesRegex(ValueError, "attested"):
            require_attested_driver(status, driver_identity(self.out))

    def test_registered_movies(self):
        from journal_engine import grating
        cols = np.array([-4,0,7])
        phases = [.137,.419]
        gains = [.75,.125,.125]
        observed = drifting_movie(cols, 12, 5.5, gains, 272, phases)
        reference = [grating(cols,5.5,gains,p,d,wavelength=12,scored=272) for p in phases for d in (1,-1)]
        np.testing.assert_array_equal(observed, reference)
        for k in (0,2,4,8):
            period = k+2
            expected = []
            for phase in phases:
                for direction in (1, -1):
                    row = []
                    for t in range(-136, 272):
                        displacement, offset = divmod(t, period)
                        theta = 2*np.pi*(cols/12 - direction*(displacement/4 + phase))
                        row.append(.5 + (.37*np.cos(theta) if offset<2 else np.zeros_like(theta)))
                    expected.append(row)
            np.testing.assert_array_equal(quarter_movie(cols,12,k,.5,272,phases), np.array(expected,np.float32))

    def test_order_and_resume(self):
        log = Ledger(self.out, self.meta, self.worker)
        runner = Acquisition(self.engine, log, self.design, self.probes)
        self.engine.fail = True
        with self.assertRaises(OSError):
            runner.c2()
        self.assertFalse(log.export()['final'])
        log.db.close()
        log = Ledger(self.out, self.meta, self.worker)
        self.addCleanup(log.db.close)
        runner = Acquisition(self.engine,log,self.design,self.probes)
        runner.c2()
        freeze = json.loads((self.out/"conditional-freeze.json").read_text())
        runner.c3()
        calls = self.engine.calls
        runner.c2()
        self.assertEqual(calls, self.engine.calls)
        self.assertEqual(freeze, json.loads((self.out/"conditional-freeze.json").read_text()))
        audit = log.export()
        self.assertTrue(audit["final"])
        units = {r["unit_id"]:r for r in audit["units"]}
        self.assertEqual(units["001/cal/20/12/0"]["attempt_count"],2)
        journal = json.loads((self.out/"journal.json").read_text())
        self.assertTrue(all(e["utc"]>=freeze["utc"] for e in journal if "/c2/" in e["unit_id"]))
        self.design["model_ids"] = ["000","001"]
        results = c2_score(self.design,csvrows(self.out/"conditional.csv"),csvrows(self.out/"opponent.csv"), audit_reports=audit)
        self.assertEqual(results["unavailable"],0)
        result = c3_score(self.probes, csvrows(self.out/"probes.csv"), self.controls(), audit_reports=audit)
        self.assertTrue(all(not r["incomplete"] for r in result["models"]["001"]["settings"].values()))
        with self.assertRaisesRegex(ValueError,"Changed inputs"):
            log.measure("cal/20/12/0",{},lambda: None)
        (self.out/"conditional.csv").write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "output changed"):
            runner.c2()

    def test_partial_calibration_fault(self):
        base = self.engine.measure
        def fail_one(movies, dt_ms, *, adapt_frames):
            result = base(movies,dt_ms,adapt_frames=adapt_frames)
            if self.engine.calls == 2:
                result["stability"][0].update(stable=False,reason="unstable")
            return result
        self.engine.measure = fail_one
        log = Ledger(self.out, self.meta, self.worker)
        self.addCleanup(log.db.close)
        runner = Acquisition(self.engine,log,self.design,self.probes)
        runner.c2()
        runner.c3()
        report=log.export()
        self.assertTrue(report["final"])
        raw = csvrows(self.out/"native-calibration-20ms.csv")
        fault = "001/cal/20/12/0.5"
        first = next(r for r in raw if r["unit_id"]=="001/cal/20/12/0")
        failed = next(r for r in raw if r["unit_id"]==fault)
        skipped = next(r for r in raw if r["wavelength"]=="16")
        self.assertEqual((first["acquisition_status"],failed["acquisition_status"],skipped["acquisition_status"]),
                         ("complete","deterministic_failure","blocked"))
        self.assertEqual((skipped["attempt_count"],skipped["prerequisite"]),("0",fault))
        self.assertTrue(all(r["calibration_excluded_by"]==fault for r in raw))
        c2 = csvrows(self.out/"opponent.csv")
        self.assertTrue(all(r["acquisition_status"]=="blocked" for r in c2))
        self.assertEqual(c2[0]["attempt_count"],"0")
        result=c3_score(self.probes, csvrows(self.out/"probes.csv"), self.controls(), audit_reports=report)
        self.assertEqual(result["models"]["001"]["settings"]["20ms_w12"]["endpoints"]["subquadratic"]["status"],
                         "unavailable")


if __name__ == "__main__":
    unittest.main()
