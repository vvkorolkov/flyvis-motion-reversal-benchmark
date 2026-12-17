"""Offline acquisition-metadata tests."""
import unittest
from acquisition_attempts import audit, index_final_reports, verify_scored_unit


class AttemptAudit(unittest.TestCase):
    def setUp(self):
        self.plan = [dict(unit_id=k, input_sha256="a"*64) for k in ("cal", "probe")]

    def event(self, key, n, state, **extra):
        return dict(unit_id=key, input_sha256="a"*64, attempt=n, event=state,
                    utc="2026-01-01T12:00:00Z", **extra)

    def test_finished_retry_and_dependent_failure(self):
        events = [self.event("cal", 1, "started"), self.event("cal", 1, "technical_failure", reason="IO"),
                  self.event("cal", 2, "started"), self.event("cal", 2, "deterministic_failure", reason="unstable"),
                  self.event("probe", 0, "blocked", reason="unstable", prerequisite="cal")]
        report = audit(self.plan, events)
        self.assertTrue(report["final"])
        self.assertEqual([r["attempt_count"] for r in report["units"]], [2, 0])
        with self.assertRaises(ValueError):
            audit(self.plan, events + [self.event("cal", 3, "started")])

    def test_unknown_terminal_reason_is_a_technical_retry(self):
        events = [self.event("cal", 1, "started"), self.event("cal", 1, "deterministic_failure", reason="OOM")]
        with self.assertRaisesRegex(ValueError, "terminal failure reason"):
            audit(self.plan[:1], events)
        report = audit(self.plan[:1], [events[0], dict(events[1], event="technical_failure")])
        self.assertFalse(report["final"])
        with self.assertRaisesRegex(ValueError, "final"):
            index_final_reports(report)

    def test_final_evidence_preserves_dependency_and_reason(self):
        events = [self.event("cal", 1, "started"),
                  self.event("cal", 1, "deterministic_failure", reason="unstable"),
                  self.event("probe", 0, "blocked", reason="unstable", prerequisite="cal")]
        report = audit(self.plan, events)
        with self.assertRaisesRegex(ValueError, "prerequisite"):
            audit(self.plan, [*events[:2], dict(events[2], reason="weak_control")])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            index_final_reports([report, report])
        units = index_final_reports(report)
        probe = dict(unit_id="probe", attempt_count=0, prerequisite="cal")
        verify_scored_unit(probe, units, "blocked", "unstable")
        for change, reason, error in ((dict(prerequisite="elsewhere"), "unstable", "prerequisite"),
                                      ({}, "weak_control", "reason")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                verify_scored_unit(dict(probe, **change), units, "blocked", reason)
        for changes in (dict(prerequisite="probe"), dict(prerequisite="missing"), dict(reason="weak_control")):
            bad = [report["units"][0], dict(report["units"][1], **changes)]
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "prerequisite"):
                index_final_reports(dict(report, units=bad))

    def test_incomplete_and_changed_input(self):
        events = [self.event("cal", 1, "started"), self.event("cal", 1, "technical_failure", reason="OOM")]
        self.assertFalse(audit(self.plan[:1], events)["final"])
        self.assertFalse(audit(self.plan[:1], events[:1])["final"])
        retry = self.event("cal", 2, "started")
        with self.assertRaises(ValueError):
            audit(self.plan[:1], events+[dict(retry, input_sha256="b"*64)])
        self.assertTrue(audit(self.plan[:1], events+[retry, self.event("cal", 2, "completed")])["final"])


if __name__ == "__main__":
    unittest.main()
