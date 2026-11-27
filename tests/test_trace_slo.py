import tempfile
import unittest
from pathlib import Path

from trace_slo import Request, analyze, comparison, read_trace


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class TraceTests(unittest.TestCase):
    def test_demo_comparison(self):
        thresholds = {"ttft": 220_000, "tpot": 30_000}
        window = (0, 1_200_000)
        baseline = analyze(read_trace(EXAMPLES / "baseline.jsonl"), thresholds, window)
        candidate = analyze(read_trace(EXAMPLES / "candidate.jsonl"), thresholds, window)
        self.assertEqual(candidate["latency_ms"]["tpot"]["count"], 4)
        self.assertEqual(candidate["slo"]["passing_requests"], 4)
        self.assertEqual(candidate["slo"]["attainment"], 4 / 6)
        self.assertEqual(candidate["slo"]["violations_among_successes"], {"ttft": 0, "tpot": 1})
        self.assertEqual(baseline["slo"]["passing_requests"], 5)
        delta = comparison(candidate, baseline)
        self.assertEqual(delta["p95_latency_ms"]["ttft"], -30)
        self.assertEqual(delta["p95_latency_ms"]["tpot"], 12)
        self.assertAlmostEqual(delta["goodput_rps"], -1 / 1.2)

    def test_zero_one_and_fractional_token_times(self):
        trace = [
            Request("empty", "ok", 0, 1, None, 0),
            Request("one", "ok", 1, 3, 2, 1),
            Request("exact", "ok", 1, 5, 3, 3),
            Request("over", "ok", 1, 6, 3, 3),
        ]
        report = analyze(trace, {"ttft": 2, "tpot": 1})
        self.assertEqual(report["slo"]["passing_requests"], 2)
        self.assertEqual(report["slo"]["violations_among_successes"], {"ttft": 1, "tpot": 2})
        self.assertEqual(report["latency_ms"]["tpot"], {
            "count": 2, "p50": 0.001, "p95": 0.0015, "p99": 0.0015,
        })

    def test_failed_only_run_includes_failure_in_window(self):
        report = analyze([Request("error", "error", 0, 1_000_000, 8, 5)], {"ttft": 100})
        self.assertEqual(report["duration_s"], 1)
        self.assertEqual(report["successful_output_tokens"], 0)
        self.assertEqual(report["slo"]["goodput_rps"], 0)
        self.assertIsNone(report["latency_ms"]["e2e"]["p95"])
        self.assertIsNone(comparison(report, report)["p95_latency_ms"]["e2e"])

    def test_rejects_request_outside_window(self):
        with self.assertRaisesRegex(ValueError, "outside the observation window"):
            analyze([Request("late", "ok", 1, 3, 2, 1)], {}, (0, 2))
        with self.assertRaisesRegex(ValueError, "positive duration"):
            analyze([Request("instant", "ok", 0, 0, 0, 1)], {})

    def test_reports_bad_records_with_line_numbers(self):
        valid = '{"id":"a","status":"ok","start_us":0,"end_us":1,"output_tokens":0}'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            path.write_text(f"{valid}\n{valid}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "trace.jsonl:2: duplicate request id"):
                list(read_trace(path))
            path.write_text(f"{valid}\n{valid.replace('0,', 'true,', 1)}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "trace.jsonl:2: start_us must be an integer"):
                list(read_trace(path))


if __name__ == "__main__":
    unittest.main()
