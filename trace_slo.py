"""Analyze completed LLM requests and compare serving runs from JSONL traces."""

import argparse
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path


METRICS = ("ttft", "tpot", "e2e")
PERCENTILES = (50, 95, 99)
MAX_INT = 2**63 - 1


def nonnegative_integer(value, field):
    if type(value) is not int or not 0 <= value <= MAX_INT:
        raise ValueError(f"{field} must be an integer from 0 to {MAX_INT}")
    return value


@dataclass(frozen=True)
class Request:
    id: str
    status: str
    start_us: int
    end_us: int
    first_token_us: int | None
    output_tokens: int

    @classmethod
    def from_row(cls, row):
        if not isinstance(row, dict):
            raise ValueError("expected one JSON object per line")
        request_id = row.get("id")
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("id must be a nonempty string")
        status = row.get("status")
        if status not in ("ok", "error"):
            raise ValueError("status must be 'ok' or 'error'")
        start = nonnegative_integer(row.get("start_us"), "start_us")
        end = nonnegative_integer(row.get("end_us"), "end_us")
        tokens = nonnegative_integer(row.get("output_tokens"), "output_tokens")
        first = row.get("first_token_us")
        if end < start:
            raise ValueError("end_us must be at or after start_us")
        if tokens:
            first = nonnegative_integer(first, "first_token_us")
            if not start <= first <= end:
                raise ValueError("first_token_us must be between start_us and end_us")
        elif first is not None:
            raise ValueError("first_token_us requires at least one output token")
        return cls(request_id, status, start, end, first, tokens)

    def latencies_us(self):
        ttft = None if self.first_token_us is None else self.first_token_us - self.start_us
        tpot = None
        if self.output_tokens > 1:
            tpot = Fraction(self.end_us - self.first_token_us, self.output_tokens - 1)
        return {"ttft": ttft, "tpot": tpot, "e2e": self.end_us - self.start_us}


def read_trace(path):
    seen_ids = set()
    with path.open(encoding="utf-8-sig") as trace:
        for line_number, line in enumerate(trace, 1):
            if not line.strip():
                continue
            try:
                request = Request.from_row(json.loads(line))
                if request.id in seen_ids:
                    raise ValueError(f"duplicate request id {request.id!r}")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            seen_ids.add(request.id)
            yield request


def percentile_summary(samples):
    samples.sort()
    size = len(samples)
    summary = {"count": size}
    for percentile in PERCENTILES:
        index = (percentile * size + 99) // 100 - 1
        summary[f"p{percentile}"] = float(samples[index] / 1000) if size else None
    return summary


def analyze(requests, thresholds_us, window=None):
    if window is not None and window[1] <= window[0]:
        raise ValueError("observation window must have positive duration")
    seen_start = None
    seen_end = None
    total = successful = good = output_tokens = 0
    samples = {metric: [] for metric in METRICS}
    violations = dict.fromkeys(thresholds_us, 0)

    for request in requests:
        if window and (request.start_us < window[0] or request.end_us > window[1]):
            raise ValueError(f"request {request.id!r} lies outside the observation window")
        seen_start = request.start_us if seen_start is None else min(seen_start, request.start_us)
        seen_end = request.end_us if seen_end is None else max(seen_end, request.end_us)
        total += 1
        if request.status == "error":
            continue
        successful += 1
        output_tokens += request.output_tokens
        latencies = request.latencies_us()
        for metric, value in latencies.items():
            if value is not None:
                samples[metric].append(value)

        passes_all = True
        for metric, limit in thresholds_us.items():
            value = latencies[metric]
            if metric == "tpot" and request.output_tokens == 1:
                continue
            if value is None or value > limit:
                violations[metric] += 1
                passes_all = False
        good += passes_all

    if not total:
        raise ValueError("the trace contains no completed requests")
    start, end = window if window is not None else (seen_start, seen_end)
    duration = end - start
    if duration <= 0:
        raise ValueError("observation window must have positive duration")
    duration_seconds = duration / 1_000_000

    return {
        "window_start_us": start,
        "window_end_us": end,
        "duration_s": duration_seconds,
        "requests": total,
        "successful_requests": successful,
        "failed_requests": total - successful,
        "successful_output_tokens": output_tokens,
        "request_throughput_rps": successful / duration_seconds,
        "output_throughput_tps": output_tokens / duration_seconds,
        "latency_ms": {metric: percentile_summary(values) for metric, values in samples.items()},
        "slo": {
            "threshold_ms": {metric: value / 1000 for metric, value in thresholds_us.items()},
            "passing_requests": good,
            "attainment": good / total,
            "goodput_rps": good / duration_seconds,
            "violations_among_successes": violations,
        } if thresholds_us else None,
    }


def comparison(candidate, baseline):
    p95_delta = {}
    for metric in METRICS:
        current = candidate["latency_ms"][metric]["p95"]
        previous = baseline["latency_ms"][metric]["p95"]
        p95_delta[metric] = None if current is None or previous is None else current - previous
    delta = {
        "p95_latency_ms": p95_delta,
        "request_throughput_rps": candidate["request_throughput_rps"] - baseline["request_throughput_rps"],
        "output_throughput_tps": candidate["output_throughput_tps"] - baseline["output_throughput_tps"],
    }
    if candidate["slo"] is not None:
        delta["goodput_rps"] = candidate["slo"]["goodput_rps"] - baseline["slo"]["goodput_rps"]
    return delta


def print_report(title, report):
    print(f"{title} | {report['duration_s']:.6f} s | {report['successful_requests']} successful, "
          f"{report['failed_requests']} failed")
    print(f"  Throughput: {report['request_throughput_rps']:.3f} req/s, "
          f"{report['output_throughput_tps']:.3f} output tok/s")
    print("  Latency (ms)     count       p50       p95       p99")
    for metric, summary in report["latency_ms"].items():
        values = [summary[f"p{percentile}"] for percentile in PERCENTILES]
        cells = [f"{value:>10.3f}" if value is not None else f"{'n/a':>10}" for value in values]
        print(f"  {metric.upper():<13}{summary['count']:>9}{''.join(cells)}")
    slo = report["slo"]
    if slo is not None:
        print(f"  SLO goodput: {slo['goodput_rps']:.3f} req/s "
              f"({slo['passing_requests']}/{report['requests']}, {slo['attainment']:.1%})")
        violations = [f"{metric.upper()} {count}" for metric, count in slo["violations_among_successes"].items()]
        print(f"  SLO violations among successful requests: {', '.join(violations)}")


def print_comparison(delta):
    print("\nCandidate minus baseline")
    for metric, value in delta["p95_latency_ms"].items():
        display = "n/a" if value is None else f"{value:+.3f} ms"
        print(f"  p95 {metric.upper():<4} {display}")
    print(f"  Request throughput {delta['request_throughput_rps']:+.3f} req/s")
    print(f"  Output throughput  {delta['output_throughput_tps']:+.3f} tok/s")
    if "goodput_rps" in delta:
        print(f"  SLO goodput        {delta['goodput_rps']:+.3f} req/s")


def threshold_in_us(text):
    if not re.fullmatch(r"[0-9]{1,12}(?:\.[0-9]{1,3})?", text):
        raise argparse.ArgumentTypeError("use nonnegative milliseconds with up to 3 fractional digits")
    return int(Decimal(text) * 1000)


def window_timestamp(text):
    try:
        return nonnegative_integer(int(text), "window timestamp")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="candidate JSONL trace")
    parser.add_argument("--baseline", type=Path, help="optional baseline JSONL trace")
    for metric in METRICS:
        parser.add_argument(f"--{metric}-ms", type=threshold_in_us, help=f"maximum {metric.upper()} in ms")
    parser.add_argument("--window-us", nargs=2, type=window_timestamp, metavar=("START", "END"))
    parser.add_argument("--baseline-window-us", nargs=2, type=window_timestamp, metavar=("START", "END"))
    parser.add_argument("--json", action="store_true", help="output reports and comparison as JSON")
    args = parser.parse_args(argv)
    if args.baseline_window_us is not None and args.baseline is None:
        parser.error("--baseline-window-us requires --baseline")
    thresholds_us = {
        metric: value for metric in METRICS if (value := getattr(args, f"{metric}_ms")) is not None
    }
    report = {}
    for name, path, window in (("candidate", args.trace, args.window_us),
                               ("baseline", args.baseline, args.baseline_window_us)):
        if path is None:
            continue
        try:
            report[name] = analyze(read_trace(path), thresholds_us, window)
        except (OSError, ValueError) as exc:
            parser.error(f"{name}: {exc}")
    if "baseline" in report:
        report["delta_candidate_minus_baseline"] = comparison(report["candidate"], report["baseline"])

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report("Candidate", report["candidate"])
        if "baseline" in report:
            print()
            print_report("Baseline", report["baseline"])
            print_comparison(report["delta_candidate_minus_baseline"])


if __name__ == "__main__":
    main()
