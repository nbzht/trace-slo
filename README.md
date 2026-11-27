# Trace SLO

Compare LLM serving runs from request-level traces. Check whether faster first tokens come at the cost of slower generation or lower SLO goodput. The tool runs offline with Python 3.10 or newer and uses only the standard library.

## Quick start

```sh
python trace_slo.py examples/candidate.jsonl --baseline examples/baseline.jsonl --ttft-ms 220 --tpot-ms 30 --window-us 0 1200000 --baseline-window-us 0 1200000
```

The bundled traces are synthetic. Under the chosen thresholds, the candidate improves p95 TTFT by 30 ms and worsens p95 TPOT by 12 ms. Only four candidate requests meet the SLO, down from five baseline requests, so goodput falls from 4.167 to 3.333 requests/s. Use `--json` for automated comparison, or omit the baseline to summarize one trace.

## Trace format

Each JSONL line describes one completed request and uses one shared clock per run. Timestamps are integer microseconds. IDs are unique within a file. A successful request has `status` set to `ok`. A failed request has `status` set to `error`. Count output model tokens rather than streaming chunks. When zero tokens were emitted, use `output_tokens: 0` and omit `first_token_us` or set it to `null`. Extra fields are ignored.

```json
{"id":"req-1","status":"ok","start_us":0,"first_token_us":120000,"end_us":300000,"output_tokens":10}
```

## Measurement choices

- TTFT measures start to first output token. E2E measures start to completion. TPOT divides completion time minus first-token time by output tokens minus one, matching the definitions in the [vLLM benchmark documentation](https://docs.vllm.ai/en/stable/benchmarking/cli/). It includes any completion overhead after the last token.
- Percentiles use nearest rank and include only successful requests where the metric is available. A one-token response has no TPOT sample and passes a configured TPOT threshold. A zero-token success fails a configured TTFT or TPOT threshold.
- A request meets the SLO if it succeeded and satisfies every configured bound. Goodput divides this count by the observation duration. Attainment divides it by all completed requests, including errors. Per-metric violations can overlap and count successful requests only. Include error rows to measure the effect of failures.
- Without explicit bounds, each observation window spans its earliest request start to its latest completion, including errors. Pass `--window-us` and `--baseline-window-us` to include known idle time. Every request must fall within its window. Throughput uses successful requests and their output tokens.

```sh
python -m unittest discover -s tests -v
```
