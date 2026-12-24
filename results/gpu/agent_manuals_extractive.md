# Agent evaluation — agentic vs naive RAG

- Generated: `2026-12-24T03:11:58+00:00`
- Gold questions: **35**

## Backend `extractive` (device `cpu`)

| Mode | Answer substring match | Citation precision | Cited by the model | Expected-tool coverage | Model chose a tool | Correct refusal | Errors | Mean tool calls | Latency p50 / p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agentic | 0.033 | 0.486 | 0.000 | 1.000 | 0.000 | 0.800 | 0 | 1.000 | 0.011 / 0.014 |
| naive | 0.067 | 0.486 | 0.000 | 0.000 | 0.000 | 0.400 | 0 | 0.000 | 0.004 / 0.006 |

Per category (agentic):

| Category | n | Answer match | Citation precision | Mean tool calls | Mean latency (s) |
| --- | --- | --- | --- | --- | --- |
| lookup | 6 | 0.000 | 0.333 | 1.000 | 0.019 |
| numeric | 24 | 0.042 | 0.458 | 1.000 | 0.020 |
| refusal | 5 | n/a | 0.800 | 1.000 | 0.011 |

