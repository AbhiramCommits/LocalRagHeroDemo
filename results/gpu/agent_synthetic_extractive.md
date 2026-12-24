# Agent evaluation — agentic vs naive RAG

- Generated: `2026-12-24T03:11:50+00:00`
- Gold questions: **35**

## Backend `extractive` (device `cpu`)

| Mode | Answer substring match | Citation precision | Cited by the model | Expected-tool coverage | Model chose a tool | Correct refusal | Errors | Mean tool calls | Latency p50 / p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agentic | 0.933 | 0.795 | 0.000 | 0.986 | 0.000 | 1.000 | 0 | 3.286 | 0.007 / 0.010 |
| naive | 0.867 | 0.610 | 0.000 | 0.000 | 0.000 | 0.200 | 0 | 0.000 | 0.001 / 0.001 |

Per category (agentic):

| Category | n | Answer match | Citation precision | Mean tool calls | Mean latency (s) |
| --- | --- | --- | --- | --- | --- |
| lookup | 10 | 0.900 | 0.750 | 2.900 | 0.034 |
| multi_hop | 7 | 0.857 | 0.762 | 3.286 | 0.007 |
| numeric | 8 | 1.000 | 0.625 | 4.000 | 0.009 |
| refusal | 5 | n/a | 1.000 | 2.800 | 0.007 |
| supersede | 5 | 1.000 | 1.000 | 3.400 | 0.007 |

