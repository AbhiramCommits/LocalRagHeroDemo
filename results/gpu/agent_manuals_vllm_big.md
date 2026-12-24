# Agent evaluation — agentic vs naive RAG

- Generated: `2026-12-24T03:19:27+00:00`
- Gold questions: **35**

## Backend `openai_compat` (device `remote`)

| Mode | Answer substring match | Citation precision | Cited by the model | Expected-tool coverage | Model chose a tool | Correct refusal | Errors | Mean tool calls | Latency p50 / p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agentic | 0.850 | 0.886 | 0.500 | 1.000 | 1.000 | 0.600 | 0 | 2.171 | 4.419 / 6.567 |
| naive | 0.867 | 0.971 | 0.967 | 0.000 | 0.000 | 1.000 | 0 | 0.000 | 1.779 / 2.328 |

Per category (agentic):

| Category | n | Answer match | Citation precision | Mean tool calls | Mean latency (s) |
| --- | --- | --- | --- | --- | --- |
| lookup | 6 | 0.750 | 0.833 | 2.333 | 4.689 |
| numeric | 24 | 0.875 | 0.958 | 2.000 | 4.626 |
| refusal | 5 | n/a | 0.600 | 2.800 | 4.403 |

