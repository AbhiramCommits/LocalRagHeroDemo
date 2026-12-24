# Agent evaluation — agentic vs naive RAG

- Generated: `2026-12-24T03:14:02+00:00`
- Gold questions: **35**

## Backend `openai_compat` (device `remote`)

| Mode | Answer substring match | Citation precision | Cited by the model | Expected-tool coverage | Model chose a tool | Correct refusal | Errors | Mean tool calls | Latency p50 / p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agentic | 0.567 | 0.829 | 0.067 | 1.000 | 0.057 | 0.600 | 0 | 1.057 | 0.626 / 1.094 |
| naive | 0.583 | 0.800 | 0.067 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.210 / 0.362 |

Per category (agentic):

| Category | n | Answer match | Citation precision | Mean tool calls | Mean latency (s) |
| --- | --- | --- | --- | --- | --- |
| lookup | 6 | 0.500 | 0.833 | 1.000 | 0.706 |
| numeric | 24 | 0.583 | 0.875 | 1.083 | 0.685 |
| refusal | 5 | n/a | 0.600 | 1.000 | 0.540 |

