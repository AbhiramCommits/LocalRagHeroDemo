# Agent evaluation — agentic vs naive RAG

- Generated: `2026-12-24T03:13:21+00:00`
- Gold questions: **35**

## Backend `openai_compat` (device `remote`)

| Mode | Answer substring match | Citation precision | Cited by the model | Expected-tool coverage | Model chose a tool | Correct refusal | Errors | Mean tool calls | Latency p50 / p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agentic | 0.733 | 0.714 | 0.367 | 0.986 | 0.057 | 1.000 | 0 | 3.343 | 0.656 / 1.329 |
| naive | 0.767 | 0.600 | 0.367 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.249 / 0.320 |

Per category (agentic):

| Category | n | Answer match | Citation precision | Mean tool calls | Mean latency (s) |
| --- | --- | --- | --- | --- | --- |
| lookup | 10 | 0.500 | 0.700 | 3.000 | 0.882 |
| multi_hop | 7 | 1.000 | 0.857 | 3.286 | 0.635 |
| numeric | 8 | 0.750 | 0.375 | 4.000 | 0.725 |
| refusal | 5 | n/a | 1.000 | 3.000 | 0.592 |
| supersede | 5 | 0.800 | 0.800 | 3.400 | 0.685 |

