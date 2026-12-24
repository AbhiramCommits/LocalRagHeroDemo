# Agent evaluation — agentic vs naive RAG

- Generated: `2026-12-24T03:16:10+00:00`
- Gold questions: **35**

## Backend `openai_compat` (device `remote`)

| Mode | Answer substring match | Citation precision | Cited by the model | Expected-tool coverage | Model chose a tool | Correct refusal | Errors | Mean tool calls | Latency p50 / p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| agentic | 0.817 | 0.757 | 0.700 | 0.514 | 1.000 | 1.000 | 0 | 2.343 | 3.849 / 5.816 |
| naive | 0.900 | 0.814 | 0.739 | 0.000 | 0.000 | 1.000 | 0 | 0.000 | 1.384 / 2.011 |

Per category (agentic):

| Category | n | Answer match | Citation precision | Mean tool calls | Mean latency (s) |
| --- | --- | --- | --- | --- | --- |
| lookup | 10 | 0.550 | 0.500 | 2.400 | 3.954 |
| multi_hop | 7 | 0.857 | 0.786 | 3.000 | 4.777 |
| numeric | 8 | 1.000 | 0.812 | 1.375 | 3.171 |
| refusal | 5 | n/a | 1.000 | 3.400 | 4.294 |
| supersede | 5 | 1.000 | 0.900 | 1.800 | 4.281 |

