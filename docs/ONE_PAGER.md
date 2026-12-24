# LocalRAG Hero Demo — one-pager

**An agentic, citation-grounded shop-floor assistant that runs entirely on one
workstation.**

---

## The problem

Maintenance and QA engineers spend hours hunting through manuals, spec sheets,
work instructions and change notes for a single torque value or fault-code
meaning — and the answer often lives in a *newer* document that supersedes the
manual they were reading. Cloud RAG is not an option when that documentation is
export-controlled or simply cannot leave the plant. What is needed is a
retrieval system that runs locally, reasons over document *revisions*, and — when
it does not know — says so instead of guessing.

## The solution

A fully local pipeline: a 40-document synthetic shop-floor corpus is chunked
section-aware, embedded, and indexed with a **hybrid FAISS + BM25** retriever
fused by reciprocal rank with a **recency/supersede boost**. An **agentic loop**
(max 4 tool calls) drives four real retrieval tools — `search_docs`,
`lookup_asset`, `get_spec_value`, `check_superseded` — and every answer is passed
through a **grounding verifier** that checks each citation and each number
against the chunks that were actually retrieved. Inference is pluggable: local
Hugging Face Transformers (CPU or CUDA), any OpenAI-compatible endpoint
(vLLM / **NVIDIA NIM**), or a deterministic extractive backend for CI.

## Results

Measured on an NVIDIA RTX A5000 (24 GB) and an A40. Full tables are in the [README](../README.md).

1. **Answers on real manuals.** With Qwen2.5 7B on vLLM, plain RAG answered 0.867 of the questions about public Army and FAA
   manuals correctly, cited the right document 0.971 of the time, and refused all 5 unanswerable questions.
2. **The agent did not beat plain RAG overall.** With the same model it scored 0.850 on the real manuals and 0.817 on the synthetic
   set (plain: 0.900), and took more than twice as long. It did get all 5 questions about replaced values right (plain: 4).
3. **Search.** Keyword search (BM25) was best on the real manuals, with recall@5 of 0.967 and MRR of 0.906.
4. **Speed.** vLLM served Qwen2.5 0.5B at 276 tokens/s for one request and 872 for four, and Qwen2.5 7B at 43 and 165.
   Transformers on the CPU reached 23 tokens/s with the 0.5B model.

## Deployment footprint

| Concern | What ships |
| --- | --- |
| Code | Python 3.11 package `localrag` (CLI: `localrag`), with tests and lint in CI. |
| Container | `Dockerfile` GPU default (`nvidia/cuda:12.4.1-runtime-ubuntu22.04`) + documented CPU path (`--build-arg BASE=python:3.11-slim`); **CPU image built and run on the build host (10.5 GB)**. |
| Orchestration | `docker-compose.yml` with GPU device reservation and an optional vLLM service; drop-in NVIDIA NIM container documented with its env vars. |
| One command | `make setup && make demo` (corpus → index → 5 scripted questions, Rich output). |
| Bring-up | `scripts/bringup_check.sh` preflight (driver, toolkit, WSL2, disk, VRAM, HF cache) + `scripts/wsl_setup.md`. |
| Measurement | Retrieval, agent, and throughput results written to `results/*.json` and `*.md`. |

## What this shows

- One 24 GB GPU is enough for a useful, cited assistant over private manuals.
- The same code runs with Transformers and with vLLM. NVIDIA NIM uses the same API but has not been tested.
- Plain RAG is the better default here. The agent is worth its time only for questions that depend on document revisions.
