# Demo video script — LocalRAG Hero Demo (3–5 minutes)

**Format:** screen recording, 1920×1080, terminal font ≥ 16 pt, light-on-dark.
**Tools:** [asciinema](https://asciinema.org/) for the terminal, or OBS Studio for
a composed walkthrough with a webcam inset.
**Save the recording to:** `recordings/localrag_hero_demo.mp4` (or `.cast`).
**Length target:** 3:45–4:30.

> Everything shown is run on the actual host. Without a GPU, `localrag bench` lists the GPU rows as
> `not_measured_on_this_host`; show the committed results in `results/gpu/` instead and say where they were measured.

---

## 0:00–0:30 — The problem

**On screen:** the title card, then `README.md` scrolled to the top.

**Narration:**
> "This is LocalRAG — an agentic, citation-grounded assistant that runs entirely
> on one workstation. The job: a maintenance technician on a factory floor asks a
> question in plain English, and gets an answer grounded in the shop-floor
> documents — with the exact document and revision cited. No cloud. No data
> leaves the machine."

## 0:30–1:15 — Bring-up and host check

**Type:**
```bash
bash scripts/bringup_check.sh
localrag doctor
```

**Narration:**
> "Step zero is a preflight. It checks the NVIDIA driver, the container toolkit,
> whether we are inside WSL2, free disk and free VRAM — and tells you exactly how
> to fix anything that fails. Then `doctor` prints the real host profile: OS,
> Python, torch, CUDA, GPU and free VRAM."

## 1:15–2:45 — Live agentic queries

**Type:**
```bash
localrag corpus build
localrag index build
localrag search "current torque spec for the CNC-07 spindle clamp bolts" --k 5
localrag ask "What is the current torque spec for the CNC-07 spindle clamp bolts?" --show-trace
```

**Narration:**
> "Forty synthetic shop-floor documents — manuals, spec sheets, QA work
> instructions and incident notes — are chunked section-aware and indexed with a
> hybrid of FAISS vectors and BM25, fused by reciprocal rank. Now the agent.
> Watch the trace: it calls `search_docs`, then `lookup_asset`, then
> `get_spec_value`, and finally `check_superseded`. That last tool is the point:
> the manual says 45 newton-metres, but a newer incident note supersedes it. The
> agent prefers the newest applicable revision and answers 52 newton-metres,
> citing `INC-2026-001`. This is the supersede reasoning test."

**Type (refusal case):**
```bash
localrag ask "What is the serial number of the CNC-07 spindle motor?" --show-trace
```

**Narration:**
> "And when the answer genuinely is not in the corpus, it does not hallucinate —
> it returns INSUFFICIENT_EVIDENCE and cites nothing. That refusal is scored in
> the evaluation."

## 2:45–3:45 — Benchmark walkthrough

**On screen:** the results tables in `README.md`, then a file in `results/gpu/`.

**Narration:**
> "I compared the agent with plain RAG on the same questions, on NVIDIA GPUs. With the 7B model on real Army and FAA
> manuals, plain RAG answered 87 percent correctly in under two seconds. The agent was no better overall and took more
> than twice as long, but it got every question about replaced values right. Keyword search was the strongest search
> method on the real manuals. And vLLM was about five times faster than Transformers on the same GPU."

## 3:45–4:30 — Deployment swap: vLLM / NVIDIA NIM

**Type:**
```bash
docker compose --profile vllm up -d vllm
export LOCALRAG_ENDPOINT=http://localhost:8000/v1
export LOCALRAG_BACKEND=openai_compat
localrag ask "What is the current assist-gas pressure for the LASER-02?"
```

**Narration:**
> "The inference backend is pluggable. The same agent, the same tools, the same
> citations — but the tokens now come from a vLLM server. An NVIDIA NIM container
> offers the same API, though I have not tested it.
> One workstation, or a shared inference server, with no change to the RAG logic."

**Closing card:** repo summary, `make demo` one-liner, and the measured headline
numbers.

---

## Recording checklist

- [ ] Terminal cleared; `cd` into the repo root.
- [ ] `results/` populated (`make eval bench` run beforehand, but show it live where possible).
- [ ] `recordings/` directory exists and is git-ignored.
- [ ] Font large enough to read on a laptop; hide personal shell prompt/env.
- [ ] Say which machine the numbers come from.
- [ ] Export to `recordings/localrag_hero_demo.mp4`; do not commit the binary.
