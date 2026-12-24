# LocalRagHeroDemo

A question-answering assistant for maintenance manuals that runs on one machine, with no cloud calls. It searches the
documents, answers with a citation such as `INC-2026-001`, prefers the newest revision, and says
`INSUFFICIENT_EVIDENCE` when the documents do not hold the answer. It can answer with one search or through a
tool-calling agent, and this repository measures both.

**Measured on:** speed and search on an NVIDIA RTX A5000 (24 GB) and its machine's CPU; answers on an NVIDIA A40 (48 GB). Models ran in PyTorch 2.8 or
vLLM 0.10.0. Everything here fits in 24 GB.

## Results

Two document sets, 35 questions each, of which 5 have no answer in the documents:

- **Synthetic:** 40 short documents I wrote for an invented factory (204 chunks).
- **Real manuals:** public-domain US Army and FAA manuals (1,163 chunks), with the expected page checked for each question.

### Plain RAG against the agent

| Documents | Model | Method | Correct answer | Right document cited | Correct refusals | p50 / p95 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Real | Qwen2.5 7B | plain | **0.867** | **0.971** | 5 of 5 | 1.78 / 2.33 s |
| Real | Qwen2.5 7B | agent | 0.850 | 0.886 | 3 of 5 | 4.42 / 6.57 s |
| Real | Qwen2.5 0.5B | plain | 0.583 | 0.800 | 0 of 5 | 0.21 / 0.36 s |
| Real | Qwen2.5 0.5B | agent | 0.567 | 0.829 | 3 of 5 | 0.63 / 1.09 s |
| Synthetic | Qwen2.5 7B | plain | **0.900** | **0.814** | 5 of 5 | 1.38 / 2.01 s |
| Synthetic | Qwen2.5 7B | agent | 0.817 | 0.757 | 5 of 5 | 3.85 / 5.82 s |
| Synthetic | Qwen2.5 0.5B | plain | 0.767 | 0.600 | 0 of 5 | 0.25 / 0.32 s |
| Synthetic | Qwen2.5 0.5B | agent | 0.733 | 0.714 | 5 of 5 | 0.66 / 1.33 s |

**The agent did not earn its extra time.** With the 7B model it was no better overall and took more than twice as long. Its typical
mistake is to look up a machine or a value and answer from that, without searching the documents.

It did well on the job it was built for: all 5 synthetic questions about replaced values were right, against 4 of 5 for plain RAG. That took a
bug fix. The value lookup tool used to return the old value without saying it had been replaced, and the agent then got
only 2 of 5.

The agent also helped the 0.5B model refuse questions it could not answer. That comes mostly from the fixed rules around it: the 0.5B model picked
a valid tool itself in only 6% of questions, and the program's fallback plan did the rest.

### Search

30 answerable questions, all-MiniLM-L6-v2 embeddings:

| Method | Synthetic recall@5 | Synthetic MRR | Real recall@5 | Real MRR |
| --- | ---: | ---: | ---: | ---: |
| Dense (FAISS) | 0.900 | **0.729** | 0.933 | 0.747 |
| Keyword (BM25) | **0.967** | 0.727 | **0.967** | **0.906** |
| Hybrid | 0.933 | 0.704 | **0.967** | 0.853 |

Plain keyword search won on the real manuals, where the questions share exact terms with the text. A GPU gave the same
rankings as the CPU and built the real-manual index in 1.2 s instead of 11.5 s.

### Speed

12 prompts, 3 repetitions after a warm-up:

| Setup | Model | Tokens/s, one request | Tokens/s, 4 at once | First token | p50 / p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Transformers, CPU | 0.5B | 23 | | 141 ms | 5.60 / 5.91 s |
| Transformers, GPU | 0.5B | 51 | 183 | 27 ms | 2.51 / 2.86 s |
| vLLM, GPU | 0.5B | 276 | 872 | 17 ms | 0.47 / 0.53 s |
| vLLM, GPU | 7B | 43 | 165 | 37 ms | 2.99 / 3.06 s |

Latency is for one request at a time. All result files, with every answer, are in [`results/gpu/`](results/gpu/).

## What was checked and what was not

| Checked | Not checked |
| --- | --- |
| Search, answers and speed on an NVIDIA GPU and a CPU | NVIDIA NIM: the code uses the same API as vLLM, but I never ran a NIM container |
| Transformers and vLLM | TensorRT-LLM, more than one GPU, WSL2 |
| CPU and GPU Docker images build and start on a Mac | The GPU image on an NVIDIA machine |
| Test suite on a GPU machine and in CI | More than 4 requests at once |

## Run it

```bash
conda env create -f environment.yml && conda activate localrag
pip install -e ".[all]"
make corpus index demo
localrag ask "What is the current torque spec for the CNC-07 spindle clamp bolts?" --show-trace
```

To use vLLM, start it and point the program at it:

```bash
docker compose --profile vllm up -d vllm
export LOCALRAG_ENDPOINT=http://localhost:8000/v1
```

`make eval` and `make bench` repeat the measurements, and `make test` runs the tests. `--backend extractive` needs no model
and is what CI uses. The Docker, WSL2 and driver steps are in [`docs/PLAYBOOK.md`](docs/PLAYBOOK.md).

## How it works

1. Documents are split by section, and each chunk keeps its document ID, revision and date.
2. FAISS and BM25 each rank the chunks. The two rankings are merged, and replaced sections are moved down.
3. Plain RAG sends the top chunks to the model. The agent lets the model choose up to four calls to `search_docs`,
   `lookup_asset`, `get_spec_value` and `check_superseded`, with a fixed plan if the model does not name a valid tool.
4. The program checks the citations and numbers in the answer against the chunks it retrieved.

## Limitations

- 30 scored questions per set is few. One question moves a score by about 0.03, so small gaps mean little.
- "Correct answer" looks for expected text such as `52 N·m`. A right answer in other words counts as wrong. I fixed one
  such case, `15,000` against `15 000`, after seeing it in the results.
- I wrote both question sets, so they may suit this search method.
- "Right document cited" also counts citations the program adds by matching the answer to the chunks. The result files
  list the citations the model wrote itself separately.

## What I learned

- **An agent needs a baseline.** I expected the tool-calling agent to win. Only by running plain RAG on the same questions did I
  see that it was slower and, with the better model, less accurate.
- **Check the tools before blaming the agent.** My first results had the 7B agent far behind, at 0.700. Reading its wrong answers
  led me to a lookup tool that returned outdated values. With the tool fixed it reached 0.817.
- **A fallback can hide what the model does.** The small model looked like a working agent until I counted how often it
  chose a tool itself.
- **Real models send bad input.** One passed `"k": "asset_manual"` to the search tool and crashed the whole evaluation. Tool errors now go
  back to the model as text.
- **Check the results, not the exit code.** My first vLLM run finished "successfully" with 35 errors in 35 questions
  because the server had never started.
- **Keyword search is hard to beat on technical manuals.** I would start with BM25 and make anything more complex prove
  itself.

## License

MIT, see [LICENSE](LICENSE). The Army and FAA manual text is US government work in the public domain.
