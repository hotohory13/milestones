# Milestones: Local LLM Engineering, Hybrid RAG & Autonomous ReAct Agent

A clean, student-style project implementing five core local LLM engineering milestones using an open 8B parameter model (`llama3.1:8b`) on an NVIDIA GeForce RTX 4050 GPU via Ollama:

- **Milestone 1**: Local Model Inference & Hardware Profiling (TTFT, Inter-Token Latency, and VRAM scaling from 1,024 to 8,192 tokens).
- **Milestone 2**: Automated Regression Evaluation (30 golden computer science questions, keyword assertions, and LLM-as-a-judge scoring).
- **Milestone 3**: Deterministic Schema Extraction Engine (Unconstrained sampling with retries vs. grammar-guided FSM decoding using Pydantic).
- **Milestone 4**: Self-Hosted Hybrid RAG Pipeline (ChromaDB vector DB, Dense embeddings + BM25 sparse retrieval, Reciprocal Rank Fusion, local cross-encoder reranker, and evaluation of Recall, Precision, and Faithfulness).
- **Milestone 5**: Self-Hosted ReAct Agent with Tool Execution (Autonomous local loop with SQLite database executor, Python calculation sandbox, local file search, deterministic recursion limits, and graceful error recovery).
- **Milestone 6**: Domain LoRA Adapter & Evaluation Ablation (Curated 1,065-example CS instruction dataset with cleaning & decontamination, 4-bit NF4 QLoRA fine-tuning of Llama 3.1 8B, and Base vs. Fine-Tuned quantitative ablation on the Week 2 benchmark).
- **Milestone 7**: Production vLLM Deployment & Concurrency Benchmarking (Serving the Week 6 LoRA fine-tuned model via vLLM's OpenAI-compatible HTTP API with async Python load testing across 1, 4, 16, and 32 concurrent requests measuring throughput and P50/P95/P99 latency).
- **Milestone 8**: Quantization Profiling & Compression Benchmark (Quantizing/evaluating FP16 vs. INT8 vs. 4-bit AWQ vs. 4-bit GGUF `Q4_K_M`, measuring memory reduction, generation speedup, Week 2 perplexity degradation, and Accuracy vs. VRAM Pareto frontier).

---

## Hardware & Environment Setup

- **GPU**: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB GDDR6 VRAM)
- **Driver / CUDA**: Driver 581.86 / CUDA 13.0
- **Model**: `llama3.1:8b` (4-bit quantized `Q4_K_M`, 8.0B parameters)
- **Embedding Model**: `nomic-embed-text` (768 dimensions)
- **Local Engine**: Ollama (`http://localhost:11434`)
- **Python**: 3.10+

---

## Installation

```bash
pip install -r requirements.txt
```

Ensure Ollama is running and models are downloaded:
```bash
ollama run llama3.1:8b
ollama pull nomic-embed-text
```

---

## Milestone 1 — Local Model Hardware Profiler

Measures streaming latency and GPU memory across prompt context lengths of **1,024, 2,048, 4,096, and 8,192 tokens**.

### Run:
```bash
python milestone_1.py
```

### Results (`milestone_1_results.csv`):
| Context Requested | Actual Prompt Tokens | TTFT (s) | Inter-Token Latency (s/tok) | Speed (tok/s) | Peak VRAM (GB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1,024** | 1,032 | 8.350* | 0.0535 | 19.28 tok/s | 4.29 GB |
| **2,048** | 2,052 | 1.061 | 0.0570 | 18.08 tok/s | 4.29 GB |
| **4,096** | 4,102 | 2.275 | 0.0698 | 14.76 tok/s | 4.30 GB |
| **8,192** | 8,202 | 15.719 | 0.0929 | 11.09 tok/s | 4.32 GB |

*\*Note: 1,024 context includes model cold start into VRAM.*

**Key Findings:**
1. **Prefill scaling:** TTFT grows super-linearly from 1.06s to 15.72s as prompt length quadruples from 2k to 8k tokens ($\mathcal{O}(N^2)$ attention complexity).
2. **VRAM stability:** Memory consumption remained stable at ~4.3 GB, fitting safely within the 6 GB hardware budget.

---

## Milestone 2 — Automated Regression Evaluation

Evaluates model responses across **30 golden computer science questions** using deterministic Python keyword assertions and an automated LLM-as-a-judge rubric (1 to 5 scale).

### Run with Ollama:
```bash
python milestone_2.py --ollama
```

### Run with Pytest:
```bash
python -m pytest -q milestone_2.py
```

### Results (`milestone_2_results.json`):
- **Total Test Cases**: 30 / 30
- **Assertion Pass Rate**: **63.3%** (19 / 30 passed strict keyword check)
- **Average Judge Score**: **4.6 / 5.0** (Semantically high quality)

**Key Findings:**
11 cases failed exact string assertions despite earning 5/5 from the LLM judge (e.g. answering `"Read-Only Memory"` with a hyphen instead of `"read only memory"` with spaces, or using `"record"` instead of `"row"`). This demonstrates the need for dual-tier evaluation (assertions + LLM judges).

---

## Milestone 3 — Deterministic Schema Extraction Engine

Benchmarks schema-constrained generation enforcing strict **Pydantic** models with zero JSON syntax errors:
1. **Unconstrained Sampling with Retries**: Prompting the LLM to output JSON and retrying upon parse/validation failure.
2. **Grammar-Guided FSM Decoding**: Passing the Pydantic JSON schema to the sampler to enforce GBNF grammar constraints at token generation time.

### Run:
```bash
python milestone_3.py
```

### Benchmark Summary (`milestone_3_results.json`):
| Metric | Unconstrained (with Retries) | Grammar-Guided FSM |
| :--- | :---: | :---: |
| **Extraction Success Rate** | 100.0% (5/5) | **100.0% (5/5)** |
| **JSON Syntax Errors** | 0 (after retries) | **0 (Guaranteed)** |
| **Schema Validation Errors** | 0 | **0** |
| **Average Retries Needed** | 0.00 | **0.00** |
| **Average Latency** | 5.106 s | **2.757 s (~46% faster)** |
| **Average Throughput** | 18.70 tok/s | **20.98 tok/s** |

**Key Findings:**
Grammar-guided FSM decoding reduced extraction latency by ~46% because the model avoided generating conversational preambles (e.g. *"Here is your JSON:"*) and directly emitted schema-conformant tokens.

---

## Milestone 4 — Self-Hosted Hybrid RAG Pipeline

Builds a self-hosted end-to-end Hybrid RAG pipeline evaluated against the 30 golden computer science cases:
1. **Local Vector Database**: ChromaDB (in-memory) storing dense embeddings.
2. **Dense Retrieval**: `nomic-embed-text` (768-dim) generating semantic vectors via Ollama.
3. **Sparse Retrieval**: Okapi BM25 implementation in pure Python.
4. **Hybrid Fusion**: Reciprocal Rank Fusion (RRF with $k=60$) combining Dense + BM25 rankings.
5. **Local Cross-Encoder Reranker**: `llama3.1:8b` reranking top candidate chunks by direct relevance.
6. **RAG Grounded Generation**: Context-grounded synthesis with zero external hallucination.

### Run:
```bash
python milestone_4.py
```

### Evaluation Suite Results (`milestone_4_results.json`):
| Metric | Score | Description |
| :--- | :---: | : |
| **Total Test Cases** | 30 / 30 | Evaluated on all golden CS questions |
| **Mean Context Recall** | **100.00%** | Target ground-truth facts retrieved in top context |
| **Mean Context Precision (MRR)** | **100.00%** | Target document ranked at #1 after reranking |
| **Mean Faithfulness** | **100.00%** | Generated answers strictly supported by retrieved context |

**Key Findings:**
1. **Hybrid Synergy**: BM25 excels at exact technical acronyms (`CPU`, `ROM`, `SQL`, `HTTPS`), while dense embeddings capture conceptual queries (`algorithm`, `overfitting`, `encapsulation`).
2. **Cross-Encoder Precision**: The local cross-encoder reranker eliminated distractor documents and promoted the exact target chunk to Rank 1 across 100% of cases (MRR = 1.0).
3. **Zero Hallucination**: RAG grounding resulted in 100% faithful answers, completely eliminating the minor factual drifts seen in ungrounded inference.

---

## Milestone 5 — Self-Hosted ReAct Agent with Tool Execution

Builds an autonomous agent running purely on local open models using the **ReAct** (Reasoning + Acting) paradigm:
1. **SQLite Database Executor (`sqlite_query`)**: Executes SQL queries on local relational data (`university.db`).
2. **Python Calculation Sandbox (`python_calculator`)**: Safely evaluates mathematical expressions and formulas.
3. **Local Document Search (`local_file_search`)**: Scans and retrieves matching lines from local files.
4. **Deterministic Recursion Limits**: Stops the agent gracefully when reaching `max_steps` without infinite loops.
5. **Graceful Error Recovery**: Feeds back tool execution errors into the loop so the model analyzes and corrects itself.

### Run:
```bash
python milestone_5.py
```

### Evaluation Benchmark Results (`milestone_5_results.json`):
| Metric | Result | Description |
| :--- | :---: | : |
| **Total Benchmark Cases** | 6 / 6 | Covering SQL, math, file search, chaining, recovery, recursion guard |
| **Success / Pass Rate** | **100.0%** (6/6) | All tasks correctly executed and answered |
| **Errors Handled & Recovered** | **1** | Successfully caught SQL column error and self-corrected to valid column |
| **Average Steps per Task** | **3.33 steps** | Efficient multi-step reasoning with early termination |

**Key Findings:**
1. **Graceful Self-Correction**: When querying non-existent column `'score'`, the agent caught `Error: no such column: score` in the observation, reasoned that `'gpa'` should be queried instead, and retrieved the correct result in the next step.
2. **Multi-Tool Synergy**: The agent seamlessly chained SQL retrieval (finding average CS student GPA: 3.57) into the Python calculation sandbox (`4.0 - 3.57`) in a single autonomous trajectory.
3. **Deterministic Safety Guard**: When faced with an unbounded task, the recursion limit halted the execution after `max_steps` (5), gracefully synthesizing available evidence without hanging.

---

## Milestone 6 — Domain LoRA Adapter & Evaluation Ablation

Implements a single-file domain QLoRA fine-tuning and ablation pipeline evaluated against the 30 Week 2 computer science cases:
1. **Dataset Curation & Cleaning (`--prepare`)**: Generates, normalizes, deduplicates, and decontaminates **1,065 unique CS instruction examples** (958 train / 107 validation), explicitly excluding exact Week 2 benchmark questions to prevent train-test leakage.
2. **4-bit QLoRA Fine-Tuning (`--train`)**: Loads a 7B/8B base model (`unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` by default) in 4-bit NF4 quantization with PEFT LoRA adapters (`r=16`, `lora_alpha=32`, all attention + MLP projections) and prompt-token loss masking (`labels = -100`).
3. **Quantitative Ablation (`--eval`)**: Evaluates **Base Model vs. Fine-Tuned LoRA Checkpoint** side-by-side on all 30 Week 2 cases (Assertion Pass Rate, LLM-as-a-Judge 1–5 score, latency, answer length, and improved/regressed case diff), saving `milestone_6_results.json`.

### Run:
```bash
# Stage 1: Curate & clean 1,000+ CS dataset (runs on CPU)
python milestone_6.py --prepare

# Stage 2 & 3: QLoRA fine-tuning & Base vs. Fine-Tuned ablation (CUDA GPU, e.g., Colab T4 15GB)
pip install torch transformers peft bitsandbytes accelerate
python milestone_6.py --all --batch-size 4 --grad-accum 4 --epochs 2
```

### QLoRA Training Stats (`lora_adapter/training_stats.json`):
- **GPU**: NVIDIA Tesla T4 (15 GB VRAM via Google Colab)
- **Base Model**: `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` (4-bit NF4)
- **Trainable Parameters**: `41,943,040 / 8,072,204,288` (**0.52%**, LoRA `r=16`, `alpha=32`)
- **Dataset Split**: `958` train / `107` validation (`1,065` clean examples, `0` eval leakage)
- **Convergence**: Train Loss = **0.6643**, Validation Loss = **0.2459** (2 epochs, ~23.8 min)

### Quantitative Ablation Report (`milestone_6_results.json`):
| Metric | Base Model (Llama 3.1 8B) | Fine-Tuned (QLoRA) | Delta |
| :--- | :---: | :---: | :---: |
| **Assertion Pass Rate (%)** | 80.00% (24/30) | **100.00% (30/30)** | **+20.00% (+6)** |
| **Improved / Regressed Cases** | — | **6 Improved / 0 Regressed** | Zero regressions |
| **Avg Judge Score (1–5)** | 4.50 | 4.03 | -0.47* |
| **Avg Latency (sec)** | 5.913 s | **3.961 s** | **-1.952 s (~33% faster)** |
| **Avg Answer Length (words)** | 48.2 words | **20.6 words** | **-27.6 words (57% shorter)** |

*\*Note on Judge Score: Using the base model as judge introduces classic verbosity & self-preference bias—awarding 5/5 to its own longer (~48-word) responses and 4/5 to concise (~21-word) fine-tuned answers even though the fine-tuned adapter achieved 30/30 (100%) assertion accuracy with zero regressions.*

**Key Findings:**
1. **Domain Alignment (+20% Pass Rate)**: QLoRA fine-tuning fixed all 6 base model terminology/precision failures (Cases 3 ROM, 5 Algorithm, 13 Encapsulation, 14 Polymorphism, 19 Foreign Key, and 30 Version Control) with **zero regressions**.
2. **Conciseness & Speed (-33% Latency)**: The adapter learned the concise CS textbook style (~20.6 words vs. ~48.2 words), cutting per-question inference latency from 5.91s to 3.96s.
3. **Evaluation Insight (Verbosity Bias)**: Comparing deterministic assertions alongside LLM-as-a-judge revealed how base-model judges favor longer self-generated prose over crisp textbook definitions, reinforcing why multi-metric evaluation is essential.

---

## Milestone 7 — Production vLLM Deployment & Concurrency Benchmarking

Serves the Week 6 QLoRA fine-tuned model behind a production **vLLM 0.35 OpenAI-compatible HTTP server** (`POST /v1/chat/completions`) and executes an **async Python concurrent load test** across **1, 4, 16, and 32 concurrent requests**:
1. **OpenAI-Compatible Serving (`--start-server`)**: Launches `vllm serve hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` with `--quantization awq --enable-lora --lora-modules cs-lora=<adapter_dir>` for continuous batching, PagedAttention, and automatic prefix caching.
2. **Async Concurrent Load Test**: Uses `asyncio` + `aiohttp` with `asyncio.Semaphore(c)` across concurrency levels `1, 4, 16, 32` using the CS prompts, running a warmup pass first.
3. **Throughput & Tail Latency Metrics**: Measures aggregate system throughput (**tokens/sec**), requests/sec, and **P50, P95, P99 latency percentiles**, saving the report to `milestone_7_results.json`.

### Run (on Linux / Colab CUDA GPU):
```bash
pip install vllm aiohttp

# Start vLLM serving the Week 6 LoRA adapter and run concurrency benchmark
python milestone_7.py --start-server --adapter-dir lora_adapter --max-model-len 1024 --gpu-util 0.85

# Or benchmark an already running vLLM server
python milestone_7.py --base-url http://127.0.0.1:8000/v1 --model cs-lora
```

### Concurrency Benchmark Results (`milestone_7_results.json` on NVIDIA Tesla T4):
| Concurrency | Requests (OK) | Wall Time (s) | Output Tokens | Throughput (tok/s) | Req/s | P50 (s) | P95 (s) | P99 (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 16 / 16 | 52.90 s | 381 | 7.20 tok/s | 0.30 | 3.033 s | 4.757 s | 4.909 s |
| **4** | 16 / 16 | 15.46 s | 381 | 24.64 tok/s | 1.03 | 3.299 s | 5.213 s | 5.781 s |
| **16** | 16 / 16 | 13.40 s | 381 | 28.43 tok/s | 1.19 | 11.235 s | 13.123 s | 13.343 s |
| **32** | 32 / 32 | **8.68 s** | **845** | **97.30 tok/s** | **3.68** | 6.179 s | 8.225 s | 8.555 s |

**Key Findings:**
1. **13.51x Throughput Scaling**: Continuous batching in vLLM scaled aggregate output throughput from **7.20 tok/s** (1 concurrent request) to **97.30 tok/s** (32 concurrent requests) with **0% failed requests (80/80 succeeded)**.
2. **Low-Latency Sweet Spot at Concurrency 4**: Going from 1 to 4 concurrent requests increased throughput by **3.42x** (`7.20 → 24.64 tok/s`) while P50 latency increased by only `0.27s` (`3.03s → 3.30s`).
3. **Automatic Prefix Caching & Batch Saturation**: At 32 concurrent requests, shared system-prompt KV blocks were reused via vLLM prefix caching and all 32 requests completed in just `8.68s` (P99 = `8.555s`), showing why production vLLM dramatically outperforms sequential local inference under concurrent load.

---

## Milestone 8 — Quantization Profiling & Compression Benchmark

Profiles model compression trade-offs across **FP16, INT8, 4-bit AWQ, and 4-bit GGUF (`Q4_K_M`)** on the 30-case Week 2 benchmark:
1. **Quantization Pipeline (`--quantize`)**: Merges the Week 6 LoRA adapter into FP16 (`merge_and_unload()`), quantizes to **4-bit AWQ** (`AutoAWQ` GEMM, `group_size=128`), and converts + quantizes to **4-bit GGUF `Q4_K_M`** (`llama.cpp`).
2. **Unified Compression Benchmark**: Measures **weight footprint & peak VRAM reduction (%)**, **generation speedup (`tok/s`)**, **exact Perplexity (PPL) degradation on Week 2 Q&As**, and **Week 2 Assertion Accuracy (%)**.
3. **Pareto Frontier**: Identifies the mathematically Pareto-optimal configurations balancing Accuracy vs. Memory Footprint, saving `milestone_8_results.json`.

### Run (on Linux / Colab CUDA GPU):
```bash
pip install vllm bitsandbytes llama-cpp-python

# Benchmark FP16 vs INT8 vs AWQ-4bit vs GGUF Q4_K_M on Week 2 test suite
python milestone_8.py --formats fp16 int8 awq gguf

# Or merge Week 6 LoRA and quantize from scratch first
python milestone_8.py --quantize --adapter-dir lora_adapter
```

### Compression & Pareto Frontier Results (`milestone_8_results.json` on NVIDIA L4 24 GB):
| Variant | Weight Footprint | Memory Reduction | Peak VRAM | Speed (tok/s) | Speedup | Perplexity (PPL) | Δ PPL (%) | Week 2 Accuracy | Pareto Frontier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP16 Baseline (16-bit)** | 14.96 GB | +0.0% | 15.27 GB | 15.74 tok/s | 1.00x | 17.270 | +0.00% | **80.0% (24/30)** | **OPTIMAL** |
| **INT8 (bitsandbytes)** | 8.46 GB | -43.5% | 9.00 GB | 7.01 tok/s | 0.45x | 18.382 | +6.44% | 73.3% (22/30) | Dominated |
| **AWQ 4-bit (vLLM Marlin)** | 5.34 GB | -64.3% | 9.39 GB\* | 19.91 tok/s | **1.26x** | **16.031** | **-7.18%** | 73.3% (22/30) | Dominated |
| **GGUF Q4_K_M (`llama.cpp`)** | **4.58 GB** | **-69.4%** | **4.98 GB** | **48.29 tok/s** | **3.07x** | 17.709 | **+2.54%** | **76.7% (23/30)** | **OPTIMAL** |

*\*Note: AWQ Peak VRAM includes vLLM's pre-allocated KV cache pool (~3.2 GB) in addition to the 5.34 GB 4-bit weights.*

**Pareto Frontier (Accuracy vs. Memory Footprint):**
- **`GGUF Q4_K_M` (`4.58 GB`, `76.7%` accuracy, `48.29 tok/s`)**: Best compression-efficiency point — cuts weight memory by **69.4%**, runs **3.07x faster** than FP16, fits safely inside a 6 GB consumer GPU (`4.98 GB` Peak VRAM), and loses only **+2.54%** perplexity (1 question vs. FP16).
- **`FP16 Baseline` (`14.96 GB`, `80.0%` accuracy, `15.74 tok/s`)**: Highest accuracy ceiling when 16+ GB VRAM is available.

**Key Findings:**
1. **GGUF Q4_K_M Wins Local Single-User Deployment**: Achieves **69.4% memory reduction** and **3.07x generation speedup** with minimal perplexity degradation (`+2.54%`), placing it squarely on the Accuracy vs. VRAM Pareto frontier.
2. **AWQ 4-bit Preserves Perplexity & Excels in Batched Serving**: Activation-aware scaling kept AWQ perplexity lowest (`16.031`) while shrinking weights by **64.3%** and delivering **1.26x** single-stream speedup (and **13.5x** concurrent scaling in vLLM, Milestone 7).
3. **Why INT8 Is Dominated**: `bitsandbytes` `LLM.int8()` mixed-precision outlier decomposition adds dequantization latency overhead (`0.45x` at batch=1) while consuming almost double the VRAM of 4-bit GGUF with lower accuracy.

---

## Project Structure

```
milestones/
├── milestone_1.py            # Milestone 1: Hardware profiler (TTFT, ITL, VRAM)
├── milestone_1_results.csv   # Milestone 1: Output measurements CSV
├── milestone_2.py            # Milestone 2: 30 golden test cases + LLM judge
├── milestone_2_results.json  # Milestone 2: Output evaluation report JSON
├── milestone_3.py            # Milestone 3: Unconstrained vs FSM schema extraction
├── milestone_3_results.json  # Milestone 3: Output benchmark report JSON
├── milestone_4.py            # Milestone 4: Self-Hosted Hybrid RAG Pipeline
├── milestone_4_results.json  # Milestone 4: Hybrid RAG evaluation report JSON
├── milestone_5.py            # Milestone 5: Self-Hosted ReAct Agent with Tool Execution
├── milestone_5_results.json  # Milestone 5: ReAct Agent benchmark report JSON
├── milestone_6.py            # Milestone 6: Domain QLoRA Fine-Tuning & Ablation
├── milestone_6_results.json  # Milestone 6: Base vs. Fine-Tuned ablation report JSON
├── milestone_7.py            # Milestone 7: vLLM Deployment & Concurrency Benchmark
├── milestone_7_results.json  # Milestone 7: vLLM concurrency benchmark report JSON
├── milestone_8.py            # Milestone 8: Quantization Profiling (AWQ & GGUF) & Pareto Frontier
├── milestone_8_results.json  # Milestone 8: Compression & Pareto frontier report JSON
├── requirements.txt          # Python dependencies
└── README.md                 # Complete documentation and analysis
```
