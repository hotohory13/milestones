# Milestones: Local LLM Engineering, Hybrid RAG & Autonomous ReAct Agent

A clean, student-style project implementing five core local LLM engineering milestones using an open 8B parameter model (`llama3.1:8b`) on an NVIDIA GeForce RTX 4050 GPU via Ollama:

- **Milestone 1**: Local Model Inference & Hardware Profiling (TTFT, Inter-Token Latency, and VRAM scaling from 1,024 to 8,192 tokens).
- **Milestone 2**: Automated Regression Evaluation (30 golden computer science questions, keyword assertions, and LLM-as-a-judge scoring).
- **Milestone 3**: Deterministic Schema Extraction Engine (Unconstrained sampling with retries vs. grammar-guided FSM decoding using Pydantic).
- **Milestone 4**: Self-Hosted Hybrid RAG Pipeline (ChromaDB vector DB, Dense embeddings + BM25 sparse retrieval, Reciprocal Rank Fusion, local cross-encoder reranker, and evaluation of Recall, Precision, and Faithfulness).
- **Milestone 5**: Self-Hosted ReAct Agent with Tool Execution (Autonomous local loop with SQLite database executor, Python calculation sandbox, local file search, deterministic recursion limits, and graceful error recovery).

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
├── requirements.txt          # Python dependencies (chromadb, pydantic, pytest)
└── README.md                 # Complete documentation and analysis
```
