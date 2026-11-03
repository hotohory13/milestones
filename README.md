# Milestones: Local LLM Profiling, Evaluation & Schema Extraction

A clean, student-style project implementing three core local LLM engineering milestones using an open 8B parameter model (`llama3.1:8b`) on an NVIDIA GeForce RTX 4050 GPU via Ollama:

- **Milestone 1**: Local Model Inference & Hardware Profiling (TTFT, Inter-Token Latency, and VRAM scaling from 1,024 to 8,192 tokens).
- **Milestone 2**: Automated Regression Evaluation (30 golden computer science questions, keyword assertions, and LLM-as-a-judge scoring).
- **Milestone 3**: Deterministic Schema Extraction Engine (Unconstrained sampling with retries vs. grammar-guided FSM decoding using Pydantic).

---

## Hardware & Environment Setup

- **GPU**: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB GDDR6 VRAM)
- **Driver / CUDA**: Driver 581.86 / CUDA 13.0
- **Model**: `llama3.1:8b` (4-bit quantized `Q4_K_M`, 8.0B parameters)
- **Local Engine**: Ollama (`http://localhost:11434`)
- **Python**: 3.10+

---

## Installation

```bash
pip install -r requirements.txt
```

Ensure Ollama is running and the model is downloaded:
```bash
ollama run llama3.1:8b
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

## Project Structure

```
milestones/
├── milestone_1.py            # Milestone 1: Hardware profiler (TTFT, ITL, VRAM)
├── milestone_1_results.csv   # Milestone 1: Output measurements CSV
├── milestone_2.py            # Milestone 2: 30 golden test cases + LLM judge
├── milestone_2_results.json  # Milestone 2: Output evaluation report JSON
├── milestone_3.py            # Milestone 3: Unconstrained vs FSM schema extraction
├── milestone_3_results.json  # Milestone 3: Output benchmark report JSON
├── requirements.txt          # Python dependencies (pydantic, pytest)
└── README.md                 # Complete documentation and analysis
```
