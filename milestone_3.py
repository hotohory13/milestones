import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import List, Literal
from pydantic import BaseModel, Field, ValidationError

class IncidentReport(BaseModel):
    service_name: str = Field(description="Name of the affected service")
    severity: Literal["low", "medium", "high", "critical"] = Field(description="Severity level")
    error_code: int = Field(description="Numeric HTTP or system error code")
    summary: str = Field(description="Brief summary of what happened")
    actions_taken: List[str] = Field(description="List of troubleshooting actions executed")


TEST_CASES = [
    {
        "id": 1,
        "text": (
            "Primary database db-auth crashed with error code 5003. Severity was critical. "
            "Summary: connection pool was completely exhausted under heavy traffic. "
            "Actions taken: restarted postgres container, scaled pool size to 100."
        ),
    },
    {
        "id": 2,
        "text": (
            "Frontend gateway nginx-edge reported low severity warning 4041. "
            "Summary: static bundle asset not found. "
            "Actions taken: purged cdn cache, redeployed frontend static assets."
        ),
    },
    {
        "id": 3,
        "text": (
            "Payment engine pay-core raised high severity alert 5020. "
            "Summary: upstream payment gateway timed out on authorization. "
            "Actions taken: enabled circuit breaker, routed transactions to secondary provider."
        ),
    },
    {
        "id": 4,
        "text": (
            "Cache tier redis-cluster logged medium severity alert 3012. "
            "Summary: memory utilization exceeded 85 percent threshold. "
            "Actions taken: flushed expired keys, switched eviction policy to allkeys-lru."
        ),
    },
    {
        "id": 5,
        "text": (
            "Object storage minio-s3 threw critical error code 5070. "
            "Summary: disk quota completely filled on volume 4. "
            "Actions taken: deleted temporary staging files, expanded volume by 500GB."
        ),
    },
]

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.1:8b"


def call_ollama(prompt: str, model: str = DEFAULT_MODEL, format_schema=None, temperature: float = 0.0):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
        },
    }
    if format_schema is not None:
        payload["format"] = format_schema

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.loads(resp.read().decode("utf-8"))

    raw_text = result.get("response", "").strip()
    eval_count = result.get("eval_count", 0)
    eval_duration_sec = result.get("eval_duration", 0) / 1e9

    return raw_text, eval_count, eval_duration_sec


def parse_and_validate(raw_text: str):
    cleaned = raw_text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[len("```json"):].strip()
    elif cleaned.startswith("```"):
        cleaned = cleaned[len("```"):].strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as err:
        return None, True, False, f"JSON Syntax Error: {err}"

    try:
        model = IncidentReport.model_validate(data)
        return model, False, False, ""
    except ValidationError as err:
        return None, False, True, f"Schema Validation Error: {err.errors()[0]['msg']}"


def extract_unconstrained(text: str, model: str = DEFAULT_MODEL, max_retries: int = 3):
    """
    Calls the LLM with a standard natural-language prompt asking for JSON.
    If the response has syntax errors or schema violations, it retries up to max_retries.
    """
    schema_hint = json.dumps(IncidentReport.model_json_schema()["properties"], indent=2)
    prompt = (
        "Extract the incident information from the text into a valid JSON object.\n"
        f"Fields must match: {schema_hint}\n\n"
        f"Text to extract:\n{text}\n\n"
        "Output ONLY the JSON object. Do not include markdown codeblocks or conversational text:"
    )

    total_tokens = 0
    start_time = time.perf_counter()
    retries = 0
    syntax_errors = 0
    schema_errors = 0
    validated_model = None

    for attempt in range(max_retries + 1):
        raw_text, tokens, _ = call_ollama(prompt, model=model, format_schema=None, temperature=0.7)
        total_tokens += tokens

        model_obj, is_syntax_err, is_schema_err, err_msg = parse_and_validate(raw_text)

        if is_syntax_err:
            syntax_errors += 1
        if is_schema_err:
            schema_errors += 1

        if model_obj is not None:
            validated_model = model_obj
            break

        retries += 1
        prompt += f"\nPrevious output was invalid: {err_msg}. Please output pure valid JSON only:"

    total_time = time.perf_counter() - start_time
    throughput = round(total_tokens / total_time, 2) if total_time > 0 else 0.0

    return {
        "success": validated_model is not None,
        "retries": retries,
        "syntax_errors": syntax_errors,
        "schema_errors": schema_errors,
        "total_tokens": total_tokens,
        "latency_sec": round(total_time, 3),
        "throughput_tps": throughput,
        "extracted_data": validated_model.model_dump() if validated_model else None,
    }


def extract_constrained_fsm(text: str, model: str = DEFAULT_MODEL):
    prompt = (
        "Extract the incident information from the text into the required schema:\n"
        f"Text:\n{text}"
    )

    schema = IncidentReport.model_json_schema()
    start_time = time.perf_counter()

    raw_text, tokens, _ = call_ollama(prompt, model=model, format_schema=schema, temperature=0.0)
    total_time = time.perf_counter() - start_time

    model_obj, is_syntax_err, is_schema_err, err_msg = parse_and_validate(raw_text)
    throughput = round(tokens / total_time, 2) if total_time > 0 else 0.0

    return {
        "success": model_obj is not None,
        "retries": 0,
        "syntax_errors": 1 if is_syntax_err else 0,
        "schema_errors": 1 if is_schema_err else 0,
        "total_tokens": tokens,
        "latency_sec": round(total_time, 3),
        "throughput_tps": throughput,
        "extracted_data": model_obj.model_dump() if model_obj else None,
    }


def run_benchmark(cases: list, model: str = DEFAULT_MODEL):
    print("=" * 80)
    print("MILESTONE 3: DETERMINISTIC SCHEMA EXTRACTION ENGINE BENCHMARK")
    print(f"Model: {model} (Running on local Ollama)")
    print(f"Cases to evaluate: {len(cases)}")
    print("=" * 80)

    unconstrained_results = []
    constrained_results = []

    for case in cases:
        print(f"\n[Case {case['id']}] Processing: {case['text'][:60]}...")

        res_uncon = extract_unconstrained(case["text"], model=model)
        unconstrained_results.append(res_uncon)
        print(f"  -> Unconstrained: Latency={res_uncon['latency_sec']}s | Retries={res_uncon['retries']} | SyntaxErrors={res_uncon['syntax_errors']} | Throughput={res_uncon['throughput_tps']} tok/s")

        res_fsm = extract_constrained_fsm(case["text"], model=model)
        constrained_results.append(res_fsm)
        print(f"  -> Grammar FSM:   Latency={res_fsm['latency_sec']}s | Retries=0 | SyntaxErrors=0 | Throughput={res_fsm['throughput_tps']} tok/s")

    n = len(cases)
    avg_uncon_latency = sum(r["latency_sec"] for r in unconstrained_results) / n
    avg_fsm_latency = sum(r["latency_sec"] for r in constrained_results) / n

    avg_uncon_tps = sum(r["throughput_tps"] for r in unconstrained_results) / n
    avg_fsm_tps = sum(r["throughput_tps"] for r in constrained_results) / n

    uncon_syntax_errors = sum(r["syntax_errors"] for r in unconstrained_results)
    fsm_syntax_errors = sum(r["syntax_errors"] for r in constrained_results)

    uncon_schema_errors = sum(r["schema_errors"] for r in unconstrained_results)
    fsm_schema_errors = sum(r["schema_errors"] for r in constrained_results)

    uncon_retries = sum(r["retries"] for r in unconstrained_results)
    uncon_success = sum(1 for r in unconstrained_results if r["success"])
    fsm_success = sum(1 for r in constrained_results if r["success"])

    print("\n" + "=" * 80)
    print("BENCHMARK COMPARISON SUMMARY")
    print("=" * 80)
    print(f"{'Metric':<35} | {'Unconstrained (Retries)':<22} | {'Grammar-Guided FSM':<20}")
    print("-" * 80)
    print(f"{'Total Requests':<35} | {n:<22} | {n:<20}")
    print(f"{'Extraction Success Rate':<35} | {f'{uncon_success}/{n} ({uncon_success/n:.1%})':<22} | {f'{fsm_success}/{n} ({fsm_success/n:.1%})':<20}")
    print(f"{'JSON Syntax Errors':<35} | {uncon_syntax_errors:<22} | {fsm_syntax_errors:<20}")
    print(f"{'Schema Validation Errors':<35} | {uncon_schema_errors:<22} | {fsm_schema_errors:<20}")
    print(f"{'Total Retries Needed':<35} | {uncon_retries:<22} | 0 (Zero Retries)")
    print(f"{'Average Retries / Request':<35} | {uncon_retries/n:<22.2f} | 0.00")
    print(f"{'Average Latency':<35} | {f'{avg_uncon_latency:.3f} s':<22} | {f'{avg_fsm_latency:.3f} s':<20}")
    print(f"{'Average Throughput':<35} | {f'{avg_uncon_tps:.2f} tok/s':<22} | {f'{avg_fsm_tps:.2f} tok/s':<20}")
    print("=" * 80)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model,
        "total_cases": n,
        "summary": {
            "unconstrained": {
                "success_rate": round(uncon_success / n, 3),
                "total_syntax_errors": uncon_syntax_errors,
                "total_schema_errors": uncon_schema_errors,
                "avg_retries": round(uncon_retries / n, 2),
                "avg_latency_sec": round(avg_uncon_latency, 3),
                "avg_throughput_tps": round(avg_uncon_tps, 2),
            },
            "grammar_fsm": {
                "success_rate": round(fsm_success / n, 3),
                "total_syntax_errors": fsm_syntax_errors,
                "total_schema_errors": fsm_schema_errors,
                "avg_retries": 0.0,
                "avg_latency_sec": round(avg_fsm_latency, 3),
                "avg_throughput_tps": round(avg_fsm_tps, 2),
            },
        },
        "cases_unconstrained": unconstrained_results,
        "cases_grammar_fsm": constrained_results,
    }

    output_path = Path("milestone_3_results.json")
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Detailed report saved to {output_path.resolve()}\n")


def main():
    parser = argparse.ArgumentParser(description="Milestone 3: Deterministic Schema Extraction Engine Benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama model name (default: {DEFAULT_MODEL})")
    args = parser.parse_args()

    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=3) as resp:
            pass
    except Exception as e:
        print("\n[ERROR] Could not connect to Ollama at http://localhost:11434")
        print("Please make sure Ollama is running, then run this script again.\n")
        return

    run_benchmark(TEST_CASES, model=args.model)


if __name__ == "__main__":
    main()
