import argparse
import asyncio
import json
import math
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE_MODEL = "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
DEFAULT_ADAPTER_DIR = "lora_adapter"
DEFAULT_SERVED_MODEL = "cs-lora"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_OUT_FILE = "milestone_7_results.json"
CONCURRENCY_LEVELS = [1, 4, 16, 32]

SYSTEM_MSG = (
    "You are a concise Computer Science tutor. "
    "Answer each computer science question clearly and accurately in one or two sentences."
)

# 30 Computer Science prompts from Week 2 benchmark
PROMPTS = [
    "What does CPU stand for?",
    "What is RAM used for?",
    "What does ROM mean?",
    "What is an operating system?",
    "What is an algorithm?",
    "What is a variable?",
    "What is a loop in programming?",
    "What is a function?",
    "What does OOP stand for?",
    "What is a class in OOP?",
    "What is an object in OOP?",
    "What is inheritance?",
    "What is encapsulation?",
    "What is polymorphism?",
    "What is a database?",
    "What does SQL stand for?",
    "What does SELECT do in SQL?",
    "What is a primary key?",
    "What is a foreign key?",
    "What is an IP address?",
    "What is HTTP?",
    "What is HTTPS?",
    "What is encryption?",
    "What is a hash function?",
    "What is machine learning?",
    "What is supervised learning?",
    "What is overfitting?",
    "What is a neural network?",
    "What is an API?",
    "What is version control?",
]


def percentile(values, p):
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ordered[int(k)]
    return ordered[f] * (c - k) + ordered[c] * (k - f)


def build_vllm_command(
    base_model: str,
    adapter_dir: Path,
    served_model: str,
    host: str,
    port: int,
    max_model_len: int,
    gpu_util: float,
    max_lora_rank: int,
):
    cmd = [
        "vllm",
        "serve",
        base_model,
        "--host",
        host,
        "--port",
        str(port),
        "--dtype",
        "half",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_util),
        "--enforce-eager",
    ]
    if "awq" in base_model.lower():
        cmd.extend(["--quantization", "awq"])

    if adapter_dir and adapter_dir.exists() and (adapter_dir / "adapter_config.json").exists():
        cmd.extend([
            "--enable-lora",
            "--lora-modules",
            f"{served_model}={adapter_dir.resolve()}",
            "--max-lora-rank",
            str(max_lora_rank),
        ])
    else:
        cmd.extend(["--served-model-name", served_model])

    return cmd


def check_vllm_models(base_url: str, timeout: float = 3.0):
    url = f"{base_url.rstrip('/')}/models"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return [m.get("id", "") for m in data.get("data", [])]


def start_vllm_server(args):
    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else None
    cmd = build_vllm_command(
        base_model=args.base_model,
        adapter_dir=adapter_dir,
        served_model=args.model,
        host=args.host,
        port=args.port,
        max_model_len=args.max_model_len,
        gpu_util=args.gpu_util,
        max_lora_rank=args.max_lora_rank,
    )
    print("[vLLM] Starting OpenAI-compatible server...")
    print("[vLLM] Command:", " ".join(cmd), flush=True)

    log_file = Path("vllm_server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)

    deadline = time.perf_counter() + args.startup_timeout
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            log_file.close()
            tail = Path("vllm_server.log").read_text(encoding="utf-8", errors="ignore")[-2000:]
            raise RuntimeError(f"vLLM server exited early (code {proc.returncode}). Log tail:\n{tail}")
        try:
            models = check_vllm_models(args.base_url, timeout=2.0)
            if models:
                print(f"[vLLM] Server ready! Available models: {models}", flush=True)
                return proc, log_file
        except Exception:
            time.sleep(2.0)

    proc.terminate()
    log_file.close()
    raise TimeoutError(f"vLLM server did not become ready within {args.startup_timeout}s.")


def post_chat_sync(url: str, payload: dict, timeout: float):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer EMPTY",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def send_one_request(
    session,
    url: str,
    model_name: str,
    question: str,
    max_tokens: int,
    timeout: float,
    sem: asyncio.Semaphore,
):
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": f"Answer briefly in one or two sentences: {question}"},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    async with sem:
        t0 = time.perf_counter()
        try:
            if session is not None:
                async with session.post(url, json=payload, timeout=timeout) as resp:
                    if resp.status != 200:
                        text = await resp.text()
                        return {"ok": False, "latency": time.perf_counter() - t0, "error": f"HTTP {resp.status}: {text[:120]}"}
                    body = await resp.json()
            else:
                body = await asyncio.to_thread(post_chat_sync, url, payload, timeout)

            latency = time.perf_counter() - t0
            usage = body.get("usage", {})
            content = body["choices"][0]["message"]["content"].strip()
            comp_tokens = int(usage.get("completion_tokens", max(1, len(content.split()))))
            prompt_tokens = int(usage.get("prompt_tokens", 0))
            return {
                "ok": True,
                "latency": latency,
                "completion_tokens": comp_tokens,
                "prompt_tokens": prompt_tokens,
                "sample": content[:100],
            }
        except Exception as e:
            return {"ok": False, "latency": time.perf_counter() - t0, "error": str(e)}


async def run_concurrency_level(
    base_url: str,
    model_name: str,
    concurrency: int,
    total_requests: int,
    max_tokens: int,
    timeout: float,
):
    url = f"{base_url.rstrip('/')}/chat/completions"
    sem = asyncio.Semaphore(concurrency)

    aiohttp_mod = None
    try:
        import aiohttp
        aiohttp_mod = aiohttp
    except ImportError:
        aiohttp_mod = None

    t_start = time.perf_counter()
    if aiohttp_mod is not None:
        connector = aiohttp_mod.TCPConnector(limit=0)
        client_timeout = aiohttp_mod.ClientTimeout(total=timeout)
        headers = {"Content-Type": "application/json", "Authorization": "Bearer EMPTY"}
        async with aiohttp_mod.ClientSession(connector=connector, timeout=client_timeout, headers=headers) as session:
            tasks = [
                send_one_request(
                    session, url, model_name, PROMPTS[i % len(PROMPTS)], max_tokens, timeout, sem
                )
                for i in range(total_requests)
            ]
            results = await asyncio.gather(*tasks)
    else:
        tasks = [
            send_one_request(
                None, url, model_name, PROMPTS[i % len(PROMPTS)], max_tokens, timeout, sem
            )
            for i in range(total_requests)
        ]
        results = await asyncio.gather(*tasks)

    wall_time = time.perf_counter() - t_start

    ok_rows = [r for r in results if r["ok"]]
    err_rows = [r for r in results if not r["ok"]]
    latencies = [r["latency"] for r in ok_rows]
    total_out_tokens = sum(r["completion_tokens"] for r in ok_rows)
    total_in_tokens = sum(r["prompt_tokens"] for r in ok_rows)

    throughput_tps = round(total_out_tokens / wall_time, 2) if wall_time > 0 else 0.0
    rps = round(len(ok_rows) / wall_time, 2) if wall_time > 0 else 0.0

    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "succeeded": len(ok_rows),
        "failed": len(err_rows),
        "wall_time_sec": round(wall_time, 3),
        "total_prompt_tokens": total_in_tokens,
        "total_output_tokens": total_out_tokens,
        "throughput_tok_per_sec": throughput_tps,
        "requests_per_sec": rps,
        "latency_mean_sec": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "latency_p50_sec": round(percentile(latencies, 50), 3),
        "latency_p95_sec": round(percentile(latencies, 95), 3),
        "latency_p99_sec": round(percentile(latencies, 99), 3),
        "sample_errors": [e["error"] for e in err_rows[:3]],
    }


async def run_benchmark(args):
    models = check_vllm_models(args.base_url, timeout=5.0)
    model_name = args.model
    if model_name not in models and models:
        print(f"[Info] Requested model '{model_name}' not in {models}; using '{models[0]}'", flush=True)
        model_name = models[0]

    print("=" * 84)
    print("   Milestone 7: Production vLLM Deployment & Concurrency Benchmark")
    print(f"   Endpoint: {args.base_url} | Served Model: {model_name}")
    print("=" * 84, flush=True)

    # Warmup request to initialize CUDA graphs and LoRA adapter cache
    print("[Warmup] Sending 1 warmup request...", flush=True)
    warm = await run_concurrency_level(args.base_url, model_name, 1, 1, args.max_tokens, args.timeout)
    if warm["failed"] > 0:
        raise RuntimeError(f"Warmup request failed: {warm['sample_errors']}")
    print(f"[Warmup] Done in {warm['wall_time_sec']:.2f}s ({warm['total_output_tokens']} tokens)\n", flush=True)

    level_results = []
    print(
        f"{'Conc':<6} | {'Reqs':<6} | {'OK':<5} | {'Wall(s)':<8} | {'OutTok':<7} | "
        f"{'Tok/s':<8} | {'Req/s':<6} | {'P50(s)':<7} | {'P95(s)':<7} | {'P99(s)':<7}"
    )
    print("-" * 84, flush=True)

    for c in args.levels:
        n_reqs = max(c, args.min_requests)
        res = await run_concurrency_level(
            base_url=args.base_url,
            model_name=model_name,
            concurrency=c,
            total_requests=n_reqs,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        )
        level_results.append(res)
        print(
            f"{res['concurrency']:<6} | {res['total_requests']:<6} | {res['succeeded']:<5} | "
            f"{res['wall_time_sec']:<8.2f} | {res['total_output_tokens']:<7} | "
            f"{res['throughput_tok_per_sec']:<8.2f} | {res['requests_per_sec']:<6.2f} | "
            f"{res['latency_p50_sec']:<7.3f} | {res['latency_p95_sec']:<7.3f} | {res['latency_p99_sec']:<7.3f}",
            flush=True,
        )

    print("=" * 84)
    base_tps = level_results[0]["throughput_tok_per_sec"] if level_results else 0.0
    peak_tps = max((r["throughput_tok_per_sec"] for r in level_results), default=0.0)
    speedup = round(peak_tps / base_tps, 2) if base_tps > 0 else 0.0
    print(f"Single-Request Throughput : {base_tps:.2f} tok/s")
    print(f"Peak Batched Throughput   : {peak_tps:.2f} tok/s ({speedup}x scaling via continuous batching)")
    print("=" * 84, flush=True)

    report = {
        "endpoint": args.base_url,
        "served_model": model_name,
        "base_model": args.base_model,
        "adapter_dir": args.adapter_dir,
        "max_tokens": args.max_tokens,
        "concurrency_levels": args.levels,
        "single_request_tps": base_tps,
        "peak_throughput_tps": peak_tps,
        "throughput_scaling_x": speedup,
        "results": level_results,
    }

    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[OK] Benchmark results saved to {out_path.resolve()}\n", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description="Milestone 7: vLLM Serving & Concurrency Benchmark")
    parser.add_argument("--start-server", action="store_true", help="Launch local vLLM OpenAI server before benchmarking")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base 7B/8B Hugging Face model")
    parser.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_DIR, help="Path to Week 6 LoRA adapter directory")
    parser.add_argument("--model", default=DEFAULT_SERVED_MODEL, help="Served model / LoRA name for OpenAI API")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible vLLM base URL")
    parser.add_argument("--host", default="127.0.0.1", help="Host for vLLM server")
    parser.add_argument("--port", type=int, default=8000, help="Port for vLLM server")
    parser.add_argument("--max-model-len", type=int, default=2048, help="vLLM max_model_len")
    parser.add_argument("--gpu-util", type=float, default=0.88, help="vLLM gpu_memory_utilization")
    parser.add_argument("--max-lora-rank", type=int, default=16, help="Max LoRA rank for vLLM")
    parser.add_argument("--startup-timeout", type=int, default=300, help="Seconds to wait for vLLM startup")
    parser.add_argument("--levels", type=int, nargs="+", default=CONCURRENCY_LEVELS, help="Concurrency levels")
    parser.add_argument("--min-requests", type=int, default=16, help="Minimum requests per concurrency level")
    parser.add_argument("--max-tokens", type=int, default=64, help="Max output tokens per request")
    parser.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds")
    parser.add_argument("--out", default=DEFAULT_OUT_FILE, help="Output JSON results path")
    args = parser.parse_args()

    proc = None
    log_file = None
    try:
        if args.start_server:
            args.base_url = f"http://{args.host}:{args.port}/v1"
            proc, log_file = start_vllm_server(args)
        asyncio.run(run_benchmark(args))
    finally:
        if proc is not None:
            print("[vLLM] Stopping vLLM server...", flush=True)
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log_file is not None:
            log_file.close()


if __name__ == "__main__":
    main()
