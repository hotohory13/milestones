import argparse
import csv
import json
import subprocess
import time
import urllib.request
from pathlib import Path

# =====================================================================
# Configuration
# =====================================================================
MODEL_NAME = "llama3.1:8b"
CONTEXT_LENGTHS = [1024, 2048, 4096, 8192]
NEW_TOKENS = 32
OLLAMA_URL = "http://localhost:11434/api/generate"


# =====================================================================
# Helper: Measure GPU Memory
# =====================================================================
def get_gpu_vram():
    """Reads current GPU VRAM usage in GB using nvidia-smi."""
    try:
        cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        output = subprocess.check_output(cmd, encoding="utf-8", stderr=subprocess.DEVNULL)
        vram_mb = float(output.strip().split("\n")[0])
        return round(vram_mb / 1024.0, 2)
    except Exception:
        return 0.0


# =====================================================================
# Helper: Create Prompt with Target Token Count
# =====================================================================
def build_prompt(target_tokens):
    """
    Builds a prompt roughly matching the target token length.
    Each repeated sentence is about 10 tokens.
    """
    sentence = "Explain one fundamental computer science concept in simple terms. "
    repeats = max(1, target_tokens // 10)
    return sentence * repeats


# =====================================================================
# Core Profiling Function for One Context Length
# =====================================================================
def profile_length(context_len, model=MODEL_NAME):
    """
    Sends a prompt of context_len to Ollama in streaming mode.
    Measures:
      1. TTFT (Time To First Token)
      2. Inter-Token Latency (ITL)
      3. Total generation time
      4. GPU VRAM used
    """
    prompt = build_prompt(context_len)

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_predict": NEW_TOKENS,
            "temperature": 0.0,
            "num_ctx": max(8192, context_len + 64),
        },
    }

    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    start_time = time.perf_counter()
    chunk_times = []
    generated_text = ""
    last_info = {}

    with urllib.request.urlopen(req, timeout=300) as resp:
        for line in resp:
            line = line.strip()
            if not line:
                continue

            now = time.perf_counter()
            chunk_times.append(now)

            chunk_data = json.loads(line.decode("utf-8"))
            last_info = chunk_data
            generated_text += chunk_data.get("response", "")

    total_time = time.perf_counter() - start_time

    # 1. Time to First Token (TTFT)
    ttft = chunk_times[0] - start_time if chunk_times else 0.0

    # 2. Inter-Token Latency (average gap between subsequent tokens)
    if len(chunk_times) > 1:
        gaps = [chunk_times[i] - chunk_times[i - 1] for i in range(1, len(chunk_times))]
        avg_itl = sum(gaps) / len(gaps)
    else:
        avg_itl = 0.0

    # 3. Tokens and Throughput
    actual_prompt_tokens = last_info.get("prompt_eval_count", context_len)
    gen_tokens = len(chunk_times)
    decode_time = total_time - ttft
    throughput = round(gen_tokens / decode_time, 2) if decode_time > 0 else 0.0

    # 4. GPU VRAM
    vram_gb = get_gpu_vram()

    return {
        "context_requested": context_len,
        "actual_prompt_tokens": actual_prompt_tokens,
        "ttft_sec": round(ttft, 3),
        "inter_token_latency_sec": round(avg_itl, 4),
        "decode_throughput_tps": throughput,
        "total_time_sec": round(total_time, 2),
        "peak_vram_gb": vram_gb,
        "sample_output": generated_text[:70].replace("\n", " "),
    }


# =====================================================================
# Benchmark Runner
# =====================================================================
def run_benchmark(lengths=CONTEXT_LENGTHS, model=MODEL_NAME):
    print("=" * 80)
    print("MILESTONE 1: LOCAL MODEL HARDWARE PROFILER")
    print(f"Model: {model} | Generating {NEW_TOKENS} new tokens per test")
    print(f"Testing context lengths: {lengths}")
    print("=" * 80)

    results = []

    for length in lengths:
        print(f"\n[+] Testing context length: {length} tokens...")
        try:
            row = profile_length(length, model=model)
            results.append(row)
            print(f"    TTFT: {row['ttft_sec']}s | ITL: {row['inter_token_latency_sec']}s/tok | "
                  f"Speed: {row['decode_throughput_tps']} tok/s | VRAM: {row['peak_vram_gb']} GB")
        except Exception as e:
            print(f"    [!] Error testing length {length}: {e}")

    # Print Summary Table
    print("\n" + "=" * 80)
    print("PROFILING RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Context':<10} | {'Actual':<10} | {'TTFT (s)':<12} | {'ITL (s/tok)':<14} | {'Speed (tok/s)':<15} | {'VRAM (GB)':<10}")
    print("-" * 80)
    for r in results:
        print(f"{r['context_requested']:<10} | {r['actual_prompt_tokens']:<10} | "
              f"{r['ttft_sec']:<12.3f} | {r['inter_token_latency_sec']:<14.4f} | "
              f"{r['decode_throughput_tps']:<15.2f} | {r['peak_vram_gb']:<10.2f}")
    print("=" * 80)

    # Save to CSV
    csv_file = Path("milestone_1_results.csv")
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\n[OK] Results saved to {csv_file.resolve()}\n")


# =====================================================================
# Main
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="Milestone 1: Model Hardware Profiler")
    parser.add_argument("--model", default=MODEL_NAME, help=f"Model name (default: {MODEL_NAME})")
    args = parser.parse_args()

    # Verify Ollama is accessible
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=3):
            pass
    except Exception:
        print("\n[ERROR] Cannot connect to Ollama at http://localhost:11434")
        print("Please start Ollama, then run: python milestone_1.py\n")
        return

    run_benchmark(CONTEXT_LENGTHS, model=args.model)


if __name__ == "__main__":
    main()
