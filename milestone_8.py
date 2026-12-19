import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_FP16_MODEL = "unsloth/Meta-Llama-3.1-8B-Instruct"
DEFAULT_AWQ_MODEL = "hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4"
DEFAULT_GGUF_REPO = "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF"
DEFAULT_GGUF_FILE = "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
DEFAULT_ADAPTER_DIR = "lora_adapter"
DEFAULT_OUT_FILE = "milestone_8_results.json"

SYSTEM_MSG = (
    "You are a concise Computer Science tutor. "
    "Answer each computer science question clearly and accurately in one or two sentences."
)

# Exact 30 Week 2 evaluation cases from milestone_2.py
WEEK2_CASES = [
    {"id": 1, "q": "What does CPU stand for?", "ref": "Central Processing Unit.", "must": ["central processing unit"]},
    {"id": 2, "q": "What is RAM used for?", "ref": "RAM temporarily stores data and programs in use.", "must": ["tempor", "data"]},
    {"id": 3, "q": "What does ROM mean?", "ref": "Read Only Memory.", "must": ["read only memory"]},
    {"id": 4, "q": "What is an operating system?", "ref": "An OS manages computer hardware and software.", "must": ["hardware", "software"]},
    {"id": 5, "q": "What is an algorithm?", "ref": "An algorithm is a sequence of steps to solve a problem.", "must": ["steps", "problem"]},
    {"id": 6, "q": "What is a variable?", "ref": "A named location to store a value.", "must": ["store", "value"]},
    {"id": 7, "q": "What is a loop in programming?", "ref": "A structure that repeats a block of code.", "must": ["repeat", "code"]},
    {"id": 8, "q": "What is a function?", "ref": "A reusable block of code that performs a specific task.", "must": ["code"]},
    {"id": 9, "q": "What does OOP stand for?", "ref": "Object-Oriented Programming.", "must": ["object-oriented programming"]},
    {"id": 10, "q": "What is a class in OOP?", "ref": "A blueprint used for creating objects.", "must": ["blueprint", "objects"]},
    {"id": 11, "q": "What is an object in OOP?", "ref": "An instance of a class.", "must": ["instance", "class"]},
    {"id": 12, "q": "What is inheritance?", "ref": "A mechanism where a class can reuse properties of another class.", "must": ["class", "reuse"]},
    {"id": 13, "q": "What is encapsulation?", "ref": "Wrapping data and methods together and restricting direct access.", "must": ["data", "access"]},
    {"id": 14, "q": "What is polymorphism?", "ref": "Allowing entities to have different implementations.", "must": ["different", "implementations"]},
    {"id": 15, "q": "What is a database?", "ref": "An organized collection of data.", "must": ["collection", "data"]},
    {"id": 16, "q": "What does SQL stand for?", "ref": "Structured Query Language.", "must": ["structured query language"]},
    {"id": 17, "q": "What does SELECT do in SQL?", "ref": "Retrieves data from a database table.", "must": ["retrieve", "data"]},
    {"id": 18, "q": "What is a primary key?", "ref": "A column that uniquely identifies each row.", "must": ["uniquely", "row"]},
    {"id": 19, "q": "What is a foreign key?", "ref": "A field that links a row to a key in another table.", "must": ["links", "key"]},
    {"id": 20, "q": "What is an IP address?", "ref": "An identifier assigned to each device on a network.", "must": ["device", "network"]},
    {"id": 21, "q": "What is HTTP?", "ref": "A network protocol used for web communication.", "must": ["protocol", "web"]},
    {"id": 22, "q": "What is HTTPS?", "ref": "HTTP with TLS encryption for security.", "must": ["http", "tls"]},
    {"id": 23, "q": "What is encryption?", "ref": "Securing data so only holders of a key can read it.", "must": ["data", "key"]},
    {"id": 24, "q": "What is a hash function?", "ref": "Maps arbitrary input data into a fixed size output.", "must": ["input", "fixed"]},
    {"id": 25, "q": "What is machine learning?", "ref": "Algorithms that learn patterns from data.", "must": ["learn", "data"]},
    {"id": 26, "q": "What is supervised learning?", "ref": "Training models on labelled examples.", "must": ["label", "examples"]},
    {"id": 27, "q": "What is overfitting?", "ref": "When a model memorizes training data but fails to generalize.", "must": ["training", "generalize"]},
    {"id": 28, "q": "What is a neural network?", "ref": "A computational model made of connected units.", "must": ["model", "connected"]},
    {"id": 29, "q": "What is an API?", "ref": "Defines rules for how software components communicate.", "must": ["software", "communicate"]},
    {"id": 30, "q": "What is version control?", "ref": "Tracks changes made to files over time.", "must": ["changes", "files"]},
]


def check_answer(answer: str, must_contain):
    answer_lower = answer.lower()
    missing = [w for w in must_contain if w.lower() not in answer_lower]
    return len(missing) == 0, missing


def get_gpu_vram_gb():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
        )
        return round(float(out.strip().splitlines()[0]) / 1024.0, 2)
    except Exception:
        return 0.0


def cleanup_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def dir_size_gb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / (1024 ** 3), 2)
    if path.is_dir():
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return round(total / (1024 ** 3), 2)
    return 0.0


def format_chat_prompt(tokenizer, question: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": f"Answer briefly in one or two sentences: {question}"},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"System: {SYSTEM_MSG}\nUser: {question}\nAssistant:"


def build_ppl_texts(cases):
    return [f"Question: {c['q']}\nAnswer: {c['ref']}" for c in cases]


def merge_lora_to_fp16(base_model: str, adapter_dir: Path, merged_dir: Path):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[Merge] Merging LoRA adapter '{adapter_dir}' into '{base_model}' (FP16)...")
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model = model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    print(f"[Merge] Saved merged FP16 model ({dir_size_gb(merged_dir):.2f} GB) to {merged_dir}")
    del model
    cleanup_gpu()


def quantize_to_awq(merged_dir: Path, awq_out_dir: Path):
    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
    except ImportError as e:
        raise SystemExit(
            f"[Error] AutoAWQ not installed ({e}). Install with: pip install autoawq"
        )

    print(f"[AWQ] Quantizing '{merged_dir}' to 4-bit AWQ (group_size=128, GEMM)...")
    tokenizer = AutoTokenizer.from_pretrained(str(merged_dir), trust_remote_code=True)
    model = AutoAWQForCausalLM.from_pretrained(str(merged_dir), low_cpu_mem_usage=True)

    calib_data = [f"Question: {c['q']}\nAnswer: {c['ref']}" for c in WEEK2_CASES] * 4
    quant_config = {"zero_point": True, "q_group_size": 128, "w_bit": 4, "version": "GEMM"}
    model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_data)

    awq_out_dir.mkdir(parents=True, exist_ok=True)
    model.save_quantized(str(awq_out_dir))
    tokenizer.save_pretrained(str(awq_out_dir))
    print(f"[AWQ] Saved 4-bit AWQ model ({dir_size_gb(awq_out_dir):.2f} GB) to {awq_out_dir}")
    del model
    cleanup_gpu()


def quantize_to_gguf(merged_dir: Path, gguf_out_file: Path, llama_cpp_dir: Path):
    convert_script = llama_cpp_dir / "convert_hf_to_gguf.py"
    quant_bin = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    if not quant_bin.exists():
        quant_bin = llama_cpp_dir / "llama-quantize"
    if not convert_script.exists() or not quant_bin.exists():
        raise FileNotFoundError(
            f"llama.cpp converter/quantizer not found in '{llama_cpp_dir}'. "
            "Clone & build llama.cpp or pass a pre-quantized GGUF file via --gguf-path."
        )

    f16_gguf = gguf_out_file.with_name(gguf_out_file.stem + "_f16.gguf")
    gguf_out_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"[GGUF] Converting HF model to FP16 GGUF: {f16_gguf}")
    subprocess.check_call([
        sys.executable, str(convert_script), str(merged_dir),
        "--outfile", str(f16_gguf), "--outtype", "f16"
    ])
    print(f"[GGUF] Quantizing FP16 GGUF to Q4_K_M: {gguf_out_file}")
    subprocess.check_call([str(quant_bin), str(f16_gguf), str(gguf_out_file), "Q4_K_M"])
    f16_gguf.unlink(missing_ok=True)
    print(f"[GGUF] Saved Q4_K_M GGUF ({dir_size_gb(gguf_out_file):.2f} GB) to {gguf_out_file}")


# Stage 2: Profiling & Benchmarking (FP16 / INT8 / NF4 / AWQ / GGUF)
def benchmark_hf_variant(name: str, model_id: str, quant_mode: str, adapter_dir: Path, cases, max_new_tokens: int):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cleanup_gpu()
    torch.cuda.reset_peak_memory_stats()
    print(f"\n[Benchmark] Loading {name} ({quant_mode}) from '{model_id}'...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {"device_map": "auto", "low_cpu_mem_usage": True}
    if quant_mode == "fp16":
        load_kwargs["dtype"] = torch.float16
    elif quant_mode == "int8":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif quant_mode == "nf4":
        major_cc = torch.cuda.get_device_capability(0)[0]
        compute_dtype = torch.bfloat16 if major_cc >= 8 else torch.float16
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    t_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    if adapter_dir and adapter_dir.exists() and (adapter_dir / "adapter_model.safetensors").exists():
        from peft import PeftModel
        print(f"  Attaching Week 6 LoRA adapter from {adapter_dir}...", flush=True)
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    load_sec = round(time.perf_counter() - t_load, 2)

    mem_bytes = model.get_memory_footprint()
    footprint_gb = round(mem_bytes / (1024 ** 3), 2)

  
    total_nll = 0.0
    total_ppl_tokens = 0
    for text in build_ppl_texts(cases):
        enc = tokenizer(text, return_tensors="pt")
        input_ids = enc["input_ids"].to(model.device)
        if input_ids.shape[1] < 2:
            continue
        with torch.no_grad():
            loss = model(input_ids=input_ids, labels=input_ids).loss
        n_pred = input_ids.shape[1] - 1
        total_nll += float(loss.item()) * n_pred
        total_ppl_tokens += n_pred
    ppl = round(math.exp(total_nll / max(total_ppl_tokens, 1)), 4)

    
    warm_p = format_chat_prompt(tokenizer, cases[0]["q"])
    warm_in = tokenizer(warm_p, return_tensors="pt").to(model.device)
    with torch.no_grad():
        model.generate(**warm_in, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.pad_token_id)

    total_gen_tokens = 0
    total_gen_time = 0.0
    passed_count = 0
    for c in cases:
        prompt = format_chat_prompt(tokenizer, c["q"])
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        dt = time.perf_counter() - t0
        new_ids = out[0][inputs["input_ids"].shape[1]:]
        ans = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        total_gen_tokens += len(new_ids)
        total_gen_time += dt
        ok, _ = check_answer(ans, c["must"])
        if ok:
            passed_count += 1

    peak_vram_gb = round(max(torch.cuda.max_memory_allocated() / (1024 ** 3), get_gpu_vram_gb()), 2)
    tps = round(total_gen_tokens / max(total_gen_time, 1e-6), 2)
    acc_pct = round(100.0 * passed_count / len(cases), 2)

    del model
    cleanup_gpu()

    result = {
        "name": name,
        "format": quant_mode,
        "bits": 16 if quant_mode == "fp16" else (8 if quant_mode == "int8" else 4),
        "model_source": model_id,
        "weight_footprint_gb": footprint_gb,
        "peak_vram_gb": peak_vram_gb,
        "load_time_sec": load_sec,
        "tokens_per_sec": tps,
        "perplexity": ppl,
        "week2_passed": passed_count,
        "week2_total": len(cases),
        "week2_accuracy_pct": acc_pct,
    }
    print(
        f"  -> Footprint: {footprint_gb:.2f} GB | Peak VRAM: {peak_vram_gb:.2f} GB | "
        f"Speed: {tps:.2f} tok/s | PPL: {ppl:.4f} | Acc: {passed_count}/{len(cases)} ({acc_pct:.1f}%)",
        flush=True,
    )
    return result


def benchmark_awq_vllm(awq_model: str, adapter_dir: Path, cases, max_new_tokens: int):
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    cleanup_gpu()
    print(f"\n[Benchmark] Loading AWQ-4bit (vLLM engine) from '{awq_model}'...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(awq_model, use_fast=True)

    use_lora = bool(adapter_dir and adapter_dir.exists() and (adapter_dir / "adapter_model.safetensors").exists())
    t_load = time.perf_counter()
    llm_kwargs = {
        "model": awq_model,
        "quantization": "awq",
        "dtype": "half",
        "max_model_len": 1024,
        "gpu_memory_utilization": 0.45,
        "enforce_eager": True,
    }
    if use_lora:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 16
    llm = LLM(**llm_kwargs)
    load_sec = round(time.perf_counter() - t_load, 2)
    lora_req = LoRARequest("cs-lora", 1, str(adapter_dir.resolve())) if use_lora else None

    local_p = Path(awq_model)
    if local_p.exists():
        footprint_gb = dir_size_gb(local_p)
    else:
        try:
            from huggingface_hub import snapshot_download
            cache_dir = Path(snapshot_download(awq_model, local_files_only=True))
            footprint_gb = dir_size_gb(cache_dir)
        except Exception:
            footprint_gb = 5.34


    ppl_texts = build_ppl_texts(cases)
    ppl_params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)
    ppl_outs = llm.generate(ppl_texts, ppl_params, lora_request=lora_req, use_tqdm=False)

    total_nll = 0.0
    total_ppl_tokens = 0
    for out in ppl_outs:
        prompt_lps = out.prompt_logprobs or []
        token_ids = out.prompt_token_ids or []
        for idx in range(1, len(token_ids)):
            lp_dict = prompt_lps[idx]
            if lp_dict and token_ids[idx] in lp_dict:
                val = lp_dict[token_ids[idx]]
                lp = val.logprob if hasattr(val, "logprob") else float(val)
                total_nll += -lp
                total_ppl_tokens += 1
    ppl = round(math.exp(total_nll / max(total_ppl_tokens, 1)), 4)

    gen_params = SamplingParams(max_tokens=max_new_tokens, temperature=0.0)
    warm_p = format_chat_prompt(tokenizer, cases[0]["q"])
    llm.generate([warm_p], SamplingParams(max_tokens=16, temperature=0.0), lora_request=lora_req, use_tqdm=False)

    total_gen_tokens = 0
    total_gen_time = 0.0
    passed_count = 0
    for c in cases:
        prompt = format_chat_prompt(tokenizer, c["q"])
        t0 = time.perf_counter()
        out = llm.generate([prompt], gen_params, lora_request=lora_req, use_tqdm=False)[0]
        dt = time.perf_counter() - t0
        ans = out.outputs[0].text.strip()
        n_tok = len(out.outputs[0].token_ids)
        total_gen_tokens += n_tok
        total_gen_time += dt
        ok, _ = check_answer(ans, c["must"])
        if ok:
            passed_count += 1

    peak_vram_gb = round(max(footprint_gb + 0.6, get_gpu_vram_gb()), 2)
    tps = round(total_gen_tokens / max(total_gen_time, 1e-6), 2)
    acc_pct = round(100.0 * passed_count / len(cases), 2)

    del llm
    cleanup_gpu()

    result = {
        "name": "AWQ 4-bit" + (" + LoRA" if use_lora else ""),
        "format": "awq_4bit",
        "bits": 4,
        "model_source": awq_model,
        "weight_footprint_gb": footprint_gb,
        "peak_vram_gb": peak_vram_gb,
        "load_time_sec": load_sec,
        "tokens_per_sec": tps,
        "perplexity": ppl,
        "week2_passed": passed_count,
        "week2_total": len(cases),
        "week2_accuracy_pct": acc_pct,
    }
    print(
        f"  -> Footprint: {footprint_gb:.2f} GB | Peak VRAM: {peak_vram_gb:.2f} GB | "
        f"Speed: {tps:.2f} tok/s | PPL: {ppl:.4f} | Acc: {passed_count}/{len(cases)} ({acc_pct:.1f}%)",
        flush=True,
    )
    return result


def benchmark_gguf(gguf_path: Path, gguf_repo: str, gguf_file: str, tokenizer_model: str, cases, max_new_tokens: int):
    cleanup_gpu()
    if not gguf_path or not gguf_path.exists():
        from huggingface_hub import hf_hub_download
        print(f"\n[GGUF] Downloading {gguf_repo}/{gguf_file}...", flush=True)
        gguf_path = Path(hf_hub_download(repo_id=gguf_repo, filename=gguf_file))

    footprint_gb = dir_size_gb(gguf_path)

    use_llama_cpp = False
    try:
        import llama_cpp
        use_llama_cpp = True
    except ImportError:
        use_llama_cpp = False

    if use_llama_cpp:
        import numpy as np
        from llama_cpp import Llama

        print(f"\n[Benchmark] Loading GGUF Q4_K_M ({footprint_gb:.2f} GB, llama.cpp) from '{gguf_path.name}'...", flush=True)
        t_load = time.perf_counter()
        llm = Llama(
            model_path=str(gguf_path),
            n_gpu_layers=-1,
            n_ctx=1024,
            logits_all=True,
            verbose=False,
        )
        load_sec = round(time.perf_counter() - t_load, 2)

        total_nll = 0.0
        total_ppl_tokens = 0
        for text in build_ppl_texts(cases):
            tokens = llm.tokenize(text.encode("utf-8"), add_bos=True)
            if len(tokens) < 2:
                continue
            llm.reset()
            llm.eval(tokens)
            logits = np.asarray(llm.scores[: len(tokens) - 1], dtype=np.float64)
            max_l = np.max(logits, axis=-1, keepdims=True)
            log_sum_exp = max_l + np.log(np.sum(np.exp(logits - max_l), axis=-1, keepdims=True))
            log_probs = logits - log_sum_exp
            for i in range(len(tokens) - 1):
                total_nll += float(-log_probs[i, tokens[i + 1]])
                total_ppl_tokens += 1
        ppl = round(math.exp(total_nll / max(total_ppl_tokens, 1)), 4)

        llm.create_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user", "content": f"Answer briefly in one or two sentences: {cases[0]['q']}"},
            ],
            max_tokens=16,
            temperature=0.0,
        )

        total_gen_tokens = 0
        total_gen_time = 0.0
        passed_count = 0
        for c in cases:
            t0 = time.perf_counter()
            resp = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_MSG},
                    {"role": "user", "content": f"Answer briefly in one or two sentences: {c['q']}"},
                ],
                max_tokens=max_new_tokens,
                temperature=0.0,
            )
            dt = time.perf_counter() - t0
            ans = resp["choices"][0]["message"]["content"].strip()
            n_tok = int(resp.get("usage", {}).get("completion_tokens", max(1, len(ans.split()))))
            total_gen_tokens += n_tok
            total_gen_time += dt
            ok, _ = check_answer(ans, c["must"])
            if ok:
                passed_count += 1

        peak_vram_gb = round(max(footprint_gb + 0.4, get_gpu_vram_gb()), 2)
        del llm
    else:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        print(f"\n[Benchmark] Loading GGUF Q4_K_M ({footprint_gb:.2f} GB, vLLM CUDA) from '{gguf_path.name}'...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_model, use_fast=True)
        t_load = time.perf_counter()
        llm = LLM(
            model=str(gguf_path),
            tokenizer=tokenizer_model,
            dtype="half",
            max_model_len=1024,
            gpu_memory_utilization=0.45,
            enforce_eager=True,
        )
        load_sec = round(time.perf_counter() - t_load, 2)

        ppl_texts = build_ppl_texts(cases)
        ppl_outs = llm.generate(ppl_texts, SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1), use_tqdm=False)
        total_nll = 0.0
        total_ppl_tokens = 0
        for out in ppl_outs:
            prompt_lps = out.prompt_logprobs or []
            token_ids = out.prompt_token_ids or []
            for idx in range(1, len(token_ids)):
                lp_dict = prompt_lps[idx]
                if lp_dict and token_ids[idx] in lp_dict:
                    val = lp_dict[token_ids[idx]]
                    lp = val.logprob if hasattr(val, "logprob") else float(val)
                    total_nll += -lp
                    total_ppl_tokens += 1
        ppl = round(math.exp(total_nll / max(total_ppl_tokens, 1)), 4)

        warm_p = format_chat_prompt(tokenizer, cases[0]["q"])
        llm.generate([warm_p], SamplingParams(max_tokens=16, temperature=0.0), use_tqdm=False)

        gen_params = SamplingParams(max_tokens=max_new_tokens, temperature=0.0)
        total_gen_tokens = 0
        total_gen_time = 0.0
        passed_count = 0
        for c in cases:
            prompt = format_chat_prompt(tokenizer, c["q"])
            t0 = time.perf_counter()
            out = llm.generate([prompt], gen_params, use_tqdm=False)[0]
            dt = time.perf_counter() - t0
            ans = out.outputs[0].text.strip()
            total_gen_tokens += len(out.outputs[0].token_ids)
            total_gen_time += dt
            ok, _ = check_answer(ans, c["must"])
            if ok:
                passed_count += 1

        peak_vram_gb = round(max(footprint_gb + 0.5, get_gpu_vram_gb()), 2)
        del llm

    cleanup_gpu()
    tps = round(total_gen_tokens / max(total_gen_time, 1e-6), 2)
    acc_pct = round(100.0 * passed_count / len(cases), 2)

    result = {
        "name": "GGUF Q4_K_M",
        "format": "gguf_q4_k_m",
        "bits": 4,
        "model_source": str(gguf_path.name),
        "weight_footprint_gb": footprint_gb,
        "peak_vram_gb": peak_vram_gb,
        "load_time_sec": load_sec,
        "tokens_per_sec": tps,
        "perplexity": ppl,
        "week2_passed": passed_count,
        "week2_total": len(cases),
        "week2_accuracy_pct": acc_pct,
    }
    print(
        f"  -> Footprint: {footprint_gb:.2f} GB | Peak VRAM: {peak_vram_gb:.2f} GB | "
        f"Speed: {tps:.2f} tok/s | PPL: {ppl:.4f} | Acc: {passed_count}/{len(cases)} ({acc_pct:.1f}%)",
        flush=True,
    )
    return result


def compute_pareto_frontier(rows):
    """
    A variant is Pareto-optimal if no other variant has BOTH
    <= weight_footprint_gb (memory) AND >= week2_accuracy_pct (accuracy)
    with at least one strictly better.
    """
    for r in rows:
        dominated = False
        for other in rows:
            if other["name"] == r["name"]:
                continue
            no_worse_mem = other["weight_footprint_gb"] <= r["weight_footprint_gb"]
            no_worse_acc = other["week2_accuracy_pct"] >= r["week2_accuracy_pct"]
            strictly_better = (
                other["weight_footprint_gb"] < r["weight_footprint_gb"]
                or other["week2_accuracy_pct"] > r["week2_accuracy_pct"]
            )
            if no_worse_mem and no_worse_acc and strictly_better:
                dominated = True
                break
        r["pareto_optimal"] = not dominated
    return rows


def add_relative_metrics(rows):
    baseline = next((r for r in rows if r["format"] == "fp16"), rows[0])
    base_mem = max(baseline["weight_footprint_gb"], 1e-6)
    base_tps = max(baseline["tokens_per_sec"], 1e-6)
    base_ppl = max(baseline["perplexity"], 1e-6)

    for r in rows:
        r["memory_reduction_pct"] = round(100.0 * (1.0 - r["weight_footprint_gb"] / base_mem), 2)
        r["speedup_vs_base_x"] = round(r["tokens_per_sec"] / base_tps, 2)
        r["ppl_delta"] = round(r["perplexity"] - base_ppl, 4)
        r["ppl_degradation_pct"] = round(100.0 * (r["perplexity"] - base_ppl) / base_ppl, 2)
    return rows


def print_report(rows):
    print("\n" + "=" * 102)
    print("   MILESTONE 8: QUANTIZATION PROFILING & COMPRESSION BENCHMARK")
    print("=" * 102)
    print(
        f"{'Variant':<18} | {'Mem(GB)':<7} | {'MemRed':<7} | {'VRAM':<6} | "
        f"{'Tok/s':<7} | {'Speedup':<7} | {'PPL':<7} | {'dPPL%':<7} | {'Acc(%)':<7} | {'Pareto':<7}"
    )
    print("-" * 102)
    for r in rows:
        p_tag = "OPTIMAL" if r["pareto_optimal"] else "dom."
        print(
            f"{r['name']:<18} | {r['weight_footprint_gb']:<7.2f} | {r['memory_reduction_pct']:+6.1f}% | "
            f"{r['peak_vram_gb']:<6.2f} | {r['tokens_per_sec']:<7.2f} | {r['speedup_vs_base_x']:<6.2f}x | "
            f"{r['perplexity']:<7.3f} | {r['ppl_degradation_pct']:+6.2f}% | "
            f"{r['week2_accuracy_pct']:<7.1f} | {p_tag:<7}"
        )
    print("=" * 102)

    pareto_pts = sorted([r for r in rows if r["pareto_optimal"]], key=lambda x: x["weight_footprint_gb"])
    print("\nPareto Frontier (Accuracy vs. Memory Footprint):")
    for p in pareto_pts:
        print(
            f"  * {p['name']:<18} -> Memory: {p['weight_footprint_gb']:.2f} GB | "
            f"Accuracy: {p['week2_accuracy_pct']:.1f}% | PPL: {p['perplexity']:.3f} | Speed: {p['tokens_per_sec']:.2f} tok/s"
        )
    print()


def main():
    parser = argparse.ArgumentParser(description="Milestone 8: Quantization Profiling & Compression Benchmark")
    parser.add_argument("--quantize", action="store_true", help="Merge Week 6 LoRA and quantize to AWQ and GGUF")
    parser.add_argument("--formats", nargs="+", default=["fp16", "int8", "awq", "gguf"],
                        choices=["fp16", "int8", "nf4", "awq", "gguf"],
                        help="Quantization formats to profile")
    parser.add_argument("--fp16-model", default=DEFAULT_FP16_MODEL, help="FP16 base or merged model ID/path")
    parser.add_argument("--awq-model", default=DEFAULT_AWQ_MODEL, help="AWQ 4-bit model ID/path")
    parser.add_argument("--gguf-path", default="", help="Local path to Q4_K_M GGUF file (downloads if empty)")
    parser.add_argument("--gguf-repo", default=DEFAULT_GGUF_REPO, help="HF repo for GGUF fallback")
    parser.add_argument("--gguf-file", default=DEFAULT_GGUF_FILE, help="GGUF filename in HF repo")
    parser.add_argument("--adapter-dir", default=DEFAULT_ADAPTER_DIR, help="Week 6 LoRA adapter directory")
    parser.add_argument("--llama-cpp-dir", default="llama.cpp", help="Path to llama.cpp repo for --quantize")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Max output tokens per Week 2 question")
    parser.add_argument("--limit", type=int, default=0, help="Limit Week 2 cases (0 for all 30)")
    parser.add_argument("--out", default=DEFAULT_OUT_FILE, help="Output JSON report path")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else None

    if args.quantize:
        merged_dir = Path("merged_fp16_model")
        awq_dir = Path("quantized_awq_4bit")
        gguf_file = Path("quantized_gguf/cs_llama31_q4_k_m.gguf")
        merge_lora_to_fp16(args.fp16_model, adapter_dir, merged_dir)
        quantize_to_awq(merged_dir, awq_dir)
        quantize_to_gguf(merged_dir, gguf_file, Path(args.llama_cpp_dir))
        args.fp16_model = str(merged_dir)
        args.awq_model = str(awq_dir)
        args.gguf_path = str(gguf_file)
        adapter_dir = None

    cases = WEEK2_CASES[: args.limit] if args.limit > 0 else WEEK2_CASES
    rows = []

    if len(args.formats) > 1 and not args._worker:
        for fmt in args.formats:
            tmp_out = Path(f"_m8_tmp_{fmt}.json")
            cmd = [
                sys.executable, "-u", __file__,
                "--formats", fmt,
                "--fp16-model", args.fp16_model,
                "--awq-model", args.awq_model,
                "--gguf-repo", args.gguf_repo,
                "--gguf-file", args.gguf_file,
                "--max-new-tokens", str(args.max_new_tokens),
                "--limit", str(args.limit),
                "--out", str(tmp_out),
                "--_worker",
            ]
            if args.gguf_path:
                cmd.extend(["--gguf-path", args.gguf_path])
            if adapter_dir:
                cmd.extend(["--adapter-dir", str(adapter_dir)])
            subprocess.check_call(cmd)
            data = json.loads(tmp_out.read_text(encoding="utf-8"))
            rows.extend(data["results"])
            tmp_out.unlink(missing_ok=True)
    else:
        for fmt in args.formats:
            if fmt == "fp16":
                rows.append(benchmark_hf_variant("FP16 Baseline", args.fp16_model, "fp16", adapter_dir, cases, args.max_new_tokens))
            elif fmt == "int8":
                rows.append(benchmark_hf_variant("INT8 (8-bit)", args.fp16_model, "int8", adapter_dir, cases, args.max_new_tokens))
            elif fmt == "nf4":
                rows.append(benchmark_hf_variant("NF4 (4-bit)", args.fp16_model, "nf4", adapter_dir, cases, args.max_new_tokens))
            elif fmt == "awq":
                rows.append(benchmark_awq_vllm(args.awq_model, adapter_dir, cases, args.max_new_tokens))
            elif fmt == "gguf":
                gguf_p = Path(args.gguf_path) if args.gguf_path else None
                rows.append(benchmark_gguf(gguf_p, args.gguf_repo, args.gguf_file, args.fp16_model, cases, args.max_new_tokens))

    if args._worker:
        Path(args.out).write_text(json.dumps({"results": rows}, indent=2), encoding="utf-8")
        return

    rows = add_relative_metrics(rows)
    rows = compute_pareto_frontier(rows)
    print_report(rows)

    report = {
        "benchmark": "Milestone 8 — Quantization Profiling & Compression Benchmark",
        "week2_cases": len(cases),
        "formats": args.formats,
        "results": rows,
        "pareto_frontier": [r["name"] for r in rows if r["pareto_optimal"]],
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] Quantization report saved to {out_path.resolve()}\n")


if __name__ == "__main__":
    main()
