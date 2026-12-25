"""K-sample diary generation with vLLM from merged (base + LoRA) weights.

Pitfalls handled here (see analysis_claude notes, Nov 2026):
  * NEVER pass a per-request `seed` in SamplingParams: every prompt then gets the same random stream and
    draws become correlated across respondents. Reproducibility comes from the engine-level seed.
  * vLLM 0.27 in image.sqsh: flashinfer.comm import breaks on py3.10, flashinfer sampler JIT lacks curand.h
    -> disabled; eager mode, no torch.compile.
  * merged weights run ~2x faster than vLLM's LoRA path; the merged copy (~18 GB) is a cache, deleted after
    sampling unless sample.keep_merged is true.
"""
import json
import os
import shutil
import sys
import time


def _vllm_env():
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    for m in ["flashinfer.comm", "flashinfer.comm.mnnvl", "flashinfer.comm.trtllm_ar", "flashinfer.comm.fd_exchange"]:
        sys.modules[m] = None


def merge(base, checkpoint, out_dir):
    if os.path.exists(os.path.join(out_dir, "config.json")):
        return out_dir
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="auto" if torch.cuda.device_count() > 1 else "cuda")
    model = PeftModel.from_pretrained(model, checkpoint).merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(out_dir)
    del model
    torch.cuda.empty_cache()
    return out_dir


def prompt_ids(tok, prompt):
    """Token ids exactly as in training (chat template already carries <bos>; no second one)."""
    pt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    return tok(pt, add_special_tokens=False)["input_ids"]


def _run(llm, tok, records, K, s, eot, lora=None):
    """-> list (per record) of list of (text, finish_reason). Single temperature, or two phases when
    s['plan_temperature'] / s['contacts_temperature'] differ: the [PLAN] block is sampled at T_plan, then the
    contacts are sampled at T_contacts conditioned on that plan (same model, same generative order)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    T = s["temperature"]
    Tp, Tc = float(s.get("plan_temperature") or T), float(s.get("contacts_temperature") or T)
    ids = [prompt_ids(tok, r["prompt"]) for r in records]
    if s.get("prompt_format", "text") == "text":
        # legacy (exp 07/08 RQ1): chat-template string, tokenised by vLLM itself
        prompts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
                   for r in records]
    else:
        prompts = [TokensPrompt(prompt_token_ids=x) for x in ids]
    kw = dict(top_p=s["top_p"], min_p=s["min_p"])
    if Tp == T and Tc == T:
        res = llm.generate(prompts, SamplingParams(n=K, max_tokens=s["max_tokens"], stop_token_ids=[eot], temperature=T, **kw),
                           lora_request=lora)
        return [[(o.text.strip(), o.finish_reason) for o in r.outputs] for r in res]
    sp1 = SamplingParams(n=K, max_tokens=256, stop=["[CONTACTS]"], include_stop_str_in_output=True, stop_token_ids=[eot],
                         temperature=Tp, **kw)
    r1 = llm.generate(prompts, sp1, lora_request=lora)
    out = [[None] * K for _ in records]
    cont, where = [], []
    for i, r in enumerate(r1):
        pid = list(r.prompt_token_ids)
        for k, o in enumerate(r.outputs):
            if o.text.endswith("[CONTACTS]"):
                # continue from the exact token state; the text is decoded from the same tokens
                cont.append(TokensPrompt(prompt_token_ids=pid + list(o.token_ids)))
                where.append((i, k, tok.decode(list(o.token_ids), skip_special_tokens=True), len(o.token_ids)))
            else:
                out[i][k] = (o.text.strip(), o.finish_reason)
    if cont:
        sp2 = SamplingParams(n=1, max_tokens=s["max_tokens"], stop_token_ids=[eot], temperature=Tc, **kw)
        r2 = llm.generate(cont, sp2, lora_request=lora)
        for (i, k, plan, nplan), r in zip(where, r2):
            o = r.outputs[0]
            out[i][k] = ((plan + o.text).strip(), o.finish_reason if nplan + len(o.token_ids) < s["max_tokens"] else "length")
    return out


def _write(out_path, records, outs):
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        for r, o in zip(records, outs):
            for k, (text, fr) in enumerate(o):
                f.write(json.dumps({"part_id": r["part_id"], "sample_idx": k, "text": text, "finish_reason": fr}) + "\n")
    os.replace(tmp, out_path)


def generate(model_dir, jobs, s):
    """jobs: list of (out_path, records, K). records: [{part_id, prompt}]. s: sample config."""
    _vllm_env()
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM
    tok = AutoTokenizer.from_pretrained(model_dir)
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=s["max_model_len"], gpu_memory_utilization=s["gpu_memory_utilization"],
              seed=s["engine_seed"], enforce_eager=True, compilation_config={"mode": 0},
              tensor_parallel_size=max(1, torch.cuda.device_count()))      # 27B on 2 x 48 GB cards
    for out_path, records, K in jobs:
        t0 = time.time()
        _write(out_path, records, _run(llm, tok, records, K, s, eot))
        print(f"{os.path.basename(out_path)}: {len(records)} respondents x {K} in {time.time() - t0:.0f}s", flush=True)


def generate_lora_sweep(base, adapters, records, K, s, max_rank, out_dir):
    """One base engine, one LoRA adapter at a time (no merge per checkpoint). adapters: [(tag, path)].
    Writes out_dir/<tag>.jsonl. Slower per token than merged weights but avoids reloading 18 GB per checkpoint."""
    _vllm_env()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained(base)
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    llm = LLM(model=base, dtype="bfloat16", max_model_len=s["max_model_len"], gpu_memory_utilization=s["gpu_memory_utilization"],
              seed=s["engine_seed"], enforce_eager=True, compilation_config={"mode": 0},
              enable_lora=True, max_lora_rank=max_rank, max_loras=1)
    os.makedirs(out_dir, exist_ok=True)
    for i, (tag, path, s_k) in enumerate(adapters):     # s_k: per-adapter sample settings (e.g. calibrated temps)
        out_path = os.path.join(out_dir, f"{tag}.jsonl")
        if os.path.exists(out_path):
            continue
        t0 = time.time()
        _write(out_path, records, _run(llm, tok, records, K, {**s, **(s_k or {})}, eot, lora=LoRARequest(tag, i + 1, path)))
        print(f"{tag}: {len(records)} respondents x {K} in {time.time() - t0:.0f}s", flush=True)


def cleanup_merged(model_dir):
    if os.path.isdir(model_dir):
        shutil.rmtree(model_dir)
