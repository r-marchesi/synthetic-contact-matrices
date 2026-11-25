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
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, checkpoint).merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(out_dir)
    del model
    torch.cuda.empty_cache()
    return out_dir


def generate(model_dir, jobs, s):
    """jobs: list of (out_path, records, K). records: [{part_id, prompt}]. s: sample config."""
    _vllm_env()
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(model_dir)
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=s["max_model_len"], gpu_memory_utilization=s["gpu_memory_utilization"],
              seed=s["engine_seed"], enforce_eager=True, compilation_config={"mode": 0})
    for out_path, records, K in jobs:
        t0 = time.time()
        prompts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
                   for r in records]
        sp = SamplingParams(n=K, max_tokens=s["max_tokens"], stop_token_ids=[eot], temperature=s["temperature"],
                            top_p=s["top_p"], min_p=s["min_p"])
        res = llm.generate(prompts, sp)
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            for r, o in zip(records, res):
                for k, out in enumerate(o.outputs):
                    f.write(json.dumps({"part_id": r["part_id"], "sample_idx": k, "text": out.text.strip(),
                                        "finish_reason": out.finish_reason}) + "\n")
        os.replace(tmp, out_path)
        print(f"{os.path.basename(out_path)}: {len(records)} respondents x {K} in {time.time() - t0:.0f}s", flush=True)


def cleanup_merged(model_dir):
    if os.path.isdir(model_dir):
        shutil.rmtree(model_dir)
