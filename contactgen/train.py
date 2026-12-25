"""LoRA supervised fine-tuning with per-epoch dev NLL, early stopping and checkpoint selection.

Selection rule (config train.select_tolerance, default 0.05): the LATEST epoch whose dev NLL is within
tolerance of the minimum. Exp-07 diagnostics showed held-out NLL is flat around its minimum while
sample quality keeps improving for a couple of epochs, then the model starts copying training diaries.
"""
import json
import os
import shutil

import pandas as pd

from . import nll as nll_mod


def _dataset(tok, records, max_len):
    samples = []
    for r in records:
        pt = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False, add_generation_prompt=True)
        ft = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["completion"]}],
                                     tokenize=False, add_generation_prompt=False)
        p_ids = tok(pt, add_special_tokens=False)["input_ids"]
        full = tok(ft, add_special_tokens=False, truncation=True, max_length=max_len)
        ids = full["input_ids"]
        pl = min(len(p_ids), len(ids))
        samples.append({"input_ids": ids, "attention_mask": full["attention_mask"], "labels": [-100] * pl + ids[pl:]})
    return samples


class _Collator:
    def __init__(self, pad):
        self.pad = pad

    def __call__(self, feats):
        import torch
        L = max(len(f["input_ids"]) for f in feats)
        pad = lambda f, k, v: f[k] + [v] * (L - len(f[k]))  # noqa: E731
        return {"input_ids": torch.tensor([pad(f, "input_ids", self.pad) for f in feats]),
                "attention_mask": torch.tensor([pad(f, "attention_mask", 0) for f in feats]),
                "labels": torch.tensor([pad(f, "labels", -100) for f in feats])}


def select_epoch(log, tol, rule="tolerance"):
    """tolerance: latest epoch within tol of the dev-NLL minimum; min: the minimum; last: the final epoch."""
    if rule == "last":
        return log.sort_values("epoch").iloc[-1]
    best = log["dev_diary_nats"].min()
    if rule == "min":
        return log[log["dev_diary_nats"] == best].sort_values("epoch").iloc[0]
    ok = log[log["dev_diary_nats"] <= best * (1 + tol)]
    return ok.sort_values("epoch").iloc[-1]


RULES = {"tolerance": "latest epoch within {tol:.0%} of min dev NLL", "min": "min dev NLL", "last": "final epoch"}


def train(cfg, run, train_records, dev_records):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    # Under Slurm, accelerate sees SLURM_* variables and tries to start torch.distributed; we train on a
    # single GPU, so declare a world of one (the legacy launchers exported MASTER_ADDR/PORT for this).
    # With several visible GPUs the model is split over them (device_map="auto", one process), and accelerate
    # refuses a split model in any distributed mode, even a world of one.
    if torch.cuda.device_count() <= 1:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(20000 + int(os.environ.get("SLURM_JOB_ID", "0")) % 20000))
        for k, v in (("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0")):
            os.environ.setdefault(k, v)

    t, m = cfg["train"], cfg["model"]
    ckpt_dir = os.path.join(run, "checkpoints")
    tok = AutoTokenizer.from_pretrained(m["base"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    ds = _dataset(tok, train_records, t["max_seq_length"])
    dev_items = nll_mod.encode_for_scoring(tok, dev_records, t["max_seq_length"])

    model = AutoModelForCausalLM.from_pretrained(m["base"], dtype=torch.bfloat16, device_map="auto", attn_implementation="eager")
    model.config.use_cache = False
    lc = m["lora"]
    model = get_peft_model(model, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], bias="none",
                                             task_type="CAUSAL_LM", target_modules=lc["target_modules"]))
    model.print_trainable_parameters()

    steps_per_epoch = max(1, len(ds) // (t["batch_size"] * t["grad_accum"]))
    log_path = os.path.join(run, "train_log.csv")
    rows = []

    class DevNLL(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            g = float((logs or {}).get("grad_norm", 0.0))
            if g != g:                                   # NaN gradients never recover: stop at the first log
                raise FloatingPointError(f"NaN gradient norm at step {state.global_step}")

        def on_epoch_end(self, args, state, control, model=None, **kw):
            was_training = model.training
            model.eval()
            r = nll_mod.score(model, dev_items, tok.pad_token_id, batch_size=t.get("nll_batch_size", 4))
            if was_training:
                model.train()
            ep = int(round(state.epoch))
            train_loss = [h["loss"] for h in state.log_history if "loss" in h and h.get("epoch", 0) > ep - 1]
            rows.append({"epoch": ep, "step": state.global_step, "train_loss": float(sum(train_loss) / max(len(train_loss), 1)),
                         **{f"dev_{k}": v for k, v in r.items()}})
            pd.DataFrame(rows).to_csv(log_path, index=False)
            print(f"[epoch {ep}] dev diary NLL {r['diary_nats']:.2f} nats  (train loss {rows[-1]['train_loss']:.4f})", flush=True)
            best = min(x["dev_diary_nats"] for x in rows)
            since_best = ep - min(x["epoch"] for x in rows if x["dev_diary_nats"] == best)
            if since_best >= t["patience"]:
                print(f"early stop: {since_best} epochs without dev improvement", flush=True)
                control.should_training_stop = True
            return control

    args = TrainingArguments(
        output_dir=ckpt_dir, per_device_train_batch_size=t["batch_size"], gradient_accumulation_steps=t["grad_accum"],
        learning_rate=t["lr"], weight_decay=t["weight_decay"], lr_scheduler_type=t["scheduler"],
        warmup_steps=max(10, int(steps_per_epoch * t["max_epochs"] * t["warmup_frac"])),
        num_train_epochs=t["max_epochs"], bf16=True, gradient_checkpointing=True, optim="adamw_torch",
        save_strategy="epoch", save_total_limit=None, logging_steps=max(1, steps_per_epoch // 5),
        report_to="none", remove_unused_columns=False, seed=t.get("seed", 42), data_seed=t.get("seed", 42))
    trainer = Trainer(model=model, train_dataset=ds, args=args, data_collator=_Collator(tok.pad_token_id),
                      callbacks=[DevNLL()])
    trainer.train()

    log = pd.DataFrame(rows)
    rule = t.get("select_rule", "tolerance")
    sel = select_epoch(log, t["select_tolerance"], rule)
    ck = os.path.join(ckpt_dir, f"checkpoint-{int(sel['step'])}")
    selection = {"epoch": int(sel["epoch"]), "step": int(sel["step"]), "checkpoint": ck,
                 "dev_diary_nats": float(sel["dev_diary_nats"]), "dev_min": float(log["dev_diary_nats"].min()),
                 "rule": RULES[rule].format(tol=t["select_tolerance"])}
    json.dump(selection, open(os.path.join(run, "selection.json"), "w"), indent=1)
    if not t.get("keep_optimizer_state", False):
        for d in os.listdir(ckpt_dir):
            for f in ("optimizer.pt", "scheduler.pt"):
                p = os.path.join(ckpt_dir, d, f)
                if os.path.exists(p):
                    os.remove(p)
    if t.get("keep_only_selected", False):
        for d in os.listdir(ckpt_dir):
            if d.startswith("checkpoint-") and os.path.join(ckpt_dir, d) != ck:
                shutil.rmtree(os.path.join(ckpt_dir, d))
    print("selected", selection, flush=True)
    return selection
