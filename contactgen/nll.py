"""Teacher-forced negative log-likelihood of real diaries: a proper scoring rule for the conditional
diary distribution, used for early stopping (dev set) and model comparison. Split into the
[PLAN] block and the [CONTACTS] block. Units: nats per diary (sum over completion tokens)."""
import numpy as np


def encode_for_scoring(tok, records, max_len=2048):
    items = []
    for r in records:
        p, c = r["prompt"], r["completion"]
        pt = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        ft = tok.apply_chat_template([{"role": "user", "content": p}, {"role": "assistant", "content": c}],
                                     tokenize=False, add_generation_prompt=False)
        ids = tok(ft, add_special_tokens=False)["input_ids"][:max_len]
        pl = len(tok(pt, add_special_tokens=False)["input_ids"])
        cut = c.find("[CONTACTS]")
        bl = len(tok(pt + c[:cut], add_special_tokens=False)["input_ids"]) if cut >= 0 else pl
        items.append((ids, pl, bl))
    return items


def score(model, items, pad_id, batch_size=4):
    import torch
    import torch.nn.functional as F
    dev = next(model.parameters()).device
    res = []
    order = np.argsort([len(x[0]) for x in items])
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            batch = [items[j] for j in order[i:i + batch_size]]
            L = max(len(b[0]) for b in batch)
            ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            for r, (x, _, _) in enumerate(batch):
                ids[r, :len(x)] = torch.tensor(x)
                att[r, :len(x)] = 1
            logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
            for r, (x, pl, bl) in enumerate(batch):
                lp = F.log_softmax(logits[r, :len(x) - 1].float(), dim=-1)
                tgt = torch.tensor(x[1:], device=lp.device)
                nll = -lp.gather(1, tgt[:, None])[:, 0].cpu().numpy()   # nll[t] scores token t+1
                res.append((nll[pl - 1:bl - 1].sum(), nll[bl - 1:].sum(), len(x) - pl))
            del logits
    a = np.array(res, dtype=float)
    return {"diary_nats": float((a[:, 0] + a[:, 1]).mean()), "plan_nats": float(a[:, 0].mean()),
            "contacts_nats": float(a[:, 1].mean()), "per_token": float((a[:, 0] + a[:, 1]).sum() / a[:, 2].sum())}


def temperature_curves(model, items, pad_id, temps, batch_size=4):
    """Dev NLL (nats per diary) of the [PLAN] and [CONTACTS] blocks when logits are divided by T, for each T.
    Temperature scaling (Guo et al. 2017): the T minimising held-out NLL is the maximum-likelihood correction of
    an over- (T > 1) or under-confident (T < 1) model; it changes calibration, not the ranking of tokens."""
    import torch
    import torch.nn.functional as F
    dev = next(model.parameters()).device
    T = torch.tensor(temps, dtype=torch.float32, device=dev)
    plan = np.zeros(len(temps)); cont = np.zeros(len(temps)); n = 0
    order = np.argsort([len(x[0]) for x in items])
    with torch.no_grad():
        for i in range(0, len(items), batch_size):
            batch = [items[j] for j in order[i:i + batch_size]]
            L = max(len(b[0]) for b in batch)
            ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            for r, (x, _, _) in enumerate(batch):
                ids[r, :len(x)] = torch.tensor(x)
                att[r, :len(x)] = 1
            logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
            for r, (x, pl, bl) in enumerate(batch):
                lg = logits[r, pl - 1:len(x) - 1].float()                    # positions predicting completion tokens
                tgt = torch.tensor(x[pl:], device=dev)
                tl = lg.gather(1, tgt[:, None])[:, 0]                          # target logit
                split = bl - pl
                for ti in range(len(temps)):
                    nll = torch.logsumexp(lg / T[ti], dim=-1) - tl / T[ti]
                    plan[ti] += float(nll[:split].sum()); cont[ti] += float(nll[split:].sum())
                n += 1
            del logits
    return {"temps": list(map(float, temps)), "plan_nats": (plan / n).tolist(), "contacts_nats": (cont / n).tolist()}
