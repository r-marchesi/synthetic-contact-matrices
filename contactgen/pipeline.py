"""Run stages: prepare -> train -> sample -> evaluate, all driven by one resolved config.

runs/<name>/
  config.yaml            resolved config (refuses to overwrite a different one)
  data/{train,dev}.jsonl prompts/completions actually used
  train_log.csv          per-epoch train loss + dev NLL
  selection.json         selected checkpoint
  checkpoints/           LoRA adapters (optimizer state removed)
  samples/<pop>.jsonl    raw generations (LLM runs)
  samples/<pop>.parquet  parsed contacts (all runs)
  metrics/<pop>.json     point estimates, bootstrap CIs, extras
  metrics/<pop>_boot.csv bootstrap replicates (paired comparisons across runs)
  metrics/<pop>_subgroups.csv   RQ2 table
"""
import json
import os

import numpy as np
import pandas as pd

from . import baselines, codec as codec_mod, config, data, metrics, paths, splits as splits_mod, synthpop

HEADLINE_FOR_CI = ["wsmad", "mae_total", "mae_home", "mae_work", "mae_school", "r0_ratio", "volume_tvd",
                   "mean_vol_gen", "varmean_gen"]


# ----------------------------------------------------------------------------- shared loading
class Ctx:
    def __init__(self, cfg, run):
        self.cfg, self.run = cfg, run
        self.resp = data.load_respondents()
        self.contacts = data.load_contacts()
        self.splits = splits_mod.load_splits()
        self.codec = codec_mod.get(cfg["data"]["codec"])
        self._order = pd.Series(np.arange(len(self.resp)), index=self.resp["part_id"].values)

    def ordered(self, ids):
        """ids in respondents.csv order (exp-07 file order; matters for exact C2ST reproduction)."""
        ids = list(set(ids))
        return sorted(ids, key=lambda p: self._order[p])

    def train_ids(self):
        return self.ordered(splits_mod.resolve(self.splits, self.cfg["data"]["train"]))

    def dev_ids(self):
        return self.ordered(splits_mod.resolve(self.splits, self.cfg["data"]["dev"]))

    def records(self, ids, resp=None, with_completion=True):
        return codec_mod.encode_records(self.codec, self.resp if resp is None else resp, self.contacts, ids, with_completion)

    def demos_frame(self, records):
        return pd.DataFrame([r["demos"] for r in records])

    def real_parsed(self, ids):
        recs = self.records(ids)
        return codec_mod.parse_frame(self.codec, [r["part_id"] for r in recs], [r["completion"] for r in recs]), recs

    def population(self, name):
        """-> (respondents DataFrame in order, reference ids or None, paired flag)."""
        p = self.cfg["populations"][name]
        if "synthpop" in p:
            syn = pd.read_csv(os.path.join(paths.SYNTHPOP_DIR, p["synthpop"] + ".csv"), dtype={"part_id": str})
            if p.get("n"):
                syn = syn.head(p["n"])
            ref = self.ordered(splits_mod.resolve(self.splits, p.get("reference", "test")))
            return syn, ref, False
        ids = self.train_ids() if p["ids"] == "train" else self.ordered(splits_mod.resolve(self.splits, p["ids"]))
        if p.get("n") and p["n"] < len(ids):      # random subset (in-sample population, smoke tests)
            rng = np.random.default_rng(p.get("seed", 0))
            ids = self.ordered(rng.choice(ids, p["n"], replace=False).tolist())
        r = self.resp.set_index("part_id", drop=False).loc[ids].reset_index(drop=True)
        return r, ids, True


def _write_jsonl(path, recs):
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


# ----------------------------------------------------------------------------- stages
def build_data(overwrite_splits=False, synth_n=4980, synth_seed=0):
    resp, _ = data.write_tables()
    if overwrite_splits or not os.path.exists(paths.SPLITS_JSON):
        splits_mod.write_splits(resp, overwrite=overwrite_splits)
    sp = splits_mod.load_splits()
    syn, p = synthpop.write(resp, sp["test"], "test", synth_n, synth_seed)
    test = resp[resp["part_id"].isin(set(sp["test"]))]
    print(f"respondents {len(resp)}  test {len(sp['test'])}  dev {len(sp['dev'])}  pool {len(sp['pool'])}")
    print({k: len(v) for k, v in sp["rq1"].items()})
    for g, v in sp["rq3"].items():
        print(g, "fixed N", v["n_fixed"], "group in pool", v["n_group_in_pool"], "test in group", len(v["test_ids_in_group"]))
    print(f"synthetic population {p}: novelty vs test {synthpop.novelty(syn, test):.1%}, vs all {synthpop.novelty(syn, resp):.1%}")


def prepare(ctx):
    config.save(ctx.cfg, ctx.run)
    d = os.path.join(ctx.run, "data")
    os.makedirs(d, exist_ok=True)
    tr, dv = ctx.records(ctx.train_ids()), ctx.records(ctx.dev_ids())
    _write_jsonl(os.path.join(d, "train.jsonl"), tr)
    _write_jsonl(os.path.join(d, "dev.jsonl"), dv)
    return tr, dv


def stage_train(cfg, run):
    from . import train as train_mod
    ctx = Ctx(cfg, run)
    tr, dv = prepare(ctx)
    print(f"[{cfg['name']}] train {len(tr)}  dev {len(dv)}  codec {cfg['data']['codec']}", flush=True)
    return train_mod.train(cfg, run, tr, dv)


def stage_sample(cfg, run, only=None):
    ctx = Ctx(cfg, run)
    config.save(cfg, run)
    out = os.path.join(run, "samples")
    os.makedirs(out, exist_ok=True)
    pops = [p for p in cfg["populations"] if only is None or p in only]
    if cfg["kind"] == "hotdeck":
        donors = ctx.train_ids()
        donor_parsed, donor_recs = ctx.real_parsed(donors)
        for name in pops:
            resp, _, _ = ctx.population(name)
            recs = ctx.records(resp["part_id"].tolist(), resp=resp, with_completion=False)
            parsed, levels = baselines.hotdeck(ctx.demos_frame(recs), ctx.demos_frame(donor_recs), donor_parsed,
                                               K=cfg["populations"][name]["K"], cascade=cfg["hotdeck"]["cascade"],
                                               seed=cfg["hotdeck"]["seed"])
            parsed.to_parquet(os.path.join(out, f"{name}.parquet"))
            print(f"{name}: hot-deck donors matched at cascade levels {levels}", flush=True)
        return
    from . import sample as sample_mod
    sel = json.load(open(os.path.join(run, "selection.json")))
    ck = cfg["sample"].get("checkpoint") or sel["checkpoint"]
    merged = sample_mod.merge(cfg["model"]["base"], ck, os.path.join(run, "merged"))
    jobs = []
    for name in pops:
        resp, _, _ = ctx.population(name)
        recs = ctx.records(resp["part_id"].tolist(), resp=resp, with_completion=False)
        jobs.append((os.path.join(out, f"{name}.jsonl"), recs, cfg["populations"][name]["K"]))
    sample_mod.generate(merged, jobs, cfg["sample"])
    if not cfg["sample"].get("keep_merged", False):
        sample_mod.cleanup_merged(merged)
    for name in pops:
        _parse_samples(ctx, name)


def _parse_samples(ctx, name):
    g = pd.read_json(os.path.join(ctx.run, "samples", f"{name}.jsonl"), lines=True, dtype={"part_id": str})
    parsed = codec_mod.parse_frame(ctx.codec, g["part_id"], g["text"], extra={"sample_idx": g["sample_idx"].values})
    parsed.to_parquet(os.path.join(ctx.run, "samples", f"{name}.parquet"))
    return parsed, g


def _boot_weights(n, B, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)


def evaluate_population(ctx, name):
    ev = ctx.cfg["evaluate"]
    resp, ref_ids, paired = ctx.population(name)
    gen_recs = ctx.records(resp["part_id"].tolist(), resp=resp, with_completion=False)
    gen_st = metrics.strata(ctx.demos_frame(gen_recs))
    pq = os.path.join(ctx.run, "samples", f"{name}.parquet")
    raw = os.path.join(ctx.run, "samples", f"{name}.jsonl")
    parsed = pd.read_parquet(pq) if os.path.exists(pq) else _parse_samples(ctx, name)[0]
    real_parsed, real_recs = ctx.real_parsed(ref_ids)
    real_st = metrics.strata(ctx.demos_frame(real_recs))
    real, gen = metrics.Side(real_st, real_parsed), metrics.Side(gen_st, parsed)
    K = int(parsed["sample_idx"].max()) + 1

    point, mats = metrics.headline(real, gen)
    res = {"run": ctx.cfg["name"], "population": name, "paired": paired, "n_respondents": gen.n, "n_reference": real.n,
           "K": K, **point}
    res["syntax_valid_pct"] = float(gen.diary_valid_all.mean() * 100)
    if os.path.exists(raw):
        g = pd.read_json(raw, lines=True)
        res["truncated_pct"] = float((g["finish_reason"] == "length").mean() * 100)
    if paired and K > 1:
        per = []
        for k in range(K):
            pk = parsed[parsed["sample_idx"] == k]
            per.append(metrics.wsmad(real, metrics.Side(gen_st, pk))[0])
        res["wsmad_per_sample_mean"], res["wsmad_per_sample_sd"] = float(np.mean(per)), float(np.std(per, ddof=1))
    if ev.get("c2st", True):
        res.update(metrics.c2st_suite(real, gen, 0))
    if ev.get("memorisation", True):
        tr_parsed, tr_recs = ctx.real_parsed(ctx.train_ids())
        tr_side = metrics.Side(metrics.strata(ctx.demos_frame(tr_recs)), tr_parsed)
        res["copy_rate_k3_pct"] = metrics.copy_rate(gen, tr_side, 3)
    sel = os.path.join(ctx.run, "selection.json")
    if os.path.exists(sel):
        res["selected_epoch"] = json.load(open(sel))["epoch"]

    # cluster bootstrap over respondents (same seed + same population => paired across runs)
    B = ev.get("bootstrap", 200)
    boot = []
    if B:
        Wr = _boot_weights(real.n, B, ev.get("bootstrap_seed", 0))
        Wg = Wr if paired else _boot_weights(gen.n, B, ev.get("bootstrap_seed", 0) + 1)
        for b in range(B):
            boot.append(metrics.headline(real, gen, Wr[b], Wg[b])[0])
        boot = pd.DataFrame(boot)
        boot.to_csv(os.path.join(ctx.run, "metrics", f"{name}_boot.csv"), index=False)
        # L1-type metrics (WSMAD, MAE, TVD) are inflated under resampling (duplicated respondents make the
        # matrices noisier), so percentile intervals sit above the point estimate and basic intervals
        # over-correct at small n. Report normal intervals theta +/- 1.96 SE and the bootstrap bias.
        res["ci95"] = {m: _normal_ci(point[m], boot[m]) for m in HEADLINE_FOR_CI}
        res["boot_se"] = {m: float(boot[m].std(ddof=1)) for m in HEADLINE_FOR_CI}
        res["boot_bias"] = {m: float(boot[m].mean() - point[m]) for m in HEADLINE_FOR_CI}
    res["bootstrap"] = {"B": B, "seed": ev.get("bootstrap_seed", 0), "reference_ids_hash": hash_ids(ref_ids)}
    if ev.get("subgroups", True):
        metrics.subgroup_table(real, gen).to_csv(os.path.join(ctx.run, "metrics", f"{name}_subgroups.csv"), index=False)
    np.save(os.path.join(ctx.run, "metrics", f"{name}_matrices.npy"), np.stack([mats["real"], mats["gen"]]))
    return res


def _normal_ci(theta, reps):
    se = float(reps.std(ddof=1))
    return [float(theta - 1.96 * se), float(theta + 1.96 * se)]


def hash_ids(ids):
    import hashlib
    return hashlib.sha1(",".join(sorted(ids)).encode()).hexdigest()[:12]


def stage_evaluate(cfg, run, only=None):
    ctx = Ctx(cfg, run)
    os.makedirs(os.path.join(run, "metrics"), exist_ok=True)
    out = {}
    for name in cfg["populations"]:
        if only and name not in only:
            continue
        if not os.path.exists(os.path.join(run, "samples", f"{name}.parquet")) and \
           not os.path.exists(os.path.join(run, "samples", f"{name}.jsonl")):
            print(f"skip {name}: no samples")
            continue
        r = evaluate_population(ctx, name)
        json.dump(r, open(os.path.join(run, "metrics", f"{name}.json"), "w"), indent=1, default=float)
        ci = r.get("ci95", {}).get("wsmad", [np.nan, np.nan])
        print(f"[{cfg['name']}/{name}] WSMAD {r['wsmad']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]  MAE {r['mae_total']:.4f}  "
              f"vol {r['mean_vol_gen']:.2f} (real {r['mean_vol_real']:.2f})  C2ST {r.get('c2st_joint', np.nan):.3f}  "
              f"copies {r.get('copy_rate_k3_pct', np.nan):.1f}%", flush=True)
        out[name] = r
    return out


def compare(run_a, run_b, population="test"):
    """Paired bootstrap difference A - B on the shared population (same respondents, same weights)."""
    ra = json.load(open(os.path.join(paths.run_dir(run_a), "metrics", f"{population}.json")))
    rb = json.load(open(os.path.join(paths.run_dir(run_b), "metrics", f"{population}.json")))
    if ra["bootstrap"] != rb["bootstrap"] or not (ra["paired"] and rb["paired"]):
        raise ValueError("runs were not evaluated on the same respondents with the same bootstrap seed")
    ba = pd.read_csv(os.path.join(paths.run_dir(run_a), "metrics", f"{population}_boot.csv"))
    bb = pd.read_csv(os.path.join(paths.run_dir(run_b), "metrics", f"{population}_boot.csv"))
    rows = []
    for m in HEADLINE_FOR_CI:
        d = ba[m] - bb[m]
        diff = ra[m] - rb[m]
        lo, hi = _normal_ci(diff, d)
        rows.append({"metric": m, run_a: ra[m], run_b: rb[m], "diff": diff, "ci_lo": lo, "ci_hi": hi,
                     "excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)
