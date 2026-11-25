"""Regression check: the refactored pipeline reproduces experiment 07.

1. codec v07 on data/clean/* reproduces exp-07's train/val prompts and completions byte for byte;
2. metrics.py reproduces experiments/07_semantic_causal/results/leaderboard_07_semantic.csv
   (WSMAD, matrix MAEs, R0, volume TVD/means, syntax validity, C2ST, Cramer's V delta);
3. K-sample pooling reproduces analysis_claude/out/samples_metrics.csv (Nov 2026 diagnostics).

usage (inside the container): python tests/check_exp07.py [--quick]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from contactgen import codec as codec_mod, data, metrics, paths  # noqa: E402

EXP = os.path.join(paths.ROOT, "experiments", "07_semantic_causal")
QUICK = "--quick" in sys.argv
fails = []


def check(name, a, b, tol=1e-9):
    ok = (pd.isna(a) and pd.isna(b)) or abs(float(a) - float(b)) <= tol
    print(f"  {'OK ' if ok else 'FAIL'} {name}: new {a!r} vs exp07 {b!r}")
    if not ok:
        fails.append(name)


resp, cont = data.load_respondents(), data.load_contacts()
cd = codec_mod.get("v07")

# ---------------------------------------------------------------- 1. codec
print("1. codec v07 vs exp-07 jsonl")
for fn in ["val_causal.jsonl", "train_causal_100_percent.jsonl"]:
    old = pd.read_json(os.path.join(EXP, "data", fn), lines=True, dtype={"part_id": str})
    new = codec_mod.encode_records(cd, resp, cont, old["part_id"].tolist())
    bad_p = sum(o != n["prompt"] for o, n in zip(old["prompt"], new))
    bad_c = sum(o != n["completion"] for o, n in zip(old["completion"], new))
    bad_d = sum(any(od[k] != n["demos"][k] for k in od) for od, n in zip(old["demos"], new))
    print(f"  {fn}: {len(old)} records, prompt mismatches {bad_p}, completion mismatches {bad_c}, demos mismatches {bad_d}")
    if bad_p or bad_c or bad_d:
        fails.append(f"codec {fn}")
        i = next(i for i, (o, n) in enumerate(zip(old["completion"], new)) if o != n["completion"] or old["prompt"][i] != n["prompt"])
        print("   first diff part_id", old["part_id"][i], "\n   OLD:", old["prompt"][i], old["completion"][i][:600],
              "\n   NEW:", new[i]["prompt"], new[i]["completion"][:600])

# order of real respondents = respondents.csv order (needed for identical C2ST folds)
val = pd.read_json(os.path.join(EXP, "data", "val_causal.jsonl"), lines=True, dtype={"part_id": str})
order = pd.Series(np.arange(len(resp)), index=resp["part_id"])
same_order = list(val["part_id"]) == sorted(val["part_id"], key=lambda p: order[p])
print("  val file order == respondents.csv order:", same_order)
if not same_order:
    fails.append("order")

# ---------------------------------------------------------------- 2. leaderboard
print("2. metrics vs exp-07 leaderboard")
recs = codec_mod.encode_records(cd, resp, cont, val["part_id"].tolist())
real_st = metrics.strata(pd.DataFrame([r["demos"] for r in recs]))
real = metrics.Side(real_st, codec_mod.parse_frame(cd, [r["part_id"] for r in recs], [r["completion"] for r in recs]))
lb = pd.read_csv(os.path.join(EXP, "results", "leaderboard_07_semantic.csv"))
runs = ["100_percent_full_free_epoch_14", "100_percent_plan_guided_epoch_14", "10_percent_full_free_epoch_14", "100_percent_full_free_epoch_4"]
if QUICK:
    runs = runs[:1]
for run in runs:
    row = lb[lb["Run"] == run]
    if row.empty:
        print("  (missing in leaderboard)", run)
        continue
    row = row.iloc[0]
    g = pd.read_json(os.path.join(EXP, "generated", f"generated_{run}.jsonl"), lines=True, dtype={"part_id": str})
    gen = metrics.Side(real_st, codec_mod.parse_frame(cd, g["part_id"], g["generated_completion"]))
    h, _ = metrics.headline(real, gen)
    print(" ", run)
    for new_k, old_k in [("wsmad", "WSMAD_Norm_[0,1]"), ("mae_total", "MAE_Total"), ("mae_home", "MAE_Home"),
                         ("mae_work", "MAE_Work"), ("mae_school", "MAE_School"), ("r0_ratio", "R0_Ratio"),
                         ("volume_tvd", "Volume_TVD"), ("mean_vol_real", "Mean_Vol_GT"), ("mean_vol_gen", "Mean_Vol_Gen")]:
        check(f"{run}.{new_k}", h[new_k], row[old_k], 1e-9)
    check(f"{run}.syntax_valid", gen.diary_valid_all.mean() * 100, row["Syntax_Valid_%"], 1e-9)
    c = metrics.c2st_suite(real, gen)
    check(f"{run}.c2st_joint", c["c2st_joint"], row["Joint_C2ST_AUC"], 1e-6)
    check(f"{run}.c2st_marginal", c["c2st_marginal"], row["Marginal_C2ST_AUC"], 1e-6)
    check(f"{run}.corr_delta", c["corr_delta"], row["Corr_MAE"], 1e-9)

# ---------------------------------------------------------------- 3. K-sample pooling
print("3. K-sample pooling vs analysis_claude diagnostics")
sm_path = os.path.join(paths.ROOT, "analysis_claude", "out", "samples_metrics.csv")
gpath = os.path.join(paths.ROOT, "analysis_claude", "gen", "e6_pure.jsonl")
if os.path.exists(sm_path) and os.path.exists(gpath):
    sm = pd.read_csv(sm_path).set_index("Run")
    g = pd.read_json(gpath, lines=True, dtype={"part_id": str})
    parsed = codec_mod.parse_frame(cd, g["part_id"], g["generated_completion"], extra={"sample_idx": g["sample_idx"].values})
    gen = metrics.Side(real_st, parsed)
    h, _ = metrics.headline(real, gen)
    check("e6_pure.wsmad_pooled", h["wsmad"], sm.loc["e6_pure", "WSMAD_pooled"], 1e-9)
    check("e6_pure.mae_total_pooled", h["mae_total"], sm.loc["e6_pure", "MAE_Total_pooled"], 1e-9)
    per = [metrics.wsmad(real, metrics.Side(real_st, parsed[parsed["sample_idx"] == k]))[0] for k in range(5)]
    check("e6_pure.wsmad_per_sample_mean", np.mean(per), sm.loc["e6_pure", "WSMAD"], 1e-9)
else:
    print("  (diagnostic outputs not found, skipped)")

print("\nRESULT:", "ALL OK" if not fails else f"{len(fails)} FAILURES: {fails}")
sys.exit(1 if fails else 0)
