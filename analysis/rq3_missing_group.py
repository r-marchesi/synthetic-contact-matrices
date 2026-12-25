"""RQ3 table: performance on the 201 test respondents aged 70+ as their share in training goes 0 -> 100%.
LLM = mean of 3 seeds; CI of LLM minus hot-deck combines the paired bootstrap with the seed variance. results/rq3_table.csv"""
import os
import numpy as np, pandas as pd
from common import OUT, metrics
M = ["wsmad", "mae_total", "mean_vol_gen", "volume_tvd"]


def get(run):
    return metrics(run, "group_test")


rows = []
for f in (0, 10, 25, 50, 100):
    L = [get(f"exp08_rq3_age70p_llm_f{f}_s{s}") for s in (42, 7, 123)]
    base = {"hotdeck": get(f"exp08_rq3_age70p_hotdeck2_f{f}"), "cellmean": get(f"exp08_rq3_age70p_cellmean_f{f}")}
    for m in M:
        v = np.array([x[0][m] for x in L]); bl = np.mean([x[1][m].values for x in L], 0)
        r = {"share_pct": f, "metric": m, "real": L[0][0]["mean_vol_real"] if m == "mean_vol_gen" else np.nan,
             "llm": v.mean(), "llm_seed_sd": v.std(ddof=1)}
        for k, (p, b) in base.items():
            assert p["bootstrap"] == L[0][0]["bootstrap"]
            se = np.sqrt((bl - b[m].values).std(ddof=1) ** 2 + v.var(ddof=1) / 3)
            d = v.mean() - p[m]
            r.update({k: p[m], f"d_{k}": d, f"d_{k}_lo": d - 1.96 * se, f"d_{k}_hi": d + 1.96 * se})
        rows.append(r)
t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, "rq3_table.csv"), index=False)
print(t.round(3).to_string(index=False))
