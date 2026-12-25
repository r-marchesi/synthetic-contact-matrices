"""RQ1 (training data size) and RQ4 (Gemma-2-27B vs 9B) tables: results/rq1_table.csv, results/rq4_table.csv.
Mean over folds of each metric with paired differences (SE = sqrt(sum of fold se^2) / n folds, normal 95% intervals).
RQ1: LLM vs hot-deck and cell mean, 5 folds. RQ4: fold 0 only."""
import os
import numpy as np, pandas as pd
from common import OUT, SIZES, fold0, metrics, runs
M = ["wsmad", "mae_total", "mae_home", "mae_work", "mae_school", "r0_ratio", "volume_tvd", "mean_vol_gen"]


def table(pairs, pop):
    """pairs: list over folds of {name: run}; the first name is compared with the others."""
    G = [{k: metrics(r, pop) for k, r in p.items()} for p in pairs]
    miss = [r for p, g in zip(pairs, G) for k, r in p.items() if g[k] is None]
    if miss:
        print("missing", pop, miss); return []
    names = list(pairs[0]); out = []
    for m in M:
        r = {"metric": m, "real": np.mean([g[names[0]][0]["mean_vol_real"] for g in G]) if m == "mean_vol_gen" else np.nan}
        for k in names:
            r[k] = np.mean([g[k][0][m] for g in G])
        for k in names[1:]:
            for g in G:
                assert g[names[0]][0]["bootstrap"] == g[k][0]["bootstrap"], (k, "not paired")
            d = np.mean([g[names[0]][0][m] - g[k][0][m] for g in G])
            se = np.sqrt(sum((g[names[0]][1][m] - g[k][1][m]).std(ddof=1) ** 2 for g in G)) / len(G)
            r.update({f"d_{k}": d, f"d_{k}_lo": d - 1.96 * se, f"d_{k}_hi": d + 1.96 * se})
        out.append(r)
    return out


rows1, rows4 = [], []
for pop in ("test", "synth"):
    for s in SIZES:
        f = [dict(zip(("llm", "hotdeck", "cellmean"), x)) for x in zip(*(runs(k, s) for k in ("llm", "hotdeck", "cellmean")))]
        rows1 += [{"population": pop, "size": s, **r} for r in table(f, pop)]
        rows4 += [{"population": pop, "size": s, **r} for r in table([{"llm27b": f"exp08_rq4_gemma27b_p{s}", "llm9b": fold0("llm", s),
                                                                       "hotdeck": fold0("hotdeck", s)}], pop)]
for n, rows in (("rq1", rows1), ("rq4", rows4)):
    if rows:
        t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, f"{n}_table.csv"), index=False)
        print(n); print(t[t.metric.isin(["wsmad", "mae_total", "r0_ratio", "mean_vol_gen"])].round(3).to_string(index=False))
