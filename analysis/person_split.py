"""Does it matter that 1,236 people answered both waves? Folds by questionnaire (cv: a test person's other diary can be in
training) vs folds by person (pcv: never). 100% of the training pool, errors within each fold, averaged over 5 folds.
The two designs have different test sets per fold, but each covers all questionnaires once.
Per design: mean of each metric and LLM minus baseline (paired bootstrap within fold). results/person_split.csv"""
import os
import numpy as np, pandas as pd
from common import OUT, metrics, runs
M = ["wsmad", "mae_total", "mae_home", "mae_work", "mae_school", "r0_ratio", "volume_tvd", "mean_vol_gen"]
KINDS = ("llm", "hotdeck", "cellmean")
rows, val = [], {}
for split in ("cv", "pcv"):
    G = {k: [metrics(r, "test") for r in runs(k, 100, split)] for k in KINDS}
    for m in M:
        r = {"split": {"cv": "questionnaire", "pcv": "person"}[split], "metric": m,
             "real": np.mean([g[0]["mean_vol_real"] for g in G["llm"]]) if m == "mean_vol_gen" else np.nan}
        for k in KINDS:
            r[k] = np.mean([g[0][m] for g in G[k]])
            val[split, m, k] = (r[k], np.sqrt(sum(g[1][m].std(ddof=1) ** 2 for g in G[k])) / 5)
        for k in KINDS[1:]:
            for a, b in zip(G["llm"], G[k]):
                assert a[0]["bootstrap"] == b[0]["bootstrap"], (split, k, "not paired")
            d = r["llm"] - r[k]
            se = np.sqrt(sum((a[1][m] - b[1][m]).std(ddof=1) ** 2 for a, b in zip(G["llm"], G[k]))) / 5
            r.update({f"d_{k}": d, f"d_{k}_lo": d - 1.96 * se, f"d_{k}_hi": d + 1.96 * se})
        rows.append(r)
t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, "person_split.csv"), index=False)
print(t.round(3).to_string(index=False))
print("\nchange when splitting by person (person - questionnaire; SE treats the designs as independent)")
for m in M:
    print(f"{m:14s}", "  ".join(f"{k} {val['pcv', m, k][0] - val['cv', m, k][0]:+.4f} (se {np.hypot(val['pcv', m, k][1], val['cv', m, k][1]):.4f})" for k in KINDS))
