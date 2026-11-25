"""Non-LLM reference generators. They emit the same parsed-contact frames as the LLM pipeline, so they are
evaluated with identical code.

hotdeck  each target respondent receives the full real diary of a randomly drawn training respondent who
         matches on a cascade of keys (falling back to coarser keys when no donor matches). K donors
         are drawn independently per respondent. This is the bar any generator must clear: it is
         "perfectly realistic" diaries with crude conditioning.
"""
import numpy as np
import pandas as pd

from .metrics import age_bin

CASCADES = {
    "rich": [["k_age", "gender", "k_hh", "occupation", "work_attendance_sem", "school_attendance_sem", "region"],
             ["k_age", "gender", "k_hh", "occupation", "work_attendance_sem"],
             ["k_age", "gender", "k_hh"], ["k_age", "gender"], ["k_age"]],
    "agegender": [["k_age", "gender"], ["k_age"]],
}


def _keys(demos):
    d = demos.copy()
    d["k_age"] = age_bin(d["age"])
    v = pd.to_numeric(d["hh_size"], errors="coerce")
    d["k_hh"] = np.where(np.isnan(v), -1, np.minimum(v, 5)).astype(int)
    return d


def hotdeck(target_demos, donor_demos, donor_parsed, K=5, cascade="rich", seed=7):
    """target_demos/donor_demos: DataFrames of codec demos. donor_parsed: parsed real diaries of donors."""
    td, dd = _keys(target_demos), _keys(donor_demos)
    levels = CASCADES[cascade]
    idx = [dd.groupby(keys)["part_id"].apply(list).to_dict() for keys in levels]
    by_pid = {p: g for p, g in donor_parsed.groupby("part_id")}
    rng = np.random.default_rng(seed)
    pieces, used_level = [], []
    for _, r in td.iterrows():
        for li, keys in enumerate(levels):
            pool = idx[li].get(tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]])
            pool = [p for p in (pool or []) if p != r["part_id"]]   # leave-one-out for in-sample targets
            if pool:
                break
        used_level.append(li)
        for k in range(K):
            g = by_pid[pool[rng.integers(len(pool))]].copy()
            g["part_id"] = r["part_id"]
            g["sample_idx"] = k
            pieces.append(g)
    out = pd.concat(pieces, ignore_index=True)
    return out, np.bincount(used_level, minlength=len(levels)).tolist()
