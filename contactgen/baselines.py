"""Non-LLM reference generators. They emit the same parsed-contact frames as the LLM pipeline, so they are
evaluated with identical code.

hotdeck   (mode "draw") each target respondent receives the full real diary of a randomly drawn training
          respondent who matches on a cascade of keys (falling back to coarser keys when no donor matches).
          K donors are drawn independently, with replacement, per respondent.
cell mean (mode "cellmean", cascade "agegender") each target respondent receives the diaries of ALL donors in
          its matched cell (a random subset of K when the cell is larger), without replacement. Averaged over
          respondents this is the standard empirical survey matrix by age and gender: the main comparator.

When no donor matches even the coarsest key (e.g. an age band absent from the training data, as in RQ3 at 0%),
both modes fall back to the nearest age band that has donors, same gender first, then any gender.
"""
import numpy as np
import pandas as pd

from .metrics import age_bin

CASCADES = {
    "rich": [["k_age", "gender", "k_hh", "occupation", "work_attendance_sem", "school_attendance_sem", "region"],
             ["k_age", "gender", "k_hh", "occupation", "work_attendance_sem"],
             ["k_age", "gender", "k_hh"], ["k_age", "gender"], ["k_age"]],
    "agegender": [["k_age", "gender"], ["k_age"]],
    # same keys as "rich", dropped in another order so household size and attendance are kept longest:
    # region, then occupation, then gender, then household size, then work and school attendance
    "attendance_last": [
        ["k_age", "gender", "k_hh", "occupation", "work_attendance_sem", "school_attendance_sem", "region"],
        ["k_age", "gender", "k_hh", "occupation", "work_attendance_sem", "school_attendance_sem"],
        ["k_age", "gender", "k_hh", "work_attendance_sem", "school_attendance_sem"],
        ["k_age", "k_hh", "work_attendance_sem", "school_attendance_sem"],
        ["k_age", "work_attendance_sem", "school_attendance_sem"],
        ["k_age"]],
}
FALLBACKS = ["nearest age band, same gender", "nearest age band"]


def _keys(demos):
    d = demos.copy()
    d["k_age"] = age_bin(d["age"])
    v = pd.to_numeric(d["hh_size"], errors="coerce")
    d["k_hh"] = np.where(np.isnan(v), -1, np.minimum(v, 5)).astype(int)
    return d


def _nearest_age_pool(r, by_age_gender, by_age):
    """Donors from the nearest non-empty age band(s) (both neighbours pooled on a tie); same gender first."""
    own = r["part_id"]
    for li, (index, key) in enumerate([(by_age_gender, lambda a: (a, r["gender"])), (by_age, lambda a: a)]):
        ages = sorted({k[0] if isinstance(k, tuple) else k for k in index})
        if np.isnan(r["k_age"]) or not ages:
            continue
        for dist in sorted({abs(a - r["k_age"]) for a in ages}):
            pool = [p for a in ages if abs(a - r["k_age"]) == dist for p in index.get(key(a), []) if p != own]
            if pool:
                return pool, li
    return [], None


def hotdeck(target_demos, donor_demos, donor_parsed, K=5, cascade="rich", seed=7, mode="draw"):
    """target_demos/donor_demos: DataFrames of codec demos. donor_parsed: parsed real diaries of donors.
    -> (parsed frame with part_id = target and sample_idx, counts of targets matched at each level:
        the cascade levels, then FALLBACKS)."""
    if mode not in ("draw", "cellmean"):
        raise ValueError(f"unknown hot-deck mode {mode!r}")
    td, dd = _keys(target_demos), _keys(donor_demos)
    levels = CASCADES[cascade]
    idx = [dd.groupby(keys)["part_id"].apply(list).to_dict() for keys in levels]
    by_age_gender = dd.groupby(["k_age", "gender"])["part_id"].apply(list).to_dict()
    by_age = dd.groupby("k_age")["part_id"].apply(list).to_dict()
    by_pid = {p: g for p, g in donor_parsed.groupby("part_id")}
    rng = np.random.default_rng(seed)
    pieces, used_level = [], []
    for _, r in td.iterrows():
        pool, used = [], None
        for li, keys in enumerate(levels):
            pool = idx[li].get(tuple(r[k] for k in keys) if len(keys) > 1 else r[keys[0]])
            pool = [p for p in (pool or []) if p != r["part_id"]]   # leave-one-out for in-sample targets
            if pool:
                used = li
                break
        if not pool:
            pool, fb = _nearest_age_pool(r, by_age_gender, by_age)
            if not pool:
                raise ValueError(f"no hot-deck donor for respondent {r['part_id']} (age {r['age']})")
            used = len(levels) + fb
        used_level.append(used)
        if mode == "draw":
            chosen = [pool[rng.integers(len(pool))] for _ in range(K)]
        else:
            chosen = pool if len(pool) <= K else list(rng.choice(pool, size=K, replace=False))
        for k, p in enumerate(chosen):
            g = by_pid[p].copy()
            g["part_id"] = r["part_id"]
            g["sample_idx"] = k
            pieces.append(g)
    out = pd.concat(pieces, ignore_index=True)
    return out, np.bincount(used_level, minlength=len(levels) + len(FALLBACKS)).tolist()
