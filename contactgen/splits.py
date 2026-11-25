"""Frozen respondent splits (data/clean/splits.json), built once.

test   = the legacy exp 02-07 validation ids (996). Held out: never used for selection again.
dev    = 10% of the legacy training pool, stratified by age band x gender. Early stopping / tuning only.
pool   = remaining training respondents.
rq1    = nested stratified subsets of the pool: p100 > p80 > p50 > p30 > p10      (reference doc, RQ1)
rq3    = per under-represented group: training sets of FIXED size in which the group's share is
         f0, f10, f25, f50 or f100 (natural share) of its pool members; group members are nested
         across levels, the non-group members removed to keep N fixed are nested too.  (doc, RQ3)
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import paths

SEED = 42
RQ1_FRACTIONS = [("p100", 1.0), ("p80", 0.8), ("p50", 0.5), ("p30", 0.3), ("p10", 0.1)]
RQ3_LEVELS = [("f0", 0.0), ("f10", 0.10), ("f25", 0.25), ("f50", 0.50), ("f100", 1.0)]

# Under-represented groups for RQ3: name -> (pandas query on respondents.csv, description)
RQ3_GROUPS = {
    "age70p": ("age >= 70", "Respondents aged 70 or more"),
}


def strata(resp):
    age = pd.to_numeric(resp["age"], errors="coerce")
    band = np.where(age.isna() | (age >= 70), 14, np.floor(age / 5)).astype(int)
    s = pd.Series(band.astype(str), index=resp.index) + "_" + resp["gender"].astype(str).str.upper()
    counts = s.value_counts()
    return s.where(~s.isin(counts[counts < 2].index), "RARE")


def _stratified_subset(df, frac, seed):
    if frac >= 1.0:
        return df
    st = strata(df)
    sub, _ = train_test_split(df, train_size=frac, stratify=st, random_state=seed)
    return sub


def build_splits(resp, legacy_dir=paths.LEGACY_SPLITS_DIR, seed=SEED, dev_frac=0.10):
    resp = resp.copy()
    resp["part_id"] = resp["part_id"].astype(str)
    test = set(pd.read_csv(os.path.join(legacy_dir, "val_ids.csv"), dtype=str)["part_id"])
    legacy_train = set(pd.read_csv(os.path.join(legacy_dir, "train_ids_100_percent.csv"), dtype=str)["part_id"])
    assert not test & legacy_train
    trainable = resp[resp["part_id"].isin(legacy_train)]
    pool_df, dev_df = train_test_split(trainable, test_size=dev_frac, stratify=strata(trainable), random_state=seed)

    rq1, current = {}, pool_df
    prev = 1.0
    for name, frac in RQ1_FRACTIONS:
        current = _stratified_subset(current, frac / prev, seed)
        rq1[name] = sorted(current["part_id"])
        prev = frac

    rq3 = {}
    rng = np.random.default_rng(seed)
    for gname, (query, desc) in RQ3_GROUPS.items():
        in_group = set(pool_df.query(query)["part_id"])
        grp = np.array(sorted(in_group))
        non = np.array(sorted(set(pool_df["part_id"]) - in_group))
        grp_order = rng.permutation(grp)       # first k group members are included at each level
        non_order = rng.permutation(non)       # first k non-group members are dropped at each level
        n_fixed = len(non)
        levels = {}
        for lname, f in RQ3_LEVELS:
            k = int(round(f * len(grp)))
            ids = list(grp_order[:k]) + list(non_order[k:])
            assert len(ids) == n_fixed
            levels[lname] = sorted(ids)
        rq3[gname] = {"query": query, "description": desc, "n_group_in_pool": len(grp),
                      "n_fixed": n_fixed, "levels": levels,
                      "test_ids_in_group": sorted(set(resp[resp["part_id"].isin(test)].query(query)["part_id"]))}

    return {
        "meta": {"seed": seed, "dev_frac": dev_frac, "n_test": len(test), "n_dev": len(dev_df),
                 "n_pool": len(pool_df), "note": "test = legacy data/splits/val_ids.csv; see contactgen/splits.py"},
        "test": sorted(test),
        "dev": sorted(dev_df["part_id"]),
        "pool": sorted(pool_df["part_id"]),
        "rq1": rq1,
        "rq3": rq3,
    }


def write_splits(resp, path=paths.SPLITS_JSON, overwrite=False):
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists; splits are frozen (pass overwrite=True deliberately)")
    sp = build_splits(resp)
    with open(path, "w") as f:
        json.dump(sp, f, indent=1)
    return sp


def load_splits(path=paths.SPLITS_JSON):
    with open(path) as f:
        return json.load(f)


def resolve(splits, name):
    """'test' | 'dev' | 'pool' | 'rq1/p50' | 'rq3/age70p/f10' | 'rq3/age70p/test' -> list of part_ids."""
    parts = name.split("/")
    if parts[0] in ("test", "dev", "pool"):
        return splits[parts[0]]
    if parts[0] == "rq1":
        return splits["rq1"][parts[1]]
    if parts[0] == "rq3":
        g = splits["rq3"][parts[1]]
        return g["test_ids_in_group"] if parts[2] == "test" else g["levels"][parts[2]]
    raise KeyError(name)
