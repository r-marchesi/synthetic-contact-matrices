"""Frozen respondent splits (data/clean/splits.json), built once.

test   = the legacy exp 02-07 validation ids (996). Held out: never used for selection again.
dev    = 10% of the legacy training pool, stratified by age band x gender. Early stopping / tuning only.
pool   = remaining training respondents.
rq1    = nested stratified subsets of the pool: p100 > p80 > p50 > p30 > p10      (reference doc, RQ1)
rq3    = per under-represented group: training sets of FIXED size in which the group's share is
         f0, f10, f25, f50 or f100 (natural share) of its pool members; group members are nested
         across levels, the non-group members removed to keep N fixed are nested too.  (doc, RQ3)
cv     = cross-fitting folds in data/clean/crossfit.json (build_crossfit): fold 0 = the above, folds 1-4 rotate
         the test set over the legacy training respondents.
pcv    = the same, split by PERSON (data/clean/crossfit_person.json, build_personfit): 1,236 people answered both
         survey waves, and their two questionnaires always stay in the same part (test, dev or pool) of a fold.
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
CV_FOLDS = 5                                    # fold 0 = the frozen test set, folds 1-4 partition the rest
CROSSFIT_JSON = os.path.join(paths.CLEAN_DIR, "crossfit.json")
PERSONFIT_JSON = os.path.join(paths.CLEAN_DIR, "crossfit_person.json")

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


def _rq1_subsets(pool_df, seed):
    rq1, current, prev = {}, pool_df, 1.0
    for name, frac in RQ1_FRACTIONS:
        current = _stratified_subset(current, frac / prev, seed)
        rq1[name] = sorted(current["part_id"])
        prev = frac
    return rq1


def build_splits(resp, legacy_dir=paths.LEGACY_SPLITS_DIR, seed=SEED, dev_frac=0.10):
    resp = resp.copy()
    resp["part_id"] = resp["part_id"].astype(str)
    test = set(pd.read_csv(os.path.join(legacy_dir, "val_ids.csv"), dtype=str)["part_id"])
    legacy_train = set(pd.read_csv(os.path.join(legacy_dir, "train_ids_100_percent.csv"), dtype=str)["part_id"])
    assert not test & legacy_train
    trainable = resp[resp["part_id"].isin(legacy_train)]
    pool_df, dev_df = train_test_split(trainable, test_size=dev_frac, stratify=strata(trainable), random_state=seed)

    rq1 = _rq1_subsets(pool_df, seed)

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


def build_crossfit(resp, splits, n_folds=CV_FOLDS, seed=SEED, dev_frac=0.10):
    """Cross-fitting folds (2026-11-28 audit, C1). The recipe was tuned while looking at the legacy test set, so its
    test figures are adaptively selected. Fold 0 = the frozen splits unchanged (existing runs). Folds 1..n-1 partition
    the legacy training respondents (stratified by age band x gender); each takes a turn as test set, and the rest of
    the survey (legacy test included) is split into dev/pool/rq1 exactly as in build_splits. Folds 1..n-1 together
    give recipe-blind estimates on every respondent the recipe search never scored."""
    from sklearn.model_selection import StratifiedKFold
    resp = resp.copy()
    resp["part_id"] = resp["part_id"].astype(str)
    test0, legacy_train = set(splits["test"]), set(splits["dev"]) | set(splits["pool"])
    everyone = test0 | legacy_train
    resp = resp[resp["part_id"].isin(everyone)]
    lt = resp[resp["part_id"].isin(legacy_train)]
    folds = {"0": {k: splits[k] for k in ("test", "dev", "pool", "rq1")}}
    skf = StratifiedKFold(n_splits=n_folds - 1, shuffle=True, random_state=seed)
    for k, (_, te) in enumerate(skf.split(lt, strata(lt)), start=1):
        test = set(lt.iloc[te]["part_id"])
        rest = resp[~resp["part_id"].isin(test)]
        pool_df, dev_df = train_test_split(rest, test_size=dev_frac, stratify=strata(rest), random_state=seed)
        folds[str(k)] = {"test": sorted(test), "dev": sorted(dev_df["part_id"]), "pool": sorted(pool_df["part_id"]),
                         "rq1": _rq1_subsets(pool_df, seed)}
    seen = set()
    for k, f in folds.items():
        t, d, p = set(f["test"]), set(f["dev"]), set(f["pool"])
        assert not (t & d or t & p or d & p) and t | d | p == everyone, k
        assert all(set(v) <= p for v in f["rq1"].values()), k
        assert not t & seen
        seen |= t
    assert seen == everyone
    return {"meta": {"seed": seed, "n_folds": n_folds, "dev_frac": dev_frac,
                     "sizes": {k: {"test": len(f["test"]), "dev": len(f["dev"]), "pool": len(f["pool"])} for k, f in folds.items()},
                     "note": "fold 0 = data/clean/splits.json; see contactgen/splits.py build_crossfit"},
            "folds": folds}


def write_crossfit(resp, path=None, overwrite=False):
    path = path or CROSSFIT_JSON
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists; folds are frozen (pass overwrite=True deliberately)")
    cv = build_crossfit(resp, load_splits())
    with open(path, "w") as f:
        json.dump(cv, f, indent=1)
    return cv


def build_personfit(resp, panel, n_folds=CV_FOLDS, seed=SEED, dev_folds=9):
    """Cross-fitting folds by person. panel: Series part_id -> person id (raw MixIT panel_id); questionnaires without
    one are their own person. Test folds, and dev (1/dev_folds of the rest, about the size used by the other splits),
    are stratified by age band x gender and grouped by person. Only the full pool (p100) is defined."""
    from sklearn.model_selection import StratifiedGroupKFold
    resp = resp.copy()
    resp["part_id"] = resp["part_id"].astype(str)
    resp = resp.sort_values("part_id").reset_index(drop=True)
    person = resp["part_id"].map(panel)
    person = person.where(person.notna(), "q" + resp["part_id"]).astype(str)
    folds = {}
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (rest, te) in enumerate(outer.split(resp, strata(resp), person)):
        r = resp.iloc[rest]
        inner = StratifiedGroupKFold(n_splits=dev_folds, shuffle=True, random_state=seed)
        pool, dev = next(inner.split(r, strata(r), person.iloc[rest]))
        f = {"test": sorted(resp.iloc[te]["part_id"]), "dev": sorted(r.iloc[dev]["part_id"]),
             "pool": sorted(r.iloc[pool]["part_id"])}
        folds[str(k)] = {**f, "rq1": {"p100": f["pool"]}}
    who, seen = dict(zip(resp["part_id"], person)), []
    for k, f in folds.items():
        P = [{who[i] for i in f[x]} for x in ("test", "dev", "pool")]
        assert not (P[0] & P[1] or P[0] & P[2] or P[1] & P[2]), k
        assert sum(len(f[x]) for x in ("test", "dev", "pool")) == len(resp), k
        seen += f["test"]
    assert sorted(seen) == sorted(resp["part_id"])
    return {"meta": {"seed": seed, "n_folds": n_folds, "dev_folds": dev_folds, "n_persons": int(person.nunique()),
                     "sizes": {k: {x: len(f[x]) for x in ("test", "dev", "pool")} for k, f in folds.items()},
                     "note": "grouped by person (panel_id); see contactgen/splits.py build_personfit"},
            "folds": folds}


def write_personfit(resp, panel_csv, path=None, overwrite=False):
    path = path or PERSONFIT_JSON
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} exists; folds are frozen (pass overwrite=True deliberately)")
    raw = pd.read_csv(panel_csv, usecols=["part_id", "panel_id"], dtype=str).dropna()
    pf = build_personfit(resp, raw.drop_duplicates("part_id").set_index("part_id")["panel_id"])
    with open(path, "w") as f:
        json.dump(pf, f, indent=1)
    return pf


def load_splits(path=paths.SPLITS_JSON):
    with open(path) as f:
        sp = json.load(f)
    if os.path.exists(CROSSFIT_JSON):
        with open(CROSSFIT_JSON) as f:
            sp["cv"] = json.load(f)["folds"]
    if os.path.exists(PERSONFIT_JSON):
        with open(PERSONFIT_JSON) as f:
            sp["pcv"] = json.load(f)["folds"]
    return sp


def resolve(splits, name):
    """'test' | 'dev' | 'pool' | 'rq1/p50' | 'rq3/age70p/f10' | 'rq3/age70p/test'
    | 'cv/<fold>/test|dev|pool|p10..p100' | 'pcv/<fold>/test|dev|pool|p100' -> list of part_ids."""
    parts = name.split("/")
    if parts[0] in ("test", "dev", "pool"):
        return splits[parts[0]]
    if parts[0] in ("cv", "pcv"):
        if parts[0] not in splits:
            raise KeyError(f"{parts[0]} folds not built: python -m contactgen build-" + ("crossfit" if parts[0] == "cv" else "personfit"))
        f = splits[parts[0]][parts[1]]
        return f[parts[2]] if parts[2] in ("test", "dev", "pool") else f["rq1"][parts[2]]
    if parts[0] == "rq1":
        return splits["rq1"][parts[1]]
    if parts[0] == "rq3":
        g = splits["rq3"][parts[1]]
        return g["test_ids_in_group"] if parts[2] == "test" else g["levels"][parts[2]]
    raise KeyError(name)
