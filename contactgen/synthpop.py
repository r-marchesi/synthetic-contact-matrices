"""Synthetic respondent population for RQ1 ("starting from a synthetic population").

Method: sequential conditional resampling from the survey (synthpop-style, non-parametric).
Each variable is drawn from its empirical distribution among SOURCE respondents who match the
synthetic person on the variable's parents (already drawn); when fewer than `min_support` source
respondents match, the last parent is dropped and the draw retried. The result keeps the survey's
marginals and the main dependencies (age -> occupation -> attendance, household structure, region ->
income) while producing combinations that need not exist in the survey.

Default source = the TEST respondents, so the synthetic population is evaluated against the test
set's real diaries (aggregate, unpaired comparison) and no training respondent is reused.
"""
import os

import numpy as np
import pandas as pd

from . import paths

AGE_BANDS = [-1, 5, 10, 14, 18, 24, 34, 44, 54, 64, 74, 200]

# variable -> parents, in sampling order
ORDER = [
    ("age", []),
    ("gender", ["age_band"]),
    ("hh_size", ["age_band"]),
    ("hh_0_17", ["age_band", "hh_size"]),
    ("hh_65p", ["age_band", "hh_size", "hh_0_17"]),
    ("occupation", ["age_band", "gender"]),
    ("presence_work", ["occupation", "age_band"]),
    ("presence_school", ["occupation", "age_band"]),
    ("education", ["age_band", "occupation"]),
    ("region", ["age_band"]),
    ("income", ["region", "education", "hh_size"]),
]
CONDITIONING = [v for v, _ in ORDER]


def _band(age):
    return pd.cut(pd.to_numeric(age, errors="coerce"), AGE_BANDS, labels=False)


def _key(v):
    return "<NA>" if (v is None or (isinstance(v, float) and np.isnan(v))) else v


def generate(source, n, seed=0, min_support=5, max_tries=50):
    src = source.copy().reset_index(drop=True)
    src["age_band"] = _band(src["age"])
    cols = {c: src[c].map(_key).values for c in CONDITIONING + ["age_band"]}
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        for _ in range(max_tries):
            person = {}
            for var, parents in ORDER:
                ps = list(parents)
                while True:
                    m = np.ones(len(src), bool)
                    for p in ps:
                        m &= cols[p] == person[p]
                    if m.sum() >= min_support or not ps:
                        break
                    ps = ps[:-1]
                vals = cols[var][m]
                person[var] = vals[rng.integers(len(vals))]
                if var == "age":
                    person["age_band"] = int(_band(pd.Series([person["age"]]))[0])
            if _consistent(person):
                break
        out.append(person)
    df = pd.DataFrame(out)[CONDITIONING]
    df = df.where(df != "<NA>", np.nan).infer_objects()
    df.insert(0, "part_id", [f"S{i:06d}" for i in range(1, n + 1)])
    return df


def _consistent(p):
    try:
        hh, k, e, a = float(p["hh_size"]), float(p["hh_0_17"]), float(p["hh_65p"]), float(p["age"])
    except (TypeError, ValueError):
        return True
    if k + e > hh:
        return False
    if a < 18 and k < 1:          # in MixIT minors are always counted in hh_size_0-17
        return False
    return True


def novelty(synth, reference):
    """Share of synthetic profiles (full conditioning tuple) that do not occur in `reference`."""
    def tuples(d):
        return set(map(tuple, d[CONDITIONING].astype(str).values))
    ref = tuples(reference)
    st = list(map(tuple, synth[CONDITIONING].astype(str).values))
    return float(np.mean([t not in ref for t in st]))


def path_for(source_name, n, seed):
    return os.path.join(paths.SYNTHPOP_DIR, f"{source_name}_resample_n{n}_s{seed}.csv")


def write(resp, source_ids, source_name="test", n=4980, seed=0):
    os.makedirs(paths.SYNTHPOP_DIR, exist_ok=True)
    src = resp[resp["part_id"].isin(set(source_ids))]
    syn = generate(src, n, seed)
    p = path_for(source_name, n, seed)
    syn.to_csv(p, index=False)
    return syn, p
