"""Evaluation metrics: one vectorised implementation, two-sided (real vs generated), bootstrappable.

A `Side` is a population of respondents plus one or more diaries per respondent (K samples).
Each respondent counts once: with K diaries, each diary/contact carries weight w_pid / K_pid.
Respondent weights w (multiplicities) implement the cluster bootstrap.

Paired comparisons (generated for the same respondents as the real diaries) reproduce
experiments/07_semantic_causal/scripts/04_evaluate_and_wsmad.py exactly for K=1.
Unpaired comparisons (synthetic population vs real test set) normalise each side by its own
respondent counts; WSMAD column weights and level inclusion come from the real side.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OrdinalEncoder

NB = 15  # 5-year age bins, 70+ pooled
WSMAD_DIMENSIONS = ["Age_Bracket", "Gender", "HH_Size_Bracket", "Work_Today", "School_Today",
                    "Education", "Income", "Occupation", "Region_NUTS1"]
LOCATIONS = ["Home", "Work", "School"]
SIG_FIELDS = ["location", "relationship", "setting", "age", "gender", "frequency", "phys", "distance"]


def age_bin(x):
    v = pd.to_numeric(pd.Series(x), errors="coerce").values.astype(float)
    b = np.floor(v / 5)
    b[v < 0] = np.nan
    return np.minimum(NB - 1, b)


def strata(demos):
    """demos: DataFrame of codec demos dicts -> adds WSMAD/RQ2 dimension columns + p_bin."""
    df = demos.copy()
    df["part_id"] = df["part_id"].astype(str)
    age = pd.to_numeric(df["age"], errors="coerce")
    df["Age_Bracket"] = pd.cut(age, bins=[-1, 18, 34, 49, 64, 120],
                               labels=["0-18", "19-34", "35-49", "50-64", "65+"]).astype(str)
    hh = pd.to_numeric(df["hh_size"], errors="coerce").fillna(1)
    df["HH_Size_Bracket"] = pd.cut(hh, bins=[0, 1, 2, 4, 100], labels=["1", "2", "3-4", "5+"]).astype(str)
    df["Gender"] = df["gender"].astype(str)
    df["Work_Today"] = df["work_today"].astype(str)
    df["School_Today"] = df["school_today"].astype(str)
    df["Education"] = df["education"].astype(str)
    df["Income"] = df["income"].astype(str)
    df["Occupation"] = df["occupation"].astype(str)
    df["Region_NUTS1"] = df["region"].astype(str)
    df["p_bin"] = age_bin(df["age"])
    return df.reset_index(drop=True)


class Side:
    def __init__(self, demos_strata, parsed):
        """demos_strata: output of strata() (one row per respondent, defines order).
        parsed: codec.parse_frame output, optional column sample_idx."""
        self.resp = demos_strata
        self.n = len(demos_strata)
        idx = pd.Series(np.arange(self.n), index=demos_strata["part_id"].values)
        p = parsed.copy()
        if "sample_idx" not in p.columns:
            p["sample_idx"] = 0
        p = p[p["part_id"].isin(idx.index)]
        p["ri"] = idx.loc[p["part_id"]].values
        diaries = p.drop_duplicates(["ri", "sample_idx"])
        self.K = np.bincount(diaries["ri"].values, minlength=self.n).astype(float)
        if (self.K == 0).any():
            raise ValueError(f"{int((self.K == 0).sum())} respondents have no diary")
        self.diary_valid = diaries.groupby("ri")["valid_syntax"].mean().reindex(range(self.n)).values
        self.diary_valid_all = p.groupby(["ri", "sample_idx"])["valid_syntax"].all()
        c = p[(p["valid_syntax"] == True) & (p["is_zero_contact"] == False)].copy()  # noqa: E712
        c["c_bin"] = age_bin(c["age"])
        c["p_bin"] = demos_strata["p_bin"].values[c["ri"].values]
        self.contacts = c.reset_index(drop=True)
        # per-diary volumes
        vol = c.groupby(["ri", "sample_idx"]).size()
        d = diaries[["ri", "sample_idx"]].set_index(["ri", "sample_idx"])
        d["n"] = vol.reindex(d.index).fillna(0).values
        self.vol = d.reset_index()
        self.p_bin = demos_strata["p_bin"].values
        self.parsed = p

    def unit_weights(self, w=None):
        return np.ones(self.n) if w is None else np.asarray(w, float)

    def matrix(self, w=None, loc=None, rows=None):
        """Per-capita M[p_bin, c_bin]; rows: optional boolean mask over respondents (subgroup)."""
        w = self.unit_weights(w)
        if rows is not None:
            w = w * rows
        ok = ~np.isnan(self.p_bin)
        N = np.bincount(self.p_bin[ok].astype(int), weights=w[ok], minlength=NB)
        c = self.contacts
        m = c["c_bin"].notna().values & c["p_bin"].notna().values
        if loc is not None:
            m &= (c["location"] == loc).values
        ri = c["ri"].values[m]
        cw = w[ri] / self.K[ri]
        M = np.zeros((NB, NB))
        np.add.at(M, (c["p_bin"].values[m].astype(int), c["c_bin"].values[m].astype(int)), cw)
        M = np.where(N[:, None] > 0, M / np.maximum(N[:, None], 1e-12), 0.0)
        return M, N

    def volumes(self, w=None):
        w = self.unit_weights(w)
        ri = self.vol["ri"].values
        return self.vol["n"].values, w[ri] / self.K[ri]


# ----------------------------------------------------------------------------- headline metrics
def spectral_ratio(a, b):
    ra = np.max(np.abs(np.linalg.eigvals(a)))
    return float(np.max(np.abs(np.linalg.eigvals(b))) / ra) if ra > 0 else np.nan


def _wmean_var(x, w):
    if w.sum() <= 0:
        return np.nan, np.nan
    m = np.average(x, weights=w)
    return float(m), float(np.average((x - m) ** 2, weights=w))


def tvd(a, wa, b, wb, cap=50):
    bins = np.arange(cap + 2)
    pa, _ = np.histogram(np.clip(a, 0, cap), bins=bins, weights=wa, density=True)
    pb, _ = np.histogram(np.clip(b, 0, cap), bins=bins, weights=wb, density=True)
    return float(0.5 * np.abs(pa - pb).sum())


def _levels(side, dim):
    return side.resp[dim].astype(str).values


def wsmad(real, gen, w_real=None, w_gen=None, detail=False):
    """Colleague's Weighted Subgroup Mixing Absolute Difference (normalised [0,1] variant)."""
    w_real, w_gen = real.unit_weights(w_real), gen.unit_weights(w_gen)
    dims, rows = {}, []
    for dim in WSMAD_DIMENSIONS:
        lr, lg = _levels(real, dim), _levels(gen, dim)
        tot, acc = 0.0, 0.0
        for level in np.unique(lr):
            if level.lower() in ("nan", "none"):
                continue
            mr = (lr == level).astype(float)
            if (w_real * mr).sum() < 5:
                continue
            mg = (lg == level).astype(float)
            if (w_gen * mg).sum() == 0:
                continue
            Mr, Nr = _col_matrix(real, w_real * mr)
            Mg, _ = _col_matrix(gen, w_gen * mg)
            n_s = Nr.sum()
            if n_s == 0:
                continue
            l1 = np.abs(Mr - Mg).sum(axis=0)
            den = Mr.sum(axis=0) + Mg.sum(axis=0)
            nd = np.where((den > 0) & (Nr > 0), l1 / np.where(den > 0, den, 1), 0.0)
            score = float(np.sum((Nr / n_s) * nd))
            acc += n_s * score
            tot += n_s
            if detail:
                rows.append({"dimension": dim, "level": level, "n_real": float(n_s), "wsmad_level": score})
        dims[dim] = acc / tot if tot > 0 else np.nan
    val = float(np.nanmean(list(dims.values())))
    return (val, dims, rows) if detail else (val, dims)


def _col_matrix(side, w):
    """M[a, r] = contacts aged a per respondent aged r (column-normalised by respondents in bin r)."""
    M, N = side.matrix(w)
    # side.matrix returns per-capita by row (respondent bin); WSMAD wants contact-age rows -> transpose
    return M.T, N


def headline(real, gen, w_real=None, w_gen=None):
    out = {}
    Mr, _ = real.matrix(w_real)
    Mg, _ = gen.matrix(w_gen)
    out["mae_total"] = float(np.mean(np.abs(Mr - Mg)))
    out["r0_ratio"] = spectral_ratio(Mr, Mg)
    for loc in LOCATIONS:
        a, _ = real.matrix(w_real, loc)
        b, _ = gen.matrix(w_gen, loc)
        out[f"mae_{loc.lower()}"] = float(np.mean(np.abs(a - b)))
    out["wsmad"], dims = wsmad(real, gen, w_real, w_gen)
    out.update({f"wsmad_{d}": v for d, v in dims.items()})
    vr, wr = real.volumes(w_real)
    vg, wg = gen.volumes(w_gen)
    out["volume_tvd"] = tvd(vr, wr, vg, wg)
    out["mean_vol_real"], var_r = _wmean_var(vr, wr)
    out["mean_vol_gen"], var_g = _wmean_var(vg, wg)
    out["varmean_real"] = var_r / max(out["mean_vol_real"], 1e-9)
    out["varmean_gen"] = var_g / max(out["mean_vol_gen"], 1e-9)
    return out, {"real": Mr, "gen": Mg}


def subgroup_table(real, gen):
    """RQ2: per dimension level, matrix and volume agreement."""
    _, _, rows = wsmad(real, gen, detail=True)
    out = []
    for r in rows:
        mr = (_levels(real, r["dimension"]) == r["level"]).astype(float)
        mg = (_levels(gen, r["dimension"]) == r["level"]).astype(float)
        a, _ = real.matrix(mr)
        b, _ = gen.matrix(mg)
        vr, wr = real.volumes(mr)
        vg, wg = gen.volumes(mg)
        out.append({**r, "n_gen": float(mg.sum()), "mae_total": float(np.mean(np.abs(a - b))),
                    "mean_vol_real": _wmean_var(vr, wr)[0], "mean_vol_gen": _wmean_var(vg, wg)[0]})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- C2ST / dependence (ported verbatim)
DEMO_FEATURES = ["age", "gender", "hh_size", "work_today", "school_today", "occupation", "education", "income", "region"]
C_FEATURES = ["c_setting", "c_location", "c_relationship", "c_age_gap", "c_age", "c_gender", "c_frequency", "c_phys", "c_distance"]
MARGINAL_FEATURES = ["c_location", "c_age", "c_gender", "c_frequency", "c_distance"]
NUM_COLS = ["age", "hh_size", "c_age", "part_volume"]


def joint_frame(side, sample_idx=0):
    c = side.contacts
    c = c[c["sample_idx"] == sample_idx]
    vol = c.groupby("part_id").size()
    j = c[["part_id", "setting", "location", "relationship", "age_gap", "age", "gender", "frequency", "phys", "distance"]]
    j = j.rename(columns={k: "c_" + k for k in j.columns if k != "part_id"})
    demo_cols = ["part_id"] + DEMO_FEATURES
    j = j.merge(side.resp[demo_cols], on="part_id", how="left")
    j["part_volume"] = j["part_id"].map(vol)
    return j


def cramers_v(x, y):
    conf = pd.crosstab(x, y)
    if conf.shape[0] < 2 or conf.shape[1] < 2:
        return 0.0
    chi2 = chi2_contingency(conf)[0]
    n = conf.sum().sum()
    if n <= 1:
        return 0.0
    phi2 = chi2 / n
    r, k = conf.shape
    phi2c = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rc, kc = r - ((r - 1) ** 2) / (n - 1), k - ((k - 1) ** 2) / (n - 1)
    den = min(kc - 1, rc - 1)
    return float(np.sqrt(phi2c / den)) if den > 0 else 0.0


def correlation_delta(gt, gen, cols=("age", "gender", "hh_size", "work_today", "school_today", *C_FEATURES)):
    cols = list(cols)

    def prep(df):
        d = df[cols].copy()
        for col in ("age", "c_age"):
            if col in d.columns:
                d[col] = (pd.to_numeric(d[col], errors="coerce").fillna(-5) // 10 * 10).astype(str)
        return d.astype(str)
    a, b = prep(gt), prep(gen)
    diffs = [abs(cramers_v(a[cols[i]], a[cols[j]]) - cramers_v(b[cols[i]], b[cols[j]]))
             for i in range(len(cols)) for j in range(i + 1, len(cols))]
    return float(np.mean(diffs))


def c2st(gt, gen, features):
    import xgboost as xgb
    g, s = gt[features + ["part_id"]].copy(), gen[features + ["part_id"]].copy()
    g["y"], s["y"] = 0, 1
    comb = pd.concat([g, s], ignore_index=True)
    groups = comb["part_id"].astype(str)
    X, y = comb[features].copy(), comb["y"].values
    num = [c for c in NUM_COLS if c in features]
    cat = [c for c in features if c not in num]
    for c in num:
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(-1.0)
    if cat:
        X[cat] = X[cat].astype(str).apply(lambda s_: s_.str.strip().str.lower())
        X[cat] = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit_transform(X[cat])
    oof, imp = np.zeros(len(comb)), np.zeros(len(features))
    for tr, te in StratifiedGroupKFold(n_splits=5).split(X, y, groups):
        clf = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, subsample=0.8,
                                colsample_bytree=0.8, eval_metric="auc", random_state=42)
        clf.fit(X.iloc[tr], y[tr])
        oof[te] = clf.predict_proba(X.iloc[te])[:, 1]
        imp += clf.feature_importances_ / 5.0
    top = np.argsort(imp)[::-1][:5]
    return float(roc_auc_score(y, oof)), " | ".join(f"{features[i]} ({imp[i] * 100:.1f}%)" for i in top)


def c2st_suite(real, gen, sample_idx=0):
    gj, nj = joint_frame(real, 0), joint_frame(gen, sample_idx)
    if len(gj) <= 20 or len(nj) <= 20:
        return {"c2st_marginal": np.nan, "c2st_joint": np.nan, "corr_delta": np.nan, "c2st_drivers": ""}
    marg, _ = c2st(gj, nj, MARGINAL_FEATURES)
    joint, drivers = c2st(gj, nj, DEMO_FEATURES + C_FEATURES + ["part_volume"])
    return {"c2st_marginal": marg, "c2st_joint": joint, "corr_delta": correlation_delta(gj, nj), "c2st_drivers": drivers}


# ----------------------------------------------------------------------------- memorisation
def diary_signatures(side, min_contacts=3):
    c = side.contacts
    t = pd.Series(list(map(tuple, c[SIG_FIELDS].astype(str).values)), index=c.index)
    g = t.groupby([c["ri"], c["sample_idx"]])
    sig = g.apply(lambda s: tuple(sorted(s)))
    n = g.size()
    return sig[n >= min_contacts]


def copy_rate(gen, train_side, min_contacts=3):
    train_sigs = set(diary_signatures(train_side, min_contacts).values)
    s = diary_signatures(gen, min_contacts)
    return float(np.mean([x in train_sigs for x in s.values]) * 100) if len(s) else np.nan
