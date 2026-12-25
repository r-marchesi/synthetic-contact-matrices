"""RQ2: performance by population group over the 5 cross-fitting folds (4,979 questionnaires), per training size and
generator. Errors are computed WITHIN each fold (generated vs the real diaries of that fold only) and then summed over
folds: pooling the folds first would compare the donor-based baselines with their own donors, because fold k's donors are the
other folds' test respondents (--pooled reproduces that flawed version). Writes results/rq2_groups{,_pooled}.csv, rq2_heterogeneity.csv.

Per group g and generator:
  ratio     mean contacts generated / real
  err       matrix error: share of the group's contacts in the wrong age cell = sum|G - R| / sum R  (15x15 cells)
  floor     the same for a perfect generator (pseudo-real = LLM diary j, generated = the other 9; mean over j)
  excess    err - floor
CIs: respondent bootstrap, B = 1000 (the same resamples for every generator, so differences are paired)."""
import os, sys
import numpy as np, pandas as pd
from common import OUT, ROOT as R, SIZES, runs, samples
from contactgen import config, metrics  # noqa: E402
from contactgen.pipeline import Ctx  # noqa: E402
NB, B = 15, 1000

cfg = config.load(os.path.join(R, "configs/exp08/hotdeck2/exp08_rq1_hotdeck2_p100.yaml"))
ctx = Ctx(cfg, os.path.join(R, "runs", cfg["name"]))
ids = [str(x) for x in ctx.resp["part_id"]]
parsed, recs = ctx.real_parsed(ids)
st = metrics.strata(ctx.demos_frame(recs))
real = metrics.Side(st, parsed)
pos = pd.Series(np.arange(real.n), index=st["part_id"].values)
n = real.n
POOLED = "--pooled" in sys.argv
fold = np.full(n, -1)
for k, f in ctx.splits["cv"].items():
    fold[pos.loc[[str(x) for x in f["test"]]].values] = int(k)
assert (fold >= 0).all(), "respondents without a fold"
key = np.zeros(n, int) if POOLED else fold


def cells(par, by_sample=False):
    """Per-respondent contact counts in (contact-age bin) plus unknown age -> n x (NB+1), averaged over diaries."""
    p = par.copy(); p["part_id"] = p["part_id"].astype(str)
    if "sample_idx" not in p:
        p["sample_idx"] = 0
    p = p[p["part_id"].isin(pos.index)]
    ri = pos.loc[p["part_id"]].values
    d = pd.DataFrame({"r": ri, "k": p["sample_idx"].values}).drop_duplicates()
    K = np.bincount(d["r"], minlength=n).astype(float)
    ok = ((p["valid_syntax"] == True) & (p["is_zero_contact"] == False)).values  # noqa: E712
    b = metrics.age_bin(p["age"]); b = np.where(np.isnan(b), NB, b).astype(int)
    if by_sample:
        X = np.zeros((int(p["sample_idx"].max()) + 1, n, NB + 1), np.float32)
        np.add.at(X, (p["sample_idx"].values[ok].astype(int), ri[ok], b[ok]), 1)
        return X, K
    X = np.zeros((n, NB + 1)); np.add.at(X, (ri[ok], b[ok]), 1)
    return X / np.maximum(K, 1)[:, None], K


def folds(kind, s):
    return pd.concat([samples(r) for r in runs(kind, s)], ignore_index=True)


Xr, _ = cells(parsed)
pbin = st["p_bin"].values.astype(int)
gens, samp = {}, None
for s in SIZES:
    for kind in ("llm", "hotdeck", "cellmean"):
        par = folds(kind, s)
        X, K = cells(par)
        assert (K > 0).all(), (kind, s, int((K == 0).sum()))
        gens[kind, s] = X
        if (kind, s) == ("llm", 100):
            samp, _ = cells(par, by_sample=True)
rng = np.random.default_rng(1)
W = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), size=B)]).astype(np.float32)   # row 0 = point estimate
A = np.eye(NB, dtype=np.float32)[pbin]                                                          # respondent age one-hot


def err(D, vol, m):
    """D: n x (NB+1) differences; weights W restricted to group m -> error share for each bootstrap row."""
    Wm = W[:, m]
    tot = np.zeros(len(W))
    cell = key[m] * NB + pbin[m]
    for a in np.unique(cell):
        sel = cell == a
        tot += np.abs(Wm[:, sel] @ D[m][sel].astype(np.float32)).sum(1)
    return tot / (Wm @ vol[m].astype(np.float32))


groups = [("All", "All", np.ones(n, bool))]
for dim in metrics.WSMAD_DIMENSIONS:
    v = st[dim].astype(str).values
    for lv in sorted(set(v)):
        if lv.lower() not in ("nan", "none") and (v == lv).sum() >= 30:
            groups.append((dim, lv, v == lv))
vr = Xr.sum(1)
KS = samp.shape[0]
tot_s = samp.sum(0)
rows, boot = [], {}
for dim, lv, m in groups:
    fl = np.mean([np.abs(np.stack([(samp[j] - (tot_s - samp[j]) / (KS - 1))[m & (key * NB + pbin == a)].sum(0) for a in range(5 * NB)])).sum()
                  / samp[j][m].sum() for j in range(KS)])
    e = {k: err(X - Xr, vr, m) for k, X in gens.items()}
    rt = {k: (W[:, m] @ X[m].sum(1)) / (W[:, m] @ vr[m]) for k, X in gens.items()}
    for (kind, s) in gens:
        x, y = e[kind, s], rt[kind, s]
        dx = e["llm", s] - e["hotdeck", s]
        rows.append({"dimension": dim, "level": lv, "n": int(m.sum()), "generator": kind, "size": s, "mean_real": vr[m].mean(),
                     "mean_gen": gens[kind, s][m].sum(1).mean(), "ratio": y[0], "ratio_lo": np.percentile(y[1:], 2.5),
                     "ratio_hi": np.percentile(y[1:], 97.5), "err": x[0], "err_se": x[1:].std(ddof=1), "floor": fl, "excess": x[0] - fl,
                     "llm_minus_hotdeck": dx[0], "dlo": dx[0] - 1.96 * dx[1:].std(ddof=1), "dhi": dx[0] + 1.96 * dx[1:].std(ddof=1)})
        boot[dim, lv, kind, s] = np.log(y)
df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "rq2_groups_pooled.csv" if POOLED else "rq2_groups.csv"), index=False)

# do the groups of one dimension differ in volume bias? Wald test on the log ratios (joint bootstrap covariance)
from scipy.stats import chi2  # noqa: E402
het = []
for dim in metrics.WSMAD_DIMENSIONS:
    lv = [g[1] for g in groups if g[0] == dim]
    for kind, s in gens:
        L = np.stack([boot[dim, l, kind, s] for l in lv], 1)
        C = np.hstack([np.ones((len(lv) - 1, 1)), -np.eye(len(lv) - 1)])
        d, V = C @ L[0], np.cov((L[1:] @ C.T).T).reshape(len(lv) - 1, -1)
        q = float(d @ np.linalg.solve(V, d))
        het.append({"dimension": dim, "generator": kind, "size": s, "chi2": q, "df": len(lv) - 1, "p": chi2.sf(q, len(lv) - 1),
                    "min_ratio": np.exp(L[0].min()), "max_ratio": np.exp(L[0].max())})
pd.DataFrame(het).to_csv(os.path.join(OUT, "rq2_heterogeneity.csv"), index=False)
print("groups", len(groups), "rows", len(df))
