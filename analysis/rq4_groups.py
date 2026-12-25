"""RQ4 by population group: Gemma 27B vs 9B (and hot-deck) on the fold 0 test respondents, for the sizes that exist.
err = sum|G - R| / sum R over 15x15 age cells within the group; floor = the same for a perfect generator (one 9B diary
taken as real, the other nine as generated). Respondent bootstrap B = 1000, same resamples for every generator.
Writes results/rq4_groups.csv"""
import os
import numpy as np, pandas as pd
from common import OUT, ROOT as R, fold0, samples, find
from contactgen import config, metrics  # noqa: E402
from contactgen.pipeline import Ctx  # noqa: E402
NB, B = 15, 1000


def runs(s):
    return {"27b": f"exp08_rq4_gemma27b_p{s}", "9b": fold0("llm", s), "hotdeck": fold0("hotdeck", s)}


SIZES = [s for s in (10, 30, 50, 80, 100) if find(runs(s)["27b"], "samples", "test.parquet")]
P = {(k, s): samples(r) for s in SIZES for k, r in runs(s).items()}
for p in P.values():
    p["part_id"] = p["part_id"].astype(str)
idset = {k: frozenset(p["part_id"]) for k, p in P.items()}
assert len(set(idset.values())) == 1, {k: len(v) for k, v in idset.items()}
cfg = config.load(os.path.join(R, "configs/exp08/hotdeck2/exp08_rq1_hotdeck2_p100.yaml"))
ctx = Ctx(cfg, os.path.join(R, "runs", cfg["name"]))
parsed, recs = ctx.real_parsed(sorted(next(iter(idset.values()))))
st = metrics.strata(ctx.demos_frame(recs))
real = metrics.Side(st, parsed); n = real.n
pos = pd.Series(np.arange(n), index=st["part_id"].astype(str).values)


def cells(p, by_sample=False):
    p = p.copy(); p["part_id"] = p["part_id"].astype(str)
    if "sample_idx" not in p:
        p["sample_idx"] = 0
    ri, j = pos.loc[p["part_id"]].values, p["sample_idx"].values.astype(int)
    K = np.bincount(pd.DataFrame({"r": ri, "k": j}).drop_duplicates()["r"], minlength=n)
    assert (K > 0).all()
    ok = ((p["valid_syntax"] == True) & (p["is_zero_contact"] == False)).values  # noqa: E712
    b = metrics.age_bin(p["age"]); b = np.where(np.isnan(b), NB, b).astype(int)
    X = np.zeros((j.max() + 1, n, NB + 1)); np.add.at(X, (j[ok], ri[ok], b[ok]), 1)
    return X if by_sample else X.sum(0) / K[:, None]


Xr = cells(parsed); vr = Xr.sum(1); pbin = st["p_bin"].values.astype(int)
gens = {k: cells(p) for k, p in P.items()}
samp = cells(P["9b", SIZES[-1]], True); KS = len(samp); tot = samp.sum(0)
W = np.vstack([np.ones(n), np.random.default_rng(1).multinomial(n, np.full(n, 1 / n), size=B)])


def err(D, m):
    t = sum(np.abs(W[:, m & (pbin == a)] @ D[m & (pbin == a)]).sum(1) for a in np.unique(pbin[m]))
    return t / (W[:, m] @ vr[m])


groups = [("All", "All", np.ones(n, bool))]
for dim in metrics.WSMAD_DIMENSIONS:
    v = st[dim].astype(str).values
    groups += [(dim, l, v == l) for l in sorted(set(v)) if l.lower() not in ("nan", "none") and (v == l).sum() >= 30]
rows = []
for dim, lv, m in groups:
    fl = np.mean([sum(np.abs((samp[j] - (tot - samp[j]) / (KS - 1))[m & (pbin == a)].sum(0)).sum() for a in np.unique(pbin[m]))
                  / samp[j][m].sum() for j in range(KS)])
    e = {k: err(X - Xr, m) for k, X in gens.items()}
    for s in SIZES:
        r = {"dimension": dim, "level": lv, "n": int(m.sum()), "size": s, "floor": fl}
        r.update({f"err_{k}": e[k, s][0] for k in ("27b", "9b", "hotdeck")})
        r.update({f"ratio_{k}": gens[k, s][m].sum() / vr[m].sum() for k in ("27b", "9b", "hotdeck")})
        for k in ("9b", "hotdeck"):
            d = e["27b", s] - e[k, s]; se = d[1:].std(ddof=1)
            r.update({f"d_{k}": d[0], f"d_{k}_lo": d[0] - 1.96 * se, f"d_{k}_hi": d[0] + 1.96 * se})
        rows.append(r)
t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, "rq4_groups.csv"), index=False)
print("respondents", n, "groups", len(groups) - 1)
print(t[t.dimension == "All"].round(3).to_string(index=False))
g = t[t.dimension != "All"]
for s, x in g.groupby("size"):
    print(f"size {s}: 27B better than 9B in {(x.d_9b < 0).sum()}/{len(x)}; significant better {(x.d_9b_hi < 0).sum()}, worse {(x.d_9b_lo > 0).sum()}; "
          f"mean diff {x.d_9b.mean():+.4f}; vs hot-deck better {(x.d_hotdeck < 0).sum()}, significant better {(x.d_hotdeck_hi < 0).sum()}, worse {(x.d_hotdeck_lo > 0).sum()}")
print("\nsignificant 27B vs 9B"); print(g[(g.d_9b_hi < 0) | (g.d_9b_lo > 0)].drop(columns=[c for c in g if "hotdeck" in c]).round(3).to_string(index=False))
