"""Does it matter that 1,236 people answered both waves? Folds by questionnaire (cv: a test person's other diary can be in
training) vs folds by person (pcv: never). 100% of the training pool, errors within each fold, averaged over 5 folds.

Two things change with the folds: what the generators saw, and the test sets (a person-level test fold holds both diaries
of a person, so its real matrix is a little noisier). Two rows separate them, on the person-level test folds:
  llm_seen   the diaries of the cv models, regrouped into the pcv test folds: same test sets, but the model may have seen
             the person's other diary. llm - llm_seen is the effect of never having seen the person.
  floor      a perfect generator: one LLM diary per questionnaire taken as real, the other nine as generated.
Intervals: bootstrap over persons within each fold, the same draws for every generator (B = 1000).
Writes results/person_split.csv. Needs the raw participant file with panel_id (see common.py)."""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from common import OUT, PANEL_CSV, ROOT, metrics as saved, runs, samples
from contactgen import config, metrics
from contactgen.pipeline import Ctx

M = ["wsmad", "mae_total", "r0_ratio", "mean_vol_gen", "mean_vol_real"]
KINDS, B, FLOOR_DRAWS = ("llm", "hotdeck", "cellmean"), 1000, 3


class Fast:
    """metrics.headline for M only, for respondent weights shared by the real and the generated side (checked against it)."""
    def __init__(self, st):
        self.n = len(st)
        self.p = st["p_bin"].values.astype(int)                 # ages are complete
        g, self.dim = [], []
        for d in metrics.WSMAD_DIMENSIONS:
            lv = st[d].astype(str).values
            for l in np.unique(lv):
                if l.lower() not in ("nan", "none"):
                    g.append(lv == l); self.dim.append(d)
        self.mask = np.array([np.ones(self.n, bool)] + g)       # row 0 = everybody
        self.cell = [(np.flatnonzero(m), self.p[m]) for m in self.mask]

    def table(self, side):
        """Contacts per respondent and contact age bin, averaged over the respondent's diaries; last column = all contacts."""
        X = np.zeros((self.n, 17)); c = side.contacts
        b = c["c_bin"].values; b = np.where(np.isnan(b), 15, b).astype(int)
        np.add.at(X, (c["ri"].values, b), 1 / side.K[c["ri"].values])
        X[:, 16] = X[:, :16].sum(1)
        return X

    def __call__(self, R, G, w):
        s, nn = {}, {}
        for j, (ix, p) in enumerate(self.cell):
            ww = w[ix]; N = np.bincount(p, weights=ww, minlength=15)
            Q = np.zeros((2, 15, 15))
            for k, X in enumerate((R, G)):
                for a in range(15):
                    if N[a] > 0:
                        sel = p == a
                        Q[k, a] = ww[sel] @ X[ix[sel], :15] / N[a]
            if j == 0:
                mae = np.abs(Q[0] - Q[1]).mean(); r0 = metrics.spectral_ratio(Q[0], Q[1]); continue
            tot = N.sum()
            if tot < 5:
                continue
            den = Q.sum(axis=(0, 2)); l1 = np.abs(Q[0] - Q[1]).sum(axis=1)
            sc = float(np.sum(N / tot * np.where((den > 0) & (N > 0), l1 / np.where(den > 0, den, 1), 0)))
            d = self.dim[j - 1]; s[d] = s.get(d, 0) + tot * sc; nn[d] = nn.get(d, 0) + tot
        return [np.mean([s[d] / nn[d] for d in s]), mae, r0, w @ G[:, 16] / w.sum(), w @ R[:, 16] / w.sum()]


def fold(job):
    split, k = job
    cfg = config.load(os.path.join(ROOT, "configs/exp08/pcv/exp08_pcv0_hotdeck2_p100.yaml"))
    ctx = Ctx(cfg, None)
    ids = ctx.ordered(ctx.splits[split][str(k)]["test"])
    parsed, recs = ctx.real_parsed(ids)
    st = metrics.strata(ctx.demos_frame(recs))
    real = metrics.Side(st, parsed)
    name = {g: runs(g, 100, split)[k] for g in KINDS}
    P = {g: samples(r) for g, r in name.items()}
    if split == "pcv":
        P["llm_seen"] = pd.concat([samples(r) for r in runs("llm", 100, "cv")], ignore_index=True)
    for p in P.values():
        p["part_id"] = p["part_id"].astype(str)
    G = {g: metrics.Side(st, p) for g, p in P.items()}
    pt = {g: metrics.headline(real, s)[0] for g, s in G.items()}
    for g, r in name.items():                                   # same numbers as the pipeline's own evaluation
        assert abs(pt[g]["wsmad"] - saved(r, "test")[0]["wsmad"]) < 1e-9, (r, pt[g]["wsmad"])
    llm = P["llm"][P["llm"]["part_id"].isin(set(ids))]
    fl = [metrics.headline(metrics.Side(st, llm[llm["sample_idx"] == j]), metrics.Side(st, llm[llm["sample_idx"] != j]))[0]
          for j in sorted(llm["sample_idx"].unique())[:FLOOR_DRAWS]]
    panel = pd.read_csv(PANEL_CSV, usecols=["part_id", "panel_id"], dtype=str).dropna().drop_duplicates("part_id").set_index("part_id")["panel_id"]
    q = st["part_id"].astype(str)
    who = q.map(panel); who = who.where(who.notna(), "q" + q)
    code, uniq = pd.factorize(who)
    rng = np.random.default_rng(1000 + k)
    fast = Fast(st); XR, X = fast.table(real), {g: fast.table(s) for g, s in G.items()}
    boot = {g: [] for g in G}
    for b in range(B):
        w = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)))[code].astype(float)
        for g, s in G.items():
            boot[g].append(fast(XR, X[g], w))
            if b == 0:
                h = metrics.headline(real, s, w, w)[0]
                assert np.allclose(boot[g][0], [h[m] for m in M], atol=1e-9), (split, k, g, boot[g][0], [h[m] for m in M])
    return split, {"pt": {g: [pt[g][m] for m in M] for g in G}, "boot": {g: np.array(b) for g, b in boot.items()},
                   "floor": np.mean([[f[m] for m in M] for f in fl], axis=0), "n": len(ids), "both": int(q.shape[0] - len(uniq))}


def main():
    with ProcessPoolExecutor(min(10, max(1, (os.cpu_count() or 2) - 2))) as ex:
        res = list(ex.map(fold, [(s, k) for s in ("cv", "pcv") for k in range(5)]))
    rows = []
    for split in ("cv", "pcv"):
        F = [r for s, r in res if s == split]
        print(split, "questionnaires per test fold", [f["n"] for f in F], "of which second diary of a person", [f["both"] for f in F])
        kinds = list(F[0]["pt"])
        for i, m in enumerate(M[:-1]):
            row = {"split": {"cv": "questionnaire", "pcv": "person"}[split], "metric": m,
                   "real": np.mean([f["pt"]["llm"][-1] for f in F]) if m == "mean_vol_gen" else np.nan}
            row.update({g: np.mean([f["pt"][g][i] for f in F]) for g in kinds})
            row["floor"] = np.mean([f["floor"][i] for f in F]) if m in ("wsmad", "mae_total") else np.nan
            for g in kinds[1:]:
                d = row["llm"] - row[g]
                se = np.sqrt(sum((f["boot"]["llm"][:, i] - f["boot"][g][:, i]).std(ddof=1) ** 2 for f in F)) / 5
                row.update({f"llm_minus_{g}": d, f"llm_minus_{g}_lo": d - 1.96 * se, f"llm_minus_{g}_hi": d + 1.96 * se})
            rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, "person_split.csv"), index=False)
    print(t.round(4).T.to_string())


if __name__ == "__main__":
    main()
