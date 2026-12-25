"""Figures for the four research questions, from the tables in results/ (run the rq scripts first).
fig_rq1.png  error by training size          fig_rq2.png  error and contact numbers by population group (100% data)
fig_rq3.png  error on the 70+ by their share in training          fig_rq4.png  Gemma-2-27B vs 9B"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUT
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlesize": 9.5, "axes.titlecolor": INK, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "savefig.facecolor": "#fcfcfb", "axes.spines.top": False, "axes.spines.right": False})
ST = {"llm": ("#eb6834", "o", "LLM (Gemma-2-9B)"), "hotdeck": ("#1baf7a", "s", "Hot-deck"), "cellmean": ("#4a3aa7", "^", "Cell mean"),
      "llm27b": ("#b0276f", "D", "LLM (Gemma-2-27B)")}


def rd(n):
    return pd.read_csv(os.path.join(OUT, n))


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)


def lines(ax, x, t, cols):
    for col, key in cols:
        c, mk, lab = ST[key]
        ax.plot(x, t[col], "-", marker=mk, ms=5, lw=2, color=c, label=lab)


def diffs(ax, x, t, cols, base, ylab):
    for i, (col, key) in enumerate(cols):
        c, mk, lab = ST[key]
        ax.errorbar(x + (i - (len(cols) - 1) / 2) * 0.16, t[f"d_{col}"], yerr=[t[f"d_{col}"] - t[f"d_{col}_lo"], t[f"d_{col}_hi"] - t[f"d_{col}"]],
                    fmt=mk, ms=5, lw=1.4, color=c, label=f"{base} minus {lab}")
    ax.axhline(0, color=INK2, lw=0.8); ax.set_ylabel(ylab)


def sizes(ax, t):
    ax.set_xticks(range(len(t))); ax.set_xticklabels([f"{s}%" for s in t["size"]]); ax.set_xlabel("share of the training data used")


def save(fig, n):
    fig.savefig(os.path.join(OUT, n), dpi=180); plt.close(fig)


# RQ1
a = rd("rq1_table.csv"); a = a[a.metric == "wsmad"]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3), layout="constrained")
for ax, pop, ttl in ((axs[0], "test", "Held-out respondents"), (axs[1], "synth", "Synthetic population")):
    t = a[a.population == pop].sort_values("size"); lines(ax, np.arange(5), t, [("llm", "llm"), ("hotdeck", "hotdeck"), ("cellmean", "cellmean")])
    sizes(ax, t); ax.set_ylim(0, 0.31); ax.set_ylabel("error averaged over groups (WSMAD)"); ax.set_title(ttl); grid(ax)
axs[0].legend(frameon=False, fontsize=7.5, loc="lower left")
t = a[a.population == "test"].sort_values("size"); diffs(axs[2], np.arange(5), t, [("hotdeck", "hotdeck"), ("cellmean", "cellmean")], "LLM", "difference in WSMAD (95% CI)")
sizes(axs[2], t); axs[2].set_title("Held-out: LLM minus baseline"); grid(axs[2]); axs[2].legend(frameon=False, fontsize=7.5, loc="lower right")
save(fig, "fig_rq1.png")

# RQ2
g = rd("rq2_groups.csv"); g = g[(g["size"] == 100) & (g.dimension != "All")]
NAME = {"Age_Bracket": "Age", "Gender": "Gender", "Education": "Education", "Occupation": "Occupation", "HH_Size_Bracket": "Household size",
        "Income": "Income class", "Region_NUTS1": "Region", "Work_Today": "Work", "School_Today": "School"}
rows, ticks, labs, y = [], [], [], 0.0
for dim in [d for d in NAME if d in set(g.dimension)]:
    for lv in g[(g.dimension == dim) & (g.generator == "llm")].level:
        rows.append((dim, lv, y)); ticks.append(y); labs.append(f"{NAME[dim]}: {lv}"); y -= 1
    y -= 0.6
fig, axs = plt.subplots(1, 2, figsize=(10.5, 9.2), sharey=True, layout="constrained")
for kind in ("hotdeck", "cellmean", "llm"):
    c, mk, lab = ST[kind]; s = g[g.generator == kind].set_index(["dimension", "level"])
    yy = np.array([r[2] for r in rows]); k = [(r[0], r[1]) for r in rows]
    axs[0].plot(100 * s.loc[k, "err"].values, yy, mk, ms=5, color=c, label=lab, mec="#fcfcfb", mew=0.6)
    if kind == "llm":
        axs[0].plot(100 * s.loc[k, "floor"].values, yy, "|", ms=10, mew=1.6, color=INK, label="Perfect generator")
        v = s.loc[k]; ch = 100 * (v.ratio.values - 1)
        axs[1].errorbar(ch, yy, xerr=[ch - 100 * (v.ratio_lo.values - 1), 100 * (v.ratio_hi.values - 1) - ch], fmt=mk, ms=4.5, lw=1.2, color=c, label=lab)
    else:
        axs[1].plot(100 * (s.loc[k, "ratio"].values - 1), yy, mk, ms=4, color=c, label=lab, mec="#fcfcfb", mew=0.5)
axs[0].set_yticks(ticks); axs[0].set_yticklabels(labs, fontsize=7); axs[0].set_xlim(0, None)
axs[0].set_xlabel("contacts in the wrong age cell (% of the group's contacts)"); axs[0].set_title("Age-mixing error")
axs[1].axvline(0, color=INK2, lw=0.8); axs[1].set_xlabel("contacts per person, difference from real (%; LLM with 95% CI)"); axs[1].set_title("Contact numbers")
for ax in axs:
    grid(ax, "x"); ax.set_ylim(y + 0.8, 1)
fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=8.5)
save(fig, "fig_rq2.png")

# RQ3
r3 = rd("rq3_table.csv"); w = r3[r3.metric == "wsmad"].sort_values("share_pct"); v = r3[r3.metric == "mean_vol_gen"].sort_values("share_pct")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained"); x = np.arange(5)
for ax, t, yl, ttl in ((axs[0], w, "WSMAD, respondents aged 70+", "Error"), (axs[1], v, "contacts per person, aged 70+", "Contact numbers")):
    lines(ax, x, t, [("llm", "llm"), ("hotdeck", "hotdeck"), ("cellmean", "cellmean")])
    ax.errorbar(x, t.llm, yerr=t.llm_seed_sd, fmt="none", ecolor=ST["llm"][0], lw=1.4)
    ax.set_xticks(x); ax.set_xticklabels([f"{p}%" for p in t.share_pct]); ax.set_xlabel("share of the 70+ respondents kept in training")
    ax.set_ylabel(yl); ax.set_title(ttl); grid(ax); ax.set_ylim(0, None)
axs[1].axhline(v.real.iloc[0], color=INK, lw=1.2, ls="--", label="Real")
axs[1].legend(frameon=False, fontsize=7.5, loc="lower right")
save(fig, "fig_rq3.png")

# RQ4
q = rd("rq4_table.csv"); q = q[(q.metric == "wsmad") & (q.population == "test")].sort_values("size")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
lines(axs[0], np.arange(len(q)), q, [("llm9b", "llm"), ("llm27b", "llm27b"), ("hotdeck", "hotdeck")]); sizes(axs[0], q)
axs[0].set_ylim(0, 0.34); axs[0].set_ylabel("error averaged over groups (WSMAD)"); axs[0].set_title("Held-out respondents, one fold"); axs[0].legend(frameon=False, fontsize=7.5, loc="lower left")
d = q.d_llm9b; axs[1].errorbar(np.arange(len(q)), d, yerr=[d - q.d_llm9b_lo, q.d_llm9b_hi - d], fmt="D", ms=5, lw=1.4, color=ST["llm27b"][0])
axs[1].axhline(0, color=INK2, lw=0.8); axs[1].set_ylabel("difference in WSMAD (95% CI)"); sizes(axs[1], q)
axs[1].set_title("27B minus 9B"); axs[1].set_ylim(-0.03, 0.03)
for ax in axs:
    grid(ax)
save(fig, "fig_rq4.png")
print("figures written to", OUT)
