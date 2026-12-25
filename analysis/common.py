"""Shared paths for the analysis scripts.

CONTACTGEN_ROOT       repository root holding data/clean (default: the parent of this folder)
CONTACTGEN_RUN_DIRS   folders with finished runs, separated by os.pathsep (default: <root>/runs); first match wins
Tables and figures go to analysis/results.
"""
import json, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.setdefault("CONTACTGEN_ROOT", os.path.dirname(HERE))
sys.path.insert(0, ROOT)
RUN_DIRS = [d for d in os.environ.get("CONTACTGEN_RUN_DIRS", "").split(os.pathsep) if d] or [os.path.join(ROOT, "runs")]
INPUTS = os.path.join(HERE, "inputs")
OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
PANEL_CSV = os.environ.get("MIXIT_PARTICIPANT_EXTRA",
                           os.path.join(ROOT, "data", "data_mixit_postpandemic_contacts", "MixIT_it_participant_extra.csv"))
SIZES = (10, 30, 50, 80, 100)


def find(run, *parts):
    """Path of a file of a run, or None."""
    for d in RUN_DIRS:
        p = os.path.join(d, run, *parts)
        if os.path.exists(p):
            return p


def metrics(run, pop):
    """(point estimates, bootstrap replicates) of an evaluated run, or None."""
    a, b = find(run, "metrics", f"{pop}.json"), find(run, "metrics", f"{pop}_boot.csv")
    if a and b:
        with open(a) as f:
            return json.load(f), pd.read_csv(b)


def samples(run, pop="test"):
    p = find(run, "samples", f"{pop}.parquet")
    if p is None:
        raise FileNotFoundError(f"{run}/samples/{pop}.parquet in {RUN_DIRS}")
    return pd.read_parquet(p)


def fold0(kind, size):
    """Run names of fold 0, which predate the cross-fitting naming."""
    return {"llm": "exp08_hp_p100_cos3" if size == 100 else f"exp08_rq1b_llm_p{size}_ep{5 if size == 10 else 3}",
            "cellmean": f"exp08_rq1_cellmean_p{size}", "hotdeck": f"exp08_rq1_hotdeck2_p{size}"}[kind]


def runs(kind, size, split="cv"):
    """The five runs of a generator: split "cv" = folds by questionnaire, "pcv" = folds by person (100% only)."""
    name = {"hotdeck": "hotdeck2"}.get(kind, kind)
    if split == "pcv":
        return [f"exp08_pcv{k}_{name}_p{size}" for k in range(5)]
    return [fold0(kind, size)] + [f"exp08_cv{k}_{name}_p{size}" for k in (1, 2, 3, 4)]
