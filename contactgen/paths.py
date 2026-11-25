"""Filesystem layout. Everything is relative to the project root, which defaults to the repo checkout
(parent of this package) and can be overridden with $CONTACTGEN_ROOT."""
import os

ROOT = os.environ.get("CONTACTGEN_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

RAW_DIR = os.path.join(ROOT, "data", "data_mixit_postpandemic_contacts")
CLEAN_DIR = os.path.join(ROOT, "data", "clean")          # built by `contactgen build-data`
RESPONDENTS_CSV = os.path.join(CLEAN_DIR, "respondents.csv")
CONTACTS_CSV = os.path.join(CLEAN_DIR, "contacts.csv")
SPLITS_JSON = os.path.join(CLEAN_DIR, "splits.json")
SYNTHPOP_DIR = os.path.join(CLEAN_DIR, "synthpop")

LEGACY_SPLITS_DIR = os.path.join(ROOT, "data", "splits")  # exp 02-07 splits (val_ids = our test set)
RUNS_DIR = os.path.join(ROOT, "runs")
CONFIGS_DIR = os.path.join(ROOT, "configs")
HF_HOME = os.environ.get("HF_HOME", os.path.join(ROOT, "hf_cache"))
CONTAINER_IMAGE = os.path.join(ROOT, "image.sqsh")


def run_dir(name):
    return os.path.join(RUNS_DIR, name)
