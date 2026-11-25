"""YAML run configs with single inheritance (`inherit: relative/path.yaml`, deep-merged).
A run's name is its config file stem unless `name:` is set; outputs go to runs/<name>/."""
import copy
import os

import yaml

from . import paths


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if v is None and k in out and isinstance(out[k], dict):   # `key: null` removes an inherited block
            out.pop(k)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_raw(path):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    own_name = cfg.pop("name", None)
    if parent:
        cfg = _merge(_load_raw(os.path.join(os.path.dirname(path), parent))[0], cfg)
    return cfg, own_name


def load(path):
    path = os.path.abspath(path)
    cfg, own_name = _load_raw(path)
    cfg["name"] = own_name or os.path.splitext(os.path.basename(path))[0]   # names are never inherited
    cfg["_source"] = os.path.relpath(path, paths.ROOT)
    return cfg


def resolve_run(path_or_name):
    """Accept a config path or a run directory / name with a saved config.yaml."""
    if os.path.isfile(path_or_name):
        cfg = load(path_or_name)
    else:
        rd = path_or_name if os.path.isdir(path_or_name) else paths.run_dir(path_or_name)
        with open(os.path.join(rd, "config.yaml")) as f:
            cfg = yaml.safe_load(f)
    run = paths.run_dir(cfg["name"])
    return cfg, run


def save(cfg, run):
    os.makedirs(run, exist_ok=True)
    p = os.path.join(run, "config.yaml")
    if os.path.exists(p):
        with open(p) as f:
            old = yaml.safe_load(f)
        strip = lambda c: {k: v for k, v in c.items() if k != "_source"}  # noqa: E731
        if strip(old) != strip(cfg):
            raise RuntimeError(f"{p} exists with a different config; use a new run name or delete the run dir")
    with open(p, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
