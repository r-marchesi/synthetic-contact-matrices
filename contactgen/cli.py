"""python -m contactgen <command> ...

  build-data [--overwrite-splits]            clean tables, frozen splits, synthetic population
  build-crossfit [--overwrite]               cross-fitting folds (crossfit.json) + per-fold synthetic populations
  train     CONFIG                           LoRA fine-tune with dev-NLL early stopping
  calibrate CONFIG                           dev-set temperature scaling per checkpoint -> calibration.json
  devsweep  CONFIG                           dev-set generation from every checkpoint -> selection_devgen.json
  sample    CONFIG [--populations a,b]       generate (LLM) or draw (hot-deck) diaries
  evaluate  CONFIG [--populations a,b]       metrics + bootstrap CIs + RQ2 subgroup tables
  run       CONFIG --stages a,b,c            the given stages in order, each in a fresh process (one Slurm job)
  compare   RUN_A RUN_B [--population test]  paired bootstrap difference
  summary   [RUN...]                         one table of metrics across runs

  Cluster (login node). contactgen never holds more than 3 jobs in Slurm; the rest waits in a local queue:
  submit    CONFIG [CONFIG...] [--stages train,sample,evaluate] [--after RUN,...] [--gres gpu:h200:1]
                                             = queue add: one Slurm job per run, submitted when a slot frees
  queue     status | cancel ID|all | retry ID | daemon
"""
import argparse
import glob
import json
import os
import subprocess
import sys

from . import config, paths

STAGES = ("train", "calibrate", "devsweep", "sample", "evaluate")
LOGIN_NODE_CMDS = ("submit", "queue")       # no pandas/torch on the login node


def main(argv=None):
    ap = argparse.ArgumentParser(prog="contactgen", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-data"); b.add_argument("--overwrite-splits", action="store_true")
    b.add_argument("--synth-n", type=int, default=4980); b.add_argument("--synth-seed", type=int, default=0)
    x = sub.add_parser("build-crossfit"); x.add_argument("--overwrite", action="store_true")
    x = sub.add_parser("build-personfit"); x.add_argument("panel_csv"); x.add_argument("--overwrite", action="store_true")
    for name in STAGES:
        p = sub.add_parser(name); p.add_argument("config")
        if name in ("sample", "evaluate"):
            p.add_argument("--populations", default=None)
    r = sub.add_parser("run"); r.add_argument("config"); r.add_argument("--stages", default="train,sample,evaluate")
    c = sub.add_parser("compare"); c.add_argument("run_a"); c.add_argument("run_b"); c.add_argument("--population", default="test")
    s = sub.add_parser("submit"); s.add_argument("configs", nargs="+")
    s.add_argument("--stages", default="train,sample,evaluate")
    s.add_argument("--after", default=None, help="comma-separated run names that must finish first")
    s.add_argument("--gres", default=None, help="override slurm.gres for GPU runs, e.g. gpu:h200:1")
    q = sub.add_parser("queue"); q.add_argument("action", choices=["status", "cancel", "retry", "daemon"])
    q.add_argument("id", nargs="?")
    m = sub.add_parser("summary"); m.add_argument("runs", nargs="*"); m.add_argument("--population", default="test")
    a = ap.parse_args(argv)

    if a.cmd in LOGIN_NODE_CMDS:
        from . import jobqueue
        if a.cmd == "submit":
            stages = a.stages.split(",")
            bad = [x for x in stages if x not in STAGES]
            if bad:
                ap.error(f"unknown stages {bad}")
            jobqueue.add(a.configs, stages, after=a.after.split(",") if a.after else None, gres=a.gres)
        elif a.action == "status":
            jobqueue.status()
        elif a.action == "daemon":
            jobqueue.daemon()
        elif a.action in ("cancel", "retry"):
            if not a.id:
                ap.error(f"queue {a.action} needs an item id (or 'all' for cancel)")
            (jobqueue.cancel if a.action == "cancel" else jobqueue.retry)(a.id)
        return

    if a.cmd == "run":
        # each stage in its own interpreter: HF training and vLLM must not share one CUDA context
        for st in a.stages.split(","):
            print(f"==== stage {st}", flush=True)
            rc = subprocess.call([sys.executable, "-m", "contactgen", st, a.config])
            if rc:
                sys.exit(f"stage {st} failed with exit code {rc}")
        return

    from . import pipeline
    if a.cmd == "build-data":
        pipeline.build_data(a.overwrite_splits, a.synth_n, a.synth_seed)
    elif a.cmd == "build-personfit":
        import pandas as pd
        from . import paths, splits
        resp = pd.read_csv(paths.CLEAN_DIR + "/respondents.csv", dtype={"part_id": str})
        print(splits.write_personfit(resp, a.panel_csv, overwrite=a.overwrite)["meta"])
    elif a.cmd == "build-crossfit":
        pipeline.build_crossfit(a.overwrite)
    elif a.cmd in STAGES:
        cfg, run = config.resolve_run(a.config)
        only = a.populations.split(",") if getattr(a, "populations", None) else None
        if a.cmd == "train":
            pipeline.stage_train(cfg, run)
        elif a.cmd == "devsweep":
            pipeline.stage_devsweep(cfg, run)
        elif a.cmd == "calibrate":
            pipeline.stage_calibrate(cfg, run)
        elif a.cmd == "sample":
            pipeline.stage_sample(cfg, run, only)
        else:
            pipeline.stage_evaluate(cfg, run, only)
    elif a.cmd == "compare":
        print(pipeline.compare(a.run_a, a.run_b, a.population).to_string(index=False, float_format="%.4f"))
    elif a.cmd == "summary":
        import pandas as pd
        runs = a.runs or sorted(os.path.basename(os.path.dirname(os.path.dirname(p)))
                                for p in glob.glob(os.path.join(paths.RUNS_DIR, "*", "metrics", f"{a.population}.json")))
        rows = []
        for r in runs:
            p = os.path.join(paths.run_dir(r), "metrics", f"{a.population}.json")
            if os.path.exists(p):
                d = json.load(open(p))
                ci = d.get("ci95", {}).get("wsmad", [None, None])
                rows.append({"run": r, "epoch": d.get("selected_epoch"), "K": d["K"], "wsmad": d["wsmad"],
                             "wsmad_lo": ci[0], "wsmad_hi": ci[1], "mae_total": d["mae_total"], "mae_home": d["mae_home"],
                             "vol_gen": d["mean_vol_gen"], "vol_real": d["mean_vol_real"], "c2st": d.get("c2st_joint"),
                             "copies%": d.get("copy_rate_k3_pct"), "valid%": d.get("syntax_valid_pct")})
        print(pd.DataFrame(rows).to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
