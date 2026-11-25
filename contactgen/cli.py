"""python -m contactgen <command> ...

  build-data [--overwrite-splits]            clean tables, frozen splits, synthetic population
  train     CONFIG                           LoRA fine-tune with dev-NLL early stopping
  sample    CONFIG [--populations a,b]       generate (LLM) or draw (hot-deck) diaries
  evaluate  CONFIG [--populations a,b]       metrics + bootstrap CIs + RQ2 subgroup tables
  compare   RUN_A RUN_B [--population test]  paired bootstrap difference
  submit    CONFIG [CONFIG...] [--stages train,sample,evaluate] [--dry-run]
                                             Slurm jobs, chained with afterok dependencies
  summary   [RUN...]                         one table of metrics across runs
"""
import argparse
import glob
import json
import os
import shlex
import subprocess

from . import config, paths


def _sbatch(cfg, stage, cfg_path, dep=None, dry=False):
    s = cfg["slurm"]
    gpu = stage in ("train", "sample") and cfg.get("kind", "llm") == "llm"
    log_dir = os.path.join(paths.run_dir(cfg["name"]), "logs")
    if not dry:
        os.makedirs(log_dir, exist_ok=True)
    env = (f"export HF_HOME={paths.HF_HOME} HF_HUB_OFFLINE=1 OMP_NUM_THREADS={s['cpus']} "
           f"PYTHONPATH={paths.ROOT}:$PYTHONPATH CONTACTGEN_ROOT={paths.ROOT}")
    cmd = f"cd {paths.ROOT} && {env} && python -m contactgen {stage} {shlex.quote(cfg_path)}"
    args = ["sbatch", "--parsable", f"--job-name=cg_{stage[:2]}_{cfg['name']}", f"--partition={s['partition']}",
            f"--cpus-per-task={s['cpus']}", f"--mem={s['mem_gpu'] if gpu else s['mem_cpu']}", f"--qos={s['qos']}",
            f"--container-image={paths.CONTAINER_IMAGE}", f"--container-mounts={paths.ROOT}/",
            f"--output={log_dir}/{stage}_%j.out", f"--error={log_dir}/{stage}_%j.err"]
    if s.get("nodelist"):
        args.append(f"--nodelist={s['nodelist']}")
    if s.get("time"):
        args.append(f"--time={s['time']}")
    if gpu:
        args.append(f"--gres={s['gres']}")
    if dep:
        args.append(f"--dependency=afterok:{dep}")
    args.append(f"--wrap={cmd}")
    if dry:
        print(" ".join(shlex.quote(a) for a in args))
        return f"<{stage}>"
    jid = subprocess.check_output(args, text=True).strip()
    print(f"{cfg['name']}: {stage} -> job {jid}" + (f" (after {dep})" if dep else ""))
    return jid


def main(argv=None):
    ap = argparse.ArgumentParser(prog="contactgen", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-data"); b.add_argument("--overwrite-splits", action="store_true")
    b.add_argument("--synth-n", type=int, default=4980); b.add_argument("--synth-seed", type=int, default=0)
    for name in ("train", "sample", "evaluate"):
        p = sub.add_parser(name); p.add_argument("config")
        if name != "train":
            p.add_argument("--populations", default=None)
    c = sub.add_parser("compare"); c.add_argument("run_a"); c.add_argument("run_b"); c.add_argument("--population", default="test")
    s = sub.add_parser("submit"); s.add_argument("configs", nargs="+")
    s.add_argument("--stages", default="train,sample,evaluate"); s.add_argument("--after", default=None)
    s.add_argument("--dry-run", action="store_true")
    m = sub.add_parser("summary"); m.add_argument("runs", nargs="*"); m.add_argument("--population", default="test")
    a = ap.parse_args(argv)

    if a.cmd not in ("submit",):          # submit runs on the login node (no pandas there)
        from . import pipeline
    if a.cmd == "build-data":
        pipeline.build_data(a.overwrite_splits, a.synth_n, a.synth_seed)
    elif a.cmd in ("train", "sample", "evaluate"):
        cfg, run = config.resolve_run(a.config)
        only = a.populations.split(",") if getattr(a, "populations", None) else None
        if a.cmd == "train":
            pipeline.stage_train(cfg, run)
        elif a.cmd == "sample":
            pipeline.stage_sample(cfg, run, only)
        else:
            pipeline.stage_evaluate(cfg, run, only)
    elif a.cmd == "compare":
        print(pipeline.compare(a.run_a, a.run_b, a.population).to_string(index=False, float_format="%.4f"))
    elif a.cmd == "submit":
        for path in a.configs:
            cfg = config.load(path)
            stages = [x for x in a.stages.split(",") if not (x == "train" and cfg.get("kind") == "hotdeck")]
            dep = a.after
            for st in stages:
                dep = _sbatch(cfg, st, os.path.relpath(os.path.abspath(path), paths.ROOT), dep, a.dry_run)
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
