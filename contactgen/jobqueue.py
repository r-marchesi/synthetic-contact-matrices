"""Throttled job queue (runs on the login node; standard library + PyYAML only).

The cluster is shared: contactgen never holds more than MAX_SLURM_JOBS jobs in Slurm (running + pending; default 3,
hard limits 3 running / 10 queued). Everything else waits in a local queue file and is submitted by a small daemon
when a slot frees up. One Slurm job per run executes all of its stages in order (`python -m contactgen run`).

  python -m contactgen submit CONFIG [CONFIG...] [--stages train,sample,evaluate] [--after RUN|job:ID,...] [--gres G]
  python -m contactgen queue status            items, Slurm state, daemon
  python -m contactgen queue cancel ID|all     remove queued items / scancel submitted ones
  python -m contactgen queue retry ID          re-queue a failed or cancelled item
  python -m contactgen queue daemon            (started automatically by `add`; exits when the queue is empty)

Queue state: <ROOT>/queue/queue.json (locked with fcntl), daemon log: <ROOT>/queue/daemon.log.
"""
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from contextlib import contextmanager

from . import config, paths

MAX_RUNNING_HARD, MAX_QUEUED_HARD = 3, 10
MAX_SLURM_JOBS = min(int(os.environ.get("CONTACTGEN_MAX_SLURM_JOBS", "3")), MAX_RUNNING_HARD)
POLL_S = 60
JOB_PREFIX = "cg_"
PROJECT_PREFIXES = ("cg_", "cl_")       # every job of this project counts toward the limit (cl_ = ad-hoc analysis jobs)
QDIR = os.path.join(paths.ROOT, "queue")
QFILE, LOCK, PIDFILE, LOG = (os.path.join(QDIR, f) for f in ("queue.json", "queue.lock", "daemon.pid", "daemon.log"))
GPU_STAGES = ("train", "calibrate", "devsweep", "sample")


@contextmanager
def _locked():
    os.makedirs(QDIR, exist_ok=True)
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        items = json.load(open(QFILE)) if os.path.exists(QFILE) else []
        yield items
        tmp = QFILE + ".tmp"
        json.dump(items, open(tmp, "w"), indent=1)
        os.replace(tmp, QFILE)


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _log(msg):
    os.makedirs(QDIR, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(f"{_now()} {msg}\n")


def _slurm_jobs():
    """{job_id: state} for this user's contactgen jobs currently in Slurm."""
    import getpass
    out = subprocess.run(["squeue", "-u", getpass.getuser(), "-h", "-o", "%i %j %T"], capture_output=True, text=True).stdout
    jobs = {}
    for line in out.splitlines():
        jid, name, state = line.split()[:3]
        if name.startswith(PROJECT_PREFIXES):
            jobs[jid] = state
    return jobs


def _final_state(jid):
    out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", jid, "-o", "State"], capture_output=True, text=True).stdout
    states = [s.strip() for s in out.splitlines() if s.strip()]
    return states[0].split()[0] if states else "UNKNOWN"


def _sbatch_args(cfg, cfg_path, stages, gres):
    s = cfg["slurm"]
    gpu = cfg.get("kind", "llm") == "llm" and any(st in GPU_STAGES for st in stages)
    log_dir = os.path.join(paths.run_dir(cfg["name"]), "logs")
    os.makedirs(log_dir, exist_ok=True)
    env = (f"export HF_HOME={paths.HF_HOME} HF_HUB_OFFLINE=1 OMP_NUM_THREADS={s['cpus']} "
           f"PYTHONPATH={paths.ROOT}:$PYTHONPATH CONTACTGEN_ROOT={paths.ROOT}")
    cmd = f"cd {paths.ROOT} && {env} && python -m contactgen run {shlex.quote(cfg_path)} --stages {','.join(stages)}"
    args = ["sbatch", "--parsable", f"--job-name={JOB_PREFIX}{cfg['name']}", f"--partition={s['partition']}",
            f"--cpus-per-task={s['cpus']}", f"--mem={s['mem_gpu'] if gpu else s['mem_cpu']}", f"--qos={s['qos']}",
            f"--container-image={paths.CONTAINER_IMAGE}", f"--container-mounts={paths.ROOT}/",
            f"--output={log_dir}/run_%j.out", f"--error={log_dir}/run_%j.err"]
    if s.get("nodelist"):
        args.append(f"--nodelist={s['nodelist']}")
    if s.get("time"):
        args.append(f"--time={s['time']}")
    if gpu:
        args.append(f"--gres={gres or s['gres']}")
    args.append(f"--wrap={cmd}")
    return args


def _deps_state(item, items):
    """'ok' when every run in item['after'] has a finished queue item, 'failed' if one failed, else 'wait'."""
    for run in item.get("after", []):
        if run.startswith("job:"):                                         # a Slurm job submitted outside the queue
            jid = run[4:]
            if jid in _slurm_jobs():
                return "wait"
            if _final_state(jid) != "COMPLETED":
                return "failed"
            continue
        mine = [x for x in items if x["run"] == run]
        if not mine:
            if os.path.exists(os.path.join(paths.run_dir(run), "metrics")):   # finished outside the queue
                continue
            return "wait"
        if any(x["status"] in ("failed", "cancelled") for x in mine):
            return "failed"
        if not all(x["status"] == "done" for x in mine):
            return "wait"
    return "ok"


def tick():
    """Refresh states, then submit eligible items while below the Slurm job limit. -> number of open items."""
    jobs = _slurm_jobs()
    with _locked() as items:
        for it in items:
            if it["status"] == "submitted" and it["job_id"] not in jobs:
                st = _final_state(it["job_id"])
                it["status"] = "done" if st == "COMPLETED" else "failed"
                it["slurm_state"], it["finished"] = st, _now()
                _log(f"{it['id']} {it['run']} job {it['job_id']} -> {st}")
            elif it["status"] == "submitted":
                it["slurm_state"] = jobs[it["job_id"]]
        n_slurm = len(jobs)
        for it in items:
            if it["status"] != "queued":
                continue
            d = _deps_state(it, items)
            if d == "failed":
                it["status"] = "blocked"
                _log(f"{it['id']} {it['run']} blocked: a dependency failed")
                continue
            if d == "wait" or n_slurm >= MAX_SLURM_JOBS:
                continue
            cfg = config.load(os.path.join(paths.ROOT, it["config"]))
            try:
                jid = subprocess.check_output(_sbatch_args(cfg, it["config"], it["stages"], it.get("gres")), text=True).strip()
            except subprocess.CalledProcessError as e:
                _log(f"{it['id']} {it['run']} sbatch failed: {e}")
                break                                     # e.g. QOS limit reached by other jobs: retry next tick
            it.update(status="submitted", job_id=jid, submitted=_now(), slurm_state="PENDING")
            n_slurm += 1
            _log(f"{it['id']} {it['run']} submitted as job {jid} ({','.join(it['stages'])})")
        return sum(it["status"] in ("queued", "submitted") for it in items)


def _daemon_alive():
    try:
        pid = int(open(PIDFILE).read())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def daemon():
    if _daemon_alive():
        return
    open(PIDFILE, "w").write(str(os.getpid()))
    _log(f"daemon start (pid {os.getpid()}, max {MAX_SLURM_JOBS} Slurm jobs)")
    try:
        while tick() > 0:
            time.sleep(POLL_S)
    finally:
        _log("daemon exit (queue empty)")
        if os.path.exists(PIDFILE):
            os.remove(PIDFILE)


def ensure_daemon():
    if not _daemon_alive():
        subprocess.Popen([sys.executable, "-m", "contactgen", "queue", "daemon"], cwd=paths.ROOT,
                         stdout=subprocess.DEVNULL, stderr=open(LOG, "a"), start_new_session=True,
                         env={**os.environ, "PYTHONPATH": paths.ROOT})


def add(configs, stages, after=None, gres=None):
    with _locked() as items:
        n_open = sum(it["status"] in ("queued", "submitted") for it in items)
        nxt = max([int(it["id"]) for it in items], default=0)
        for path in configs:
            cfg = config.load(path)
            st = [x for x in stages if not (x == "train" and cfg.get("kind") in ("hotdeck", "pooled"))]
            nxt += 1
            rel = os.path.relpath(os.path.abspath(path), paths.ROOT)
            items.append({"id": str(nxt), "run": cfg["name"], "config": rel, "stages": st, "after": after or [],
                          "gres": gres, "status": "queued", "job_id": None, "added": _now()})
            print(f"queued #{nxt} {cfg['name']} ({','.join(st)})" + (f" after {after}" if after else ""))
        n_open += len(configs)
    ensure_daemon()
    print(f"{n_open} open items; at most {MAX_SLURM_JOBS} in Slurm at a time (daemon log: {os.path.relpath(LOG, paths.ROOT)})")


def status():
    jobs = _slurm_jobs()
    items = json.load(open(QFILE)) if os.path.exists(QFILE) else []
    pid = _daemon_alive()
    print(f"daemon: {'running (pid %d)' % pid if pid else 'not running'}   contactgen jobs in Slurm: {len(jobs)}/{MAX_SLURM_JOBS}")
    for it in items:
        if it["status"] in ("done",) and it.get("finished", "") < time.strftime("%Y-%m-%d", time.localtime(time.time() - 86400)):
            continue                                           # hide items finished more than a day ago
        extra = f"job {it['job_id']} {it.get('slurm_state', '')}" if it["job_id"] else ""
        dep = f" after {','.join(it['after'])}" if it.get("after") else ""
        print(f"#{it['id']:>3} {it['status']:<9} {it['run']:<40} {','.join(it['stages']):<28} {extra}{dep}")


def cancel(which):
    with _locked() as items:
        for it in items:
            if which != "all" and it["id"] != which:
                continue
            if it["status"] == "submitted":
                subprocess.run(["scancel", it["job_id"]])
            if it["status"] in ("queued", "submitted"):
                it["status"] = "cancelled"
                print(f"cancelled #{it['id']} {it['run']}")


def retry(which):
    with _locked() as items:
        for it in items:
            if it["id"] == which and it["status"] in ("failed", "cancelled", "blocked"):
                it.update(status="queued", job_id=None, slurm_state=None)
                print(f"re-queued #{it['id']} {it['run']}")
    ensure_daemon()
