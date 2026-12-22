"""Bayesian I-optimal designs for GDI mixture models by simulated annealing, on all available CPUs.

Runs the design problems of the paper's Section 3 (s species, priors on theta and delta, five random SA starts
per problem) with the unmodified code in bayesian_thetadelta_SA_adaptive/. The script runs as many starts at the
same time as its CPUs allow. Starts are NOT pinned to cores, so the wall times written in the result files are
not comparable between starts and must not be used as computing times.

    python run_all_cpus.py                                # all 90 problems x 5 starts, R = 512
    python run_all_cpus.py --species 8,10 --workers 32    # only s = 8 and 10, on 32 CPUs
    python run_all_cpus.py --tasks "8,3,0,2;10,4,3,1"     # single starts: s,tp,dp,k
    python run_all_cpus.py --tasks-file remaining_tasks.txt --part 2 --of 4 --draw-workers auto

--part K --of N splits the starts over N jobs: job K takes every N-th start of the sorted list. Every job uses
all CPUs it was given. Several jobs on ONE machine would each take the whole machine: give each its own number
with --workers. REMAINING.md explains this step by step, with job scripts for SLURM and Kubernetes.

Finished starts (a result file exists) are skipped, so the same command continues an interrupted run. A start
that was interrupted begins again from its first iteration.

Stuck-start rule: a start whose first reheating cycle ends within 2 * K_FREEZE iterations is stuck; it is rerun
with seed start_seed + 1_000_000 * j (j = 1, 2, ...). The stuck runs are kept in <results>_stuck/.
"""
import argparse, json, os, shutil, signal, socket, sys, threading, time, traceback
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import multiprocessing as mp
from multiprocessing.connection import wait as wait_handles
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "bayesian_thetadelta_SA_adaptive")
sys.path.insert(0, CODE)
import run_adaptive as ra                                   # noqa: E402

MAX_DRAW_WORKERS = 15        # --draw-workers auto: more processes per start hardly help
MAX_TRIES = 6
ARGS = None


# ---------------------------------------------------------------- CPUs this job may use

def _read(path):
    try:
        with open(path) as f:
            return f.read().split()
    except OSError:
        return []


def _cgroup_dirs():
    """The cgroup (v1 or v2) directories of this process, from its own up to the root."""
    dirs = ["/sys/fs/cgroup", "/sys/fs/cgroup/cpu"]
    try:
        with open("/proc/self/cgroup") as f:
            lines = [line.strip().split(":", 2) for line in f if line.count(":") >= 2]
    except OSError:
        return dirs
    for _, controllers, path in lines:
        if controllers == "":
            roots = ["/sys/fs/cgroup"]
        elif "cpu" in controllers.split(","):
            roots = ["/sys/fs/cgroup/cpu", "/sys/fs/cgroup/cpu,cpuacct"]
        else:
            continue
        for root in roots:
            p = path.strip("/")
            while p:
                dirs.append(root + "/" + p)
                p = p.rpartition("/")[0]
    return dirs


def usable_cpus():
    """(number of CPUs, where the number comes from): the smallest limit that applies to this process."""
    try:
        limits = [(len(os.sched_getaffinity(0)), "CPUs this process may run on")]
    except AttributeError:
        limits = [(os.cpu_count() or 1, "CPUs of this computer")]
    for d in _cgroup_dirs():
        v = _read(d + "/cpu.max") or _read(d + "/cpu.cfs_quota_us") + _read(d + "/cpu.cfs_period_us")
        if len(v) == 2 and v[0] not in ("max", "-1"):
            limits.append((max(1, int(v[0]) // int(v[1])), "container CPU limit"))
    slurm = os.environ.get("SLURM_CPUS_PER_TASK", "")
    if slurm.isdigit() and int(slurm) > 0:
        limits.append((int(slurm), "SLURM --cpus-per-task"))
    return min(limits, key=lambda x: x[0])


# ---------------------------------------------------------------- the list of starts

def name(t):
    return "start_s{}_tp{}_dp{}_k{}.json".format(*t)


def read_tasks(text, where):
    """'s,tp,dp,k' items separated by ';' or new lines; '#' starts a comment. ValueError if an item is wrong."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        for item in line.split("#")[0].split(";"):
            if not item.strip():
                continue
            try:
                t = tuple(int(x) for x in item.split(","))
                ok = (len(t) == 4 and t[0] in ra.SPECIES and t[1] in range(len(ra.THETA_PRIORS))
                      and t[2] in ra.DP_RUN and t[3] in range(ra.N_STARTS))
            except ValueError:
                ok = False
            if not ok:
                raise ValueError(f"{where}, line {i}: '{item.strip()}' is not a valid start. Expected s,tp,dp,k with "
                                 f"s in {ra.SPECIES}, tp 0-{len(ra.THETA_PRIORS) - 1}, dp in {ra.DP_RUN}, "
                                 f"k 0-{ra.N_STARTS - 1}")
            out.append(t)
    return out


def check_same_R(results, tasks, R):
    """Existing result files must have been made with the same number of prior draws."""
    for t in tasks:
        path = os.path.join(results, name(t))
        if os.path.exists(path):
            with open(path) as f:
                old = json.load(f).get("R")
            if old != R:
                raise ValueError(f"{path} was made with R = {old}, not R = {R}; use another --results folder")


# ---------------------------------------------------------------- one start, in a worker process

def _exit_with_parent():
    """End this process as soon as the main process is gone, so that nothing keeps running after a kill."""
    wait_handles([mp.parent_process().sentinel])
    os._exit(1)


def init(args):
    global ARGS
    ARGS = args
    signal.signal(signal.SIGINT, signal.SIG_IGN)            # Ctrl+C is handled by the main process
    threading.Thread(target=_exit_with_parent, daemon=True).start()
    ra.R = args.R
    ra.N_CAP = 10 ** 10
    if args.draw_workers > 1:
        import parallel_criterion
        parallel_criterion.install(args.draw_workers)


def run_task(t):
    """Returns (start, ok, text, seconds); an error in one start does not stop the others."""
    t0 = time.time()
    try:
        ok, what = _run_task(t)
    except Exception:
        ok, what = False, "FAILED\n" + traceback.format_exc()
        if ARGS.draw_workers > 1:
            import parallel_criterion
            parallel_criterion.shutdown()                   # the next start gets new draw workers
    return t, ok, what, time.time() - t0


def _run_task(t):
    out = os.path.join(ARGS.results, name(t))
    if os.path.exists(out):
        return True, "skipped, result exists"
    me = f"{socket.gethostname()}_{os.getpid()}"            # own temporary files, also on a shared file system
    work = os.path.join(ARGS.results, "work", me)
    orig_seed, stuck_iters = ra.start_seed, 2 * ra.K_FREEZE
    try:
        for j in range(MAX_TRIES):
            ra.RESULTS = os.path.join(work, f"try{j}")
            ra.start_seed = (lambda s, tp, dp, k, j=j: orig_seed(s, tp, dp, k) + 1_000_000 * j)
            path = ra.run_start(t)
            with open(path) as f:
                r = json.load(f)
            if r["cycle_lengths"][0] > stuck_iters:
                r.update(replaced_seed_j=j, original_seed=orig_seed(*t), timing_comparable=False,
                         draw_workers=ARGS.draw_workers)
                tmp = f"{out}.{me}.tmp"
                with open(tmp, "w") as f:
                    json.dump(r, f, indent=1)
                os.replace(tmp, out)
                return True, f"done (seed j={j})"
            os.makedirs(ARGS.results + "_stuck", exist_ok=True)
            shutil.copy(path, os.path.join(ARGS.results + "_stuck", name(t).replace(".json", f"_try{j}.json")))
        return False, f"FAILED: stuck in all {MAX_TRIES} tries"
    finally:
        ra.start_seed = orig_seed
        shutil.rmtree(work, ignore_errors=True)


# ---------------------------------------------------------------- main process

def say(text):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}", flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--R", type=int, default=512, help="number of prior draws (paper: 512)")
    ap.add_argument("--species", default="", help="e.g. 3,4,6 (default: all of 3,4,6,8,10)")
    ap.add_argument("--tasks", default="", help="single starts s,tp,dp,k separated by ';'")
    ap.add_argument("--tasks-file", default="", help="file with one start s,tp,dp,k per line, e.g. remaining_tasks.txt")
    ap.add_argument("--part", type=int, default=None, help="which part this job runs, 1 to N (needed with --of N)")
    ap.add_argument("--of", type=int, default=1, help="number of jobs N the starts are split over")
    ap.add_argument("--workers", type=int, default=0, help="CPUs this job uses; default: all CPUs it was given")
    ap.add_argument("--draw-workers", default="1",
                    help="processes that share the R prior draws of one start (parallel_criterion.py): same results, "
                         "each start is faster and uses that many CPUs. 'auto': CPUs / starts to do, at most "
                         f"{MAX_DRAW_WORKERS}. Default 1")
    ap.add_argument("--results", default="", help="results folder; default results_R<R>")
    ap.add_argument("--list", action="store_true", help="only show what this job would run")
    args = ap.parse_args()

    if args.R < 1 or args.workers < 0 or args.of < 1:
        ap.error("--R and --of must be at least 1, --workers at least 0")
    if args.part is None:
        if args.of > 1:
            ap.error(f"--of {args.of} also needs --part (1 to {args.of}), otherwise every job runs the same part")
        args.part = 1
    if not 1 <= args.part <= args.of:
        ap.error(f"--part {args.part} is not between 1 and --of {args.of}")
    if args.draw_workers != "auto" and not (args.draw_workers.isdigit() and int(args.draw_workers) >= 1):
        ap.error("--draw-workers must be 'auto' or a whole number of at least 1")
    args.results = os.path.abspath(args.results or f"results_R{args.R}")
    try:
        if args.tasks or args.tasks_file:
            tasks = read_tasks(args.tasks, "--tasks")
            if args.tasks_file:
                with open(args.tasks_file, encoding="utf-8-sig") as f:
                    tasks += read_tasks(f.read(), args.tasks_file)
        else:
            species = [int(x) for x in args.species.split(",")] if args.species else ra.SPECIES
            if not set(species) <= set(ra.SPECIES):
                raise ValueError(f"--species must be among {ra.SPECIES}")
            tasks = [(s, tp, dp, k) for s in species for tp in range(6) for dp in ra.DP_RUN
                     for k in range(ra.N_STARTS)]
        tasks = sorted(set(tasks), key=lambda t: (-t[0], t[1], t[2], t[3]))      # largest problems first
        tasks = tasks[args.part - 1::args.of]       # before finished starts are taken out: the same after a restart
        check_same_R(args.results, tasks, args.R)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    return args, tasks


def main():
    sys.stdout.reconfigure(errors="backslashreplace")       # a log file must accept any error message
    args, tasks = parse_args()
    todo = [t for t in tasks if not os.path.exists(os.path.join(args.results, name(t)))]
    cpus, source = (args.workers, "--workers") if args.workers else usable_cpus()
    if args.draw_workers == "auto":
        args.draw_workers = min(max(1, cpus // max(1, len(todo))), MAX_DRAW_WORKERS)
    else:
        args.draw_workers = int(args.draw_workers)
    at_once = min(max(1, cpus // args.draw_workers), max(1, len(todo)))
    say(f"part {args.part} of {args.of}: {len(tasks)} starts, {len(tasks) - len(todo)} finished, {len(todo)} to do")
    say(f"{cpus} CPUs ({source}): {at_once} starts at the same time, {args.draw_workers} process(es) per start")
    say(f"R = {args.R}, results in {args.results}")
    if args.list:
        for t in tasks:
            print(name(t)[:-5], "to do" if t in todo else "finished")
        return 0
    if not todo:
        say("nothing to do")
        return 0
    os.makedirs(args.results, exist_ok=True)

    failed, n_done = [], 0
    ex = ProcessPoolExecutor(at_once, mp_context=mp.get_context("spawn"), initializer=init, initargs=(args,))
    try:
        pending = {ex.submit(run_task, t) for t in todo}
        while pending:
            ready, pending = wait(pending, timeout=1, return_when=FIRST_COMPLETED)    # timeout: Ctrl+C on Windows
            for f in ready:
                t, ok, what, sec = f.result()
                n_done += 1
                if not ok:
                    failed.append(t)
                say(f"[{n_done}/{len(todo)}] {name(t)[:-5]} {what} {sec / 60:.1f} min")
    except KeyboardInterrupt:
        say("stopped by Ctrl+C; the same command continues with the starts that are not finished")
        sys.stdout.flush()
        os._exit(130)                                       # the worker processes end with this process
    except BrokenProcessPool:
        say("a worker process was killed (out of memory?); run the same command again, with more memory or fewer "
            "--workers. Finished starts are kept")
        sys.stdout.flush()
        os._exit(1)
    ex.shutdown()
    if failed:
        say(f"{len(failed)} starts FAILED: " + ";".join(",".join(map(str, t)) for t in failed))
        return 1
    say("finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
