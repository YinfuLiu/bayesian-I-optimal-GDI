"""Bayesian I-optimal designs for GDI mixture models by simulated annealing, on all available CPUs.

Runs the design problems of the paper's Section 3 (s species, priors on theta and delta, five random SA starts
per problem) with the unmodified code in bayesian_thetadelta_SA_adaptive/. Each start is single-threaded; the
script runs as many starts at the same time as there are CPUs available (cgroup CPU limit in a container,
otherwise the CPUs this process may use). Starts are NOT pinned to cores, so the wall times written in the
result files are not comparable between starts and must not be used as computing times.

Stuck-start rule: a start whose first reheating cycle ends within 2 * K_FREEZE iterations is stuck; it is rerun
with seed start_seed + 1_000_000 * j (j = 1, 2, ...). The stuck runs are kept in <results>_stuck/.

    python run_all_cpus.py                                # all 90 problems x 5 starts, R = 512
    python run_all_cpus.py --species 8,10 --workers 32    # only s = 8 and 10
    python run_all_cpus.py --tasks "8,3,0,2;10,4,3,1"     # single starts: s,tp,dp,k

Several terminals (or computers sharing one results folder): give every terminal the same task list and its
own part. The starts are dealt out in turn (largest first), so each part gets a similar amount of work:

    python run_all_cpus.py --tasks-file remaining_tasks.txt --part 1 --of 3 --draw-workers auto
    python run_all_cpus.py --tasks-file remaining_tasks.txt --part 2 --of 3 --draw-workers auto
    python run_all_cpus.py --tasks-file remaining_tasks.txt --part 3 --of 3 --draw-workers auto

On one computer each of the N terminals uses 1/N of the CPUs (unless --workers is given). With
--draw-workers auto, the CPUs left over when a part has fewer starts than CPUs are used to split each start's
prior draws over several processes (parallel_criterion.py; same results, only faster).
Finished starts (a result file exists) are skipped, so an interrupted run can simply be started again.
"""
import argparse, json, os, shutil, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
from multiprocessing import Pool
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "bayesian_thetadelta_SA_adaptive")
sys.path.insert(0, CODE)
import run_adaptive as ra                                   # noqa: E402

ARGS = None


def usable_cpus():
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            return max(1, int(int(q) / int(p)))
    except (OSError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def name(t):
    return "start_s{}_tp{}_dp{}_k{}.json".format(*t)


def read_tasks(text):
    """'s,tp,dp,k' items separated by ';' or new lines; '#' starts a comment."""
    out = []
    for line in text.splitlines():
        for item in line.split("#")[0].split(";"):
            if item.strip():
                out.append(tuple(int(x) for x in item.split(",")))
    return out


def init(args):
    global ARGS
    ARGS = args
    ra.R = args.R
    ra.N_CAP = 10 ** 10
    if args.draw_workers > 1:
        import parallel_criterion
        parallel_criterion.install(args.draw_workers)


def run_task(t):
    out = os.path.join(ARGS.results, name(t))
    if os.path.exists(out):
        return t, "skipped", 0.0
    orig_seed, stuck_iters = ra.start_seed, 2 * ra.K_FREEZE
    t0 = time.time()
    try:
        for j in range(0, 6):
            ra.RESULTS = os.path.join(ARGS.results, "work", f"try{j}")
            ra.start_seed = (lambda s, tp, dp, k, j=j: orig_seed(s, tp, dp, k) + 1_000_000 * j)
            path = ra.run_start(t)
            r = json.load(open(path))
            if r["cycle_lengths"][0] > stuck_iters:
                r.update(replaced_seed_j=j, original_seed=orig_seed(*t), timing_comparable=False,
                         draw_workers=ARGS.draw_workers)
                with open(out + ".tmp", "w") as f:
                    json.dump(r, f, indent=1)
                os.replace(out + ".tmp", out)
                return t, f"done (seed j={j})", time.time() - t0
            os.makedirs(ARGS.results + "_stuck", exist_ok=True)
            shutil.copy(path, os.path.join(ARGS.results + "_stuck", name(t).replace(".json", f"_try{j}.json")))
        return t, "stuck after 6 tries", time.time() - t0
    finally:
        ra.start_seed = orig_seed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--R", type=int, default=512, help="number of prior draws (paper: 512)")
    ap.add_argument("--species", default="", help="e.g. 3,4,6 (default: all of 3,4,6,8,10)")
    ap.add_argument("--tasks", default="", help="single starts s,tp,dp,k separated by ';'")
    ap.add_argument("--tasks-file", default="", help="file with one start s,tp,dp,k per line, e.g. remaining_tasks.txt")
    ap.add_argument("--part", type=int, default=1, help="which part this terminal runs (1..N, with --of N)")
    ap.add_argument("--of", type=int, default=1, help="number of terminals the starts are split over")
    ap.add_argument("--workers", type=int, default=0,
                    help="CPUs this terminal uses; default: all usable CPUs divided by --of")
    ap.add_argument("--draw-workers", default="1",
                    help="processes per start that share its R prior draws (parallel_criterion.py); each start then uses draw-workers + 1 CPUs. Same results, faster per start (about 2.4x with 8-16 on Linux at s = 8); useful when fewer starts are left than CPUs. 'auto': use the CPUs that the starts of this part leave free")
    ap.add_argument("--results", default="results_R512")
    args = ap.parse_args()
    args.results = os.path.abspath(args.results)
    os.makedirs(args.results, exist_ok=True)
    if not 1 <= args.part <= args.of:
        ap.error("--part must be between 1 and --of")
    if args.tasks or args.tasks_file:
        tasks = read_tasks(args.tasks) if args.tasks else []
        if args.tasks_file:
            tasks += read_tasks(open(args.tasks_file).read())
    else:
        species = [int(x) for x in args.species.split(",")] if args.species else ra.SPECIES
        tasks = [(s, tp, dp, k) for s in species for tp in range(6) for dp in ra.DP_RUN for k in range(ra.N_STARTS)]
    tasks = sorted(set(tasks), key=lambda t: (-t[0], t[1], t[2], t[3]))   # largest problems first
    tasks = tasks[args.part - 1::args.of]           # this terminal's part: every N-th start, so parts are similar
    todo = [t for t in tasks if not os.path.exists(os.path.join(args.results, name(t)))]
    cpus = args.workers or max(1, usable_cpus() // args.of)
    if args.draw_workers == "auto":
        free = cpus // max(1, len(todo))                # CPUs per start
        args.draw_workers = free - 1 if free >= 3 else 1
    else:
        args.draw_workers = int(args.draw_workers)
    per = args.draw_workers + 1 if args.draw_workers > 1 else 1
    workers = min(max(1, cpus // per), max(1, len(todo)))
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} part {args.part} of {args.of}: {len(tasks)} starts, {len(todo)} to do, {workers} workers, "
          f"draw workers per start {args.draw_workers}, R = {args.R}, results in {args.results}", flush=True)
    report = lambda t, what, sec: print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {name(t)[:-5]} {what} {sec / 60:.1f} min",
                                        flush=True)
    if args.draw_workers > 1:     # a start must be able to start its own processes: not a multiprocessing.Pool
        with ProcessPoolExecutor(workers, initializer=init, initargs=(args,)) as ex:
            for r in ex.map(run_task, todo):
                report(*r)
    else:
        with Pool(workers, initializer=init, initargs=(args,)) as pool:
            for r in pool.imap_unordered(run_task, todo):
                report(*r)
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} finished", flush=True)


if __name__ == "__main__":
    main()
