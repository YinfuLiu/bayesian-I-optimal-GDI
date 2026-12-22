# How to compute the remaining 23 starts

The paper uses 450 simulated annealing runs, called *starts*: 90 design problems with five random starts each.
427 are finished. The 23 that are left all have s = 10 species and are listed in `remaining_tasks.txt`. This
page explains how to compute them on a cluster or server.

In short: you choose a number of jobs N, and job K runs

    python run_all_cpus.py --tasks-file remaining_tasks.txt --part K --of N --draw-workers auto

The program finds out how many CPUs the job has and uses all of them. When every part is done, the 23 result
files are in `results_R512/`.

## Step 1. Install

You need Python 3.13. On the cluster, in a folder that the compute nodes can read:

    git clone https://github.com/YinfuLiu/bayesian-I-optimal-GDI.git
    cd bayesian-I-optimal-GDI
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

(Windows: `py -m venv venv`, then `venv\Scripts\activate`.)

## Step 2. Test the installation (about 1 minute)

    python run_all_cpus.py --R 16 --tasks "3,2,2,0;3,2,2,1" --workers 2

This runs two small starts with 16 prior draws instead of 512. The output must contain these values:

    done s=3 tp=2 dp=2 k=0  psi=1.67736  Ieff=0.862  iters=37600 ...
    done s=3 tp=2 dp=2 k=1  psi=1.67740  Ieff=0.862  iters=23805 ...

The test results go to `results_R16/`, so they cannot be mixed up with the real ones. You can delete that folder.

## Step 3. Choose the number of jobs

The program divides the 23 starts over your N jobs. Within a job, the starts run at the same time. If a job has
more CPUs than starts, `--draw-workers auto` lets several CPUs work on the same start, which makes that start
faster.

| Jobs N | Starts per job | CPUs per job | CPUs per start | Total CPUs | Time per start |
|---|---|---|---|---|---|
| 1 | 23 | 23 | 1 | 23 | 2-17 h (measured) |
| 23 | 1 | 1 | 1 | 23 | 2-17 h (measured) |
| 4 | 5-6 | 24 | 4 | 96 | about 1-8 h (estimate) |
| 8 | 2-3 | 24 | 8 or more | 192 | about 1-5 h (estimate) |
| 23 | 1 | 15 | 15 | 345 | 1 h to several hours (partly measured) |

- Other values of N work too. Give each job **at least as many CPUs as it has starts**. Otherwise some starts
  wait until others are finished, and the job takes much longer.
- More than 15 CPUs per start are not used by `auto`.
- 1 GB of memory per CPU is more than enough.
- Check the rules of your cluster before you submit many jobs or ask for many CPUs.

The measured times are from s = 10 starts on AMD EPYC servers. The estimates use the speed-up in a short test
(4 CPUs: 2.3 times, 8 CPUs: 3.4 times as fast as 1 CPU).

To see which starts a job would run, without computing anything, add `--list`:

    python run_all_cpus.py --tasks-file remaining_tasks.txt --part 2 --of 4 --draw-workers auto --list

## Step 4. Start the jobs

### A. Cluster with SLURM

Open `slurm/job_array.sh` and set these lines. This example has 4 jobs with 24 CPUs each:

    #SBATCH --array=1-4             # 1-N
    #SBATCH --cpus-per-task=24      # CPUs per job
    #SBATCH --mem=24G
    #SBATCH --time=24:00:00         # must be long enough for the slowest start
    PARTS=4                         # N again

If your cluster needs an account or partition, add those `#SBATCH` lines too. Then submit from the main folder:

    sbatch slurm/job_array.sh

### B. Kubernetes or OpenShift

Open `k8s/job_all_cpus.yaml` and set:

- `completions`, `parallelism` and `PARTS`: all three equal to N;
- `cpu` and `memory`, the same under `requests` and `limits`;
- `claimName`: a volume claim that all pods can write to. The results are saved there.

Then run `kubectl apply -f k8s/job_all_cpus.yaml` (OpenShift: `oc apply -f k8s/job_all_cpus.yaml`). Each pod
downloads the code from GitHub, installs the packages and computes its own part. Your cluster may require
extra settings, such as a runtime class.

### C. One or more servers without a job system

On server K of N, in a terminal that stays open (for example `tmux`):

    python run_all_cpus.py --tasks-file remaining_tasks.txt --part K --of N --draw-workers auto

For a single server, leave out `--part` and `--of`.

If you open several terminals on **the same** server, each one would use all its CPUs. Divide them yourself with
`--workers`. For example, two terminals on a server with 32 CPUs:

    python run_all_cpus.py --tasks-file remaining_tasks.txt --part 1 --of 2 --workers 16 --draw-workers auto
    python run_all_cpus.py --tasks-file remaining_tasks.txt --part 2 --of 2 --workers 16 --draw-workers auto

This is not faster than one terminal with 32 CPUs.

## Step 5. Check that it runs

The first lines of the output show what the job does:

    part 1 of 4: 6 starts, 0 finished, 6 to do
    24 CPUs (SLURM --cpus-per-task): 6 starts at the same time, 4 process(es) per start
    R = 512, results in .../results_R512

Check that the number of CPUs is what you asked for. If it is not, set it with `--workers`. After that, nothing
is printed until a start is finished, which takes hours. This is normal.

## Step 6. If a job stops early

Submit the same job again, with the same N. Finished starts are skipped. A start that was still running begins
again from its first iteration, because there are no saves within a start. So ask for enough time.

- Do not change N or `remaining_tasks.txt` while other jobs are running. The parts would change and two jobs could
  compute the same start.
- If one start fails, the others continue. The failed starts are listed in the last line of the output.

## Step 7. The results

Each start gives one file, for example `results_R512/start_s10_tp5_dp0_k2.json`. The most important fields are:

| Field | Meaning |
|---|---|
| `design` | the design found: one row per run, one column per species, proportions that add up to 1 |
| `psi_I_log` | criterion value of the design; **lower is better** |
| `psi_I_log_lattice` | criterion value of the lattice design, used as the benchmark |
| `Ieff_L_vs_B` | I-efficiency of the lattice design relative to the design found; 0.86 means 86% |
| `n_iters`, `n_cycles` | number of iterations and reheating cycles |
| `wall_time_sec` | search time; depends on how many CPUs were used, so do not compare it between starts |

For some s = 10 problems, `psi_I_log_lattice` is `Infinity` and `Ieff_L_vs_B` is 0. The lattice design is then
numerically singular for at least one prior draw. The design found is not affected.

The best design of a problem is the one with the lowest `psi_I_log` among its five starts. This prints the best
start of every problem in the folder:

    python -c "import glob, json; R = [json.load(open(f)) for f in glob.glob('results_R512/start_*.json')]; P = sorted({(r['s'], r['tp'], r['dp']) for r in R}); [print(p, 'starts:', len(q), 'best: k =', min(q)[1], 'psi =', min(q)[0]) for p in P for q in [[(r['psi_I_log'], r['k']) for r in R if (r['s'], r['tp'], r['dp']) == p]]]"

Only two problems have all five starts in the list below: tp 3, dp 0 and tp 5, dp 0. The finished starts of the
other problems are not in this repository. You can compute them in the same way, for example with
`--tasks "10,5,2,4"`.

The folder `work/` inside the results folder holds temporary files and can be deleted when all jobs are done. If
there is a folder `results_R512_stuck/`, it holds short runs that got stuck at the beginning and were
repeated automatically with another seed.

## Will I get the same numbers?

All random seeds are fixed. On the same type of computer with the package versions in `requirements.txt`, you get
exactly the same design, for any N and any number of CPUs. On another type of processor, rounding differs in the
last digits. In a search of a million steps or more this can lead to a slightly different design.

## The 23 starts

tp is the prior on theta, given by theta0 and sigma_eta. dp is the prior on delta: dp 0 has delta0 = 0;
dp 2 has delta0 = 1 and sigma_delta = 0.5; dp 3 has delta0 = 1 and sigma_delta = 1. k is the number of the start,
0 to 4. The program sets the seeds itself.

| s | tp | dp | k | theta0 | sigma_eta | start seed | Halton seed |
|---|---|---|---|---|---|---|---|
| 10 | 2 | 0 | 2 | 1.0 | 0.15 | 7100202 | 20271142 |
| 10 | 3 | 0 | 0 | 1.0 | 0.6 | 7100300 | 20271152 |
| 10 | 3 | 0 | 1 | 1.0 | 0.6 | 7100301 | 20271152 |
| 10 | 3 | 0 | 2 | 1.0 | 0.6 | 7100302 | 20271152 |
| 10 | 3 | 0 | 3 | 1.0 | 0.6 | 7100303 | 20271152 |
| 10 | 3 | 0 | 4 | 1.0 | 0.6 | 7100304 | 20271152 |
| 10 | 3 | 2 | 3 | 1.0 | 0.6 | 7100323 | 20271154 |
| 10 | 3 | 3 | 3 | 1.0 | 0.6 | 7100333 | 20271155 |
| 10 | 3 | 3 | 4 | 1.0 | 0.6 | 7100334 | 20271155 |
| 10 | 4 | 0 | 0 | 1.3 | 0.15 | 7100400 | 20271162 |
| 10 | 4 | 0 | 3 | 1.3 | 0.15 | 7100403 | 20271162 |
| 10 | 4 | 0 | 4 | 1.3 | 0.15 | 7100404 | 20271162 |
| 10 | 5 | 0 | 0 | 1.3 | 0.6 | 7100500 | 20271172 |
| 10 | 5 | 0 | 1 | 1.3 | 0.6 | 7100501 | 20271172 |
| 10 | 5 | 0 | 2 | 1.3 | 0.6 | 7100502 | 20271172 |
| 10 | 5 | 0 | 3 | 1.3 | 0.6 | 7100503 | 20271172 |
| 10 | 5 | 0 | 4 | 1.3 | 0.6 | 7100504 | 20271172 |
| 10 | 5 | 2 | 0 | 1.3 | 0.6 | 7100520 | 20271174 |
| 10 | 5 | 2 | 1 | 1.3 | 0.6 | 7100521 | 20271174 |
| 10 | 5 | 2 | 2 | 1.3 | 0.6 | 7100522 | 20271174 |
| 10 | 5 | 2 | 3 | 1.3 | 0.6 | 7100523 | 20271174 |
| 10 | 5 | 3 | 2 | 1.3 | 0.6 | 7100532 | 20271175 |
| 10 | 5 | 3 | 3 | 1.3 | 0.6 | 7100533 | 20271175 |
