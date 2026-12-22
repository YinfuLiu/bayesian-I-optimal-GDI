# Starts still to compute

Of the 450 starts (see *Problems* in `README.md`), 427 are finished. The 23 below, all with s = 10 species,
are not finished yet. Everything needed to compute them is in this repository. The seeds are fixed, so
anyone who runs these commands gets the same designs and criterion values.

## The 23 starts

tp is the theta prior, dp the delta prior (see `README.md`), k the start number (0-4).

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

The seeds are computed by `run_adaptive.start_seed(s, tp, dp, k)` and `run_adaptive.halton_seed(s, tp, dp)`.
You do not need to enter them yourself.

## How to compute them

    pip install -r requirements.txt

**One computer, all 23 at once.** Each start uses one CPU, and the starts run side by side:

    python run_all_cpus.py --tasks "10,2,0,2;10,3,0,0;10,3,0,1;10,3,0,2;10,3,0,3;10,3,0,4;10,3,2,3;10,3,3,3;10,3,3,4;10,4,0,0;10,4,0,3;10,4,0,4;10,5,0,0;10,5,0,1;10,5,0,2;10,5,0,3;10,5,0,4;10,5,2,0;10,5,2,1;10,5,2,2;10,5,2,3;10,5,3,2;10,5,3,3"

With fewer than 23 CPUs, the remaining starts wait in a queue. On one core of a Linux server a start takes about 4-17 hours
for s = 10, depending on the start.

**Several computers, one start each.** Split each start's 512 prior draws over several processes. The
result is the same as with one process, only faster:

    python run_all_cpus.py --tasks "10,5,0,2" --draw-workers 15

This uses 16 CPUs (15 workers + 1 main process). On a Linux server with 16 dedicated cores, s = 10 starts
took about 1-3 hours each this way.

The two ways give the same results. Finished starts are skipped, so an interrupted run can be started
again with the same command.

## Output

There is one JSON file per start in `results_R512/`, for example `start_s10_tp5_dp0_k2.json`. It holds the
design, the criterion value psi, the comparison with the lattice benchmark, the number of iterations and the
reheating cycles.

A start whose first reheating cycle ends within 2000 iterations counts as stuck. It is rerun with seed
`start_seed + 1000000 * j` (`replaced_seed_j` in the result file). The stuck runs are kept in
`results_R512_stuck/`.

Wall times in these files are not comparable between starts: the starts share CPUs, which affects their
speed.
