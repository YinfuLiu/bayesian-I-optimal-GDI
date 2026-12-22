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

The 23 starts are listed in `remaining_tasks.txt`, one per line. You choose into how many terminals (or
computers) to split them. Each terminal gets its own part with `--part K --of N`. The starts are dealt out in
turn, so the parts are about the same size; with 3 terminals the parts have 8, 8 and 7 starts.

**Example: 3 terminals on one computer.** Open three terminals in this folder and run one line in each:

    python run_all_cpus.py --tasks-file remaining_tasks.txt --part 1 --of 3 --draw-workers auto
    python run_all_cpus.py --tasks-file remaining_tasks.txt --part 2 --of 3 --draw-workers auto
    python run_all_cpus.py --tasks-file remaining_tasks.txt --part 3 --of 3 --draw-workers auto

For N terminals, use `--of N` and `--part 1` to `--part N`. Other choices:

- **1 terminal:** `python run_all_cpus.py --tasks-file remaining_tasks.txt --draw-workers auto`
- **N computers:** run part K of N on computer K. Add `--workers C`, where C is that computer's number
  of CPUs; otherwise each computer uses only 1/N of its CPUs. Copy the result files into one folder at the
  end.
- **One start per terminal or computer:** use `--tasks "10,5,0,2"` instead of `--tasks-file`.

What the options do:

- On one computer, each of the N terminals uses 1/N of the CPUs. To set the number yourself, use
  `--workers C` (C = CPUs for this terminal).
- Each start runs as one process. When a part has fewer starts than CPUs, `--draw-workers auto` splits
  each start's 512 prior draws over the free CPUs (`parallel_criterion.py`). This gives the same results, only
  faster. On a Linux server with 16 dedicated cores, one s = 10 start took about 1-3 hours this way. With
  one CPU per start it takes about 4-17 hours.
- Finished starts are skipped. An interrupted terminal can be started again with the same line.
- Never give the same start to two terminals at the same time. With the same `--of N` and different
  `--part` numbers, this cannot happen.

## Output

There is one JSON file per start in `results_R512/`, for example `start_s10_tp5_dp0_k2.json`. It holds the
design, the criterion value psi, the comparison with the lattice benchmark, the number of iterations and the
reheating cycles.

A start whose first reheating cycle ends within 2000 iterations counts as stuck. It is rerun with seed
`start_seed + 1000000 * j` (`replaced_seed_j` in the result file). The stuck runs are kept in
`results_R512_stuck/`.

Wall times in these files are not comparable between starts: the starts share CPUs, which affects their
speed.
