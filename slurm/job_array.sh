#!/bin/bash
# SLURM job array: computes the starts in remaining_tasks.txt, split over PARTS jobs. See REMAINING.md.
# Submit from the main folder of this repository:   sbatch slurm/job_array.sh
#
# Change these lines to what you want and what your cluster allows. --array must be 1-PARTS.
#SBATCH --array=1-4
#SBATCH --cpus-per-task=24
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --job-name=gdi
#SBATCH --output=gdi_part%a_%A.log
PARTS=4

# If your cluster provides Python through modules, load it here, e.g.   module load Python/3.13
source venv/bin/activate || exit 1

python run_all_cpus.py --tasks-file remaining_tasks.txt --part "$SLURM_ARRAY_TASK_ID" --of "$PARTS" --draw-workers auto
