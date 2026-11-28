#!/bin/bash -l
#SBATCH --job-name=hw06-task2
#SBATCH --partition=instruction
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=task2-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load nvidia/cuda

build_dir=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/hw06-task2.XXXXXX")
trap 'rm -rf -- "$build_dir"' EXIT
nvcc task2.cu stencil.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 \
    -o "$build_dir/task2"

csv="task2-${SLURM_JOB_ID}.csv"
printf 'n,threads_per_block,time_ms\n' | tee "$csv"
for ((exponent = 10; exponent <= 29; ++exponent)); do
    n=$((1 << exponent))
    for threads in 1024 512; do
        output=$("$build_dir/task2" "$n" 128 "$threads")
        printf '%d,%d,%s\n' "$n" "$threads" "${output##*$'\n'}" | tee -a "$csv"
    done
done
