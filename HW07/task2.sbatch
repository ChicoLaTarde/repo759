#!/bin/bash -l
#SBATCH --job-name=hw07-reduce
#SBATCH --partition=instruction
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=task2-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load nvidia/cuda

build_dir=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/hw07-reduce.XXXXXX")
trap 'rm -rf -- "$build_dir"' EXIT
nvcc task2.cu reduce.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 \
    -o "$build_dir/task2"

for threads in 1 3 127 1024; do
    "$build_dir/task2" 2053 "$threads" >/dev/null
done

csv="task2-${SLURM_JOB_ID}.csv"
printf 'N,threads_per_block,time_ms\n' > "$csv"
for ((exponent = 10; exponent <= 30; ++exponent)); do
    n=$((1 << exponent))
    for threads in 1024 256; do
        output=$("$build_dir/task2" "$n" "$threads")
        printf '%d,%d,%s\n' "$n" "$threads" "${output##*$'\n'}" | tee -a "$csv"
    done
done
