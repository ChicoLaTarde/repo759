#!/bin/bash -l
#SBATCH --job-name=hw07-matmul
#SBATCH --partition=instruction
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=task1-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load nvidia/cuda

build_dir=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/hw07-matmul.XXXXXX")
trap 'rm -rf -- "$build_dir"' EXIT
nvcc task1.cu matmul.cu -Xcompiler -O3 -Xcompiler -Wall -Xptxas -O3 -std=c++17 \
    -o "$build_dir/task1"

# Exercise edges before collecting the required measurements.
for tile in 3 16 32; do
    "$build_dir/task1" 17 "$tile" >/dev/null
done

csv="task1-${SLURM_JOB_ID}.csv"
printf 'n,block_dim,type,time_ms\n' > "$csv"
for ((exponent = 5; exponent <= 14; ++exponent)); do
    n=$((1 << exponent))
    for tile in 8 16 32; do
        output=$("$build_dir/task1" "$n" "$tile")
        mapfile -t result <<< "$output"
        if (( ${#result[@]} != 9 )); then
            printf 'task1 failed for n=%d block_dim=%d\n' "$n" "$tile" >&2
            exit 1
        fi
        printf '%d,%d,int,%s\n' "$n" "$tile" "${result[2]}" | tee -a "$csv"
        printf '%d,%d,float,%s\n' "$n" "$tile" "${result[5]}" | tee -a "$csv"
        printf '%d,%d,double,%s\n' "$n" "$tile" "${result[8]}" | tee -a "$csv"
    done
done
