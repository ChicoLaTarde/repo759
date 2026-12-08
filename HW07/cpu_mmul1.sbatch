#!/bin/bash -l
#SBATCH --job-name=hw07-cpu-mmul1
#SBATCH --partition=instruction
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --output=cpu-mmul1-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load nvidia/cuda

build_dir=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/hw07-cpu.XXXXXX")
trap 'rm -rf -- "$build_dir"' EXIT
# nvcc compiles these .cpp files as host C++; no GPU is requested or used.
nvcc cpu_mmul1.cpp ../Assignments/HW02/matmul.cpp -std=c++17 \
    -Xcompiler -O3 -Xcompiler -Wall -o "$build_dir/cpu_mmul1"

set +e
"$build_dir/cpu_mmul1" 16384
status=$?
set -e
if (( status == 124 )); then
    # The ten-minute computation limit is a valid measurement for question 1(f).
    exit 0
fi
exit "$status"
