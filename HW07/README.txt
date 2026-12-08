HW07: tiled matrix multiplication and first-add-during-load reduction

Files for the assignment:
  task1.cu, matmul.cu, task2.cu, reduce.cu
  matmul.cuh and reduce.cuh are unchanged copies of the supplied interfaces.

WINDOWS / POWERSHELL
Copy this whole HW07 folder to the root of your Windows repo759 checkout.
In PowerShell with nvcc available:

  cd "F:\OneDrive - UW-Madison\github\gitlab\ece759\repo759\HW07"
  .\test.ps1

The script initializes your known VS 2026 installation using MSVC 14.44 and
Windows SDK 10.0.26100.0 when that toolset is present. With a different Visual
Studio installation, start an appropriately configured Developer PowerShell.

Manual builds:
  nvcc task1.cu matmul.cu -std=c++17 -Xcompiler /O2 -Xcompiler /W4 -Xptxas -O3 -o task1.exe
  nvcc task2.cu reduce.cu -std=c++17 -Xcompiler /O2 -Xcompiler /W4 -Xptxas -O3 -o task2.exe

Examples:
  .\task1.exe 33 16
  .\task2.exe 1025 256
  .\task2.exe 2053 127

task1 prints nine lines: first element, last element, milliseconds for int,
then the same three lines for float, then double. It verifies every result
for n <= 64 and five selected results for larger matrices.
task2 prints two lines: sum and milliseconds. A separate CPU comparison
outside the timed interval checks correctness. No host arithmetic is used
by reduce() itself to produce the GPU result.
Successful runs do not add labels or verification messages to stdout.

Matrix block_dim is the SIDE LENGTH: 16 means 16x16 = 256 threads.
Reduction threads_per_block is the actual thread count: 256 means 256 threads.
Both programs accept partial tiles/blocks, and reduction accepts odd thread counts.
Random reduction input is reproducible within the same C++ library implementation.

EULER BENCHMARKS REQUIRED BY THE HANDOUT
Submit these from HW07, using sbatch rather than running on a login node:
  sbatch task1.sbatch
  sbatch task2.sbatch
The scripts load only nvidia/cuda, build with the handout's exact flags, and
write task1-JOBID.csv and task2-JOBID.csv. Matrix measurements cover n=2^5
through 2^14 and block_dim=8,16,32 for all three types. Reduction measurements
cover N=2^10 through 2^30 for 1024 and 256 threads/block.
Large matrix runs, especially double precision, belong on Euler rather than
an interactive Windows display GPU. They can be long-running kernels.

PLOTS
After obtaining actual CSV files, run on a machine with Python/matplotlib:
  python plot_timings.py --task1 task1-JOBID.csv --task2 task2-JOBID.csv
This creates task1.pdf and task2.pdf and prints the fastest measured tile
size for each type at n=16384. It does not invent missing measurements.

WRITTEN RESPONSES STILL REQUIRE YOUR MEASUREMENTS
Submit assignment7.txt (or another allowed format) and the plots to Canvas.
1(c): Report the fastest measured block_dim at n=16384; distinguish types
      if their fastest configurations differ. The scripts compare 8,16,32.
1(d): Compare actual int/float/double timings. Possible causes include
      arithmetic throughput, double's larger memory/shared-memory footprint,
      occupancy, and the particular GPU's FP64 capability.
1(e): HW06/task1-132459.csv records the best available naive result at
      n=16384 as 22010.804688 ms with 1024 threads/block. Compare this with
      the new FLOAT result on comparable Euler hardware. Tiling reuses each
      loaded element within a block, reducing repeated global-memory traffic,
      but adds shared-memory operations and barriers. Explain your measured result.
1(f): Run your HW02 mmul1 at n=16384 and record its time, or report >10 minutes
      ONLY if you actually observe that timeout. The old HW02/task3.cpp fixes
      n=1024 and runs other variants too, so it is not an n=16384 mmul1 result.
      Compare the CPU double result with the GPU double result. Timing scopes
      differ: the GPU event measurements exclude host setup and transfers
      where prefetch is supported. Windows managed-memory migration may be
      included because prefetch is not supported on every Windows driver model.

At n=16384 the three managed double matrices require 6 GiB in total.
N=2^30 reduction requires about 4 GiB for device input plus a small output
buffer at 256/1024 threads, and about 4 GiB of host memory for input.
GPU compilation, correctness runs, timing plots and comparisons must be
completed on your CUDA machine/Euler; this Mac has no CUDA GPU or nvcc.
