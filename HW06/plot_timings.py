import argparse
import csv
import math
from pathlib import Path


def read_timings(paths, sizes):
    timings = {}
    for path in paths:
        with path.open(newline="") as source:
            for row in csv.DictReader(source):
                size = int(row["n"])
                block = int(row["threads_per_block"])
                time = float(row["time_ms"])
                if (size, block) in timings or not math.isfinite(time) or time <= 0:
                    raise ValueError(f"{path}: Duplicate or invalid timing for n={size}, threads={block}")
                timings[size, block] = time

    threads = sorted({threads for _, threads in timings}, reverse=True)
    if len(threads) != 2 or threads[0] != 1024:
        raise ValueError("Expected two block sizes, including 1024 threads per block")
    expected = {(size, block) for size in sizes for block in threads}
    missing = expected - timings.keys()
    if missing:
        details = ", ".join(f"n={size} with {block} threads per block"
                            for size, block in sorted(missing))
        raise ValueError(f"Missing {len(missing)} of {len(expected)} timing rows ({details})")
    if timings.keys() - expected:
        raise ValueError("Found measurements outside the required size sweep")
    return timings, threads


def main():
    parser = argparse.ArgumentParser(description="Plot HW06 Slurm timings.")
    parser.add_argument("task", choices=("task1", "task2"))
    parser.add_argument("csv", type=Path, nargs="+", help="CSV files covering one full sweep")
    args = parser.parse_args()

    if args.task == "task1":
        title = "Square matrix multiplication"
        size_label = "Matrix dimension n"
        exponents = range(5, 15)
        ticks = [5, 7, 9, 11, 13, 14]
    else:
        title = "1D stencil (radius 128)"
        size_label = "Image length n"
        exponents = range(10, 30)
        ticks = [10, 14, 18, 22, 26, 29]

    sizes = [2**exponent for exponent in exponents]
    try:
        timings, threads = read_timings(args.csv, sizes)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        parser.error("PDF rendering requires Matplotlib. Copy the CSV to a machine with Matplotlib.")

    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    for block, marker in zip(threads, ("o", "s")):
        ax.plot(sizes, [timings[size, block] for size in sizes], marker=marker,
                markersize=4, label=f"{block} threads per block")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([2**exponent for exponent in ticks], [f"$2^{{{e}}}$" for e in ticks])
    ax.set(title=title, xlabel=size_label, ylabel="Kernel time (ms)")
    ax.grid(visible=True, alpha=0.25)
    ax.legend()
    fig.savefig(f"{args.task}.pdf")


if __name__ == "__main__":
    main()
