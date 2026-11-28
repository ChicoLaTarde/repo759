import argparse
import csv
import math
from pathlib import Path


def read_timings(path, sizes):
    timings = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            key = (int(row["n"]), int(row["threads_per_block"]))
            time = float(row["time_ms"])
            if key in timings or not math.isfinite(time) or time <= 0:
                raise ValueError(f"Duplicate or invalid timing for n={key[0]}, threads={key[1]}")
            timings[key] = time

    threads = sorted({threads for _, threads in timings}, reverse=True)
    if len(threads) != 2 or threads[0] != 1024:
        raise ValueError("Expected two block sizes, including 1024 threads per block")
    if set(timings) != {(size, block) for size in sizes for block in threads}:
        raise ValueError("Expected a complete size sweep for both block sizes")
    return timings, threads


def main():
    parser = argparse.ArgumentParser(description="Plot an HW06 Slurm timing CSV.")
    parser.add_argument("task", choices=("task1", "task2"))
    parser.add_argument("csv", type=Path)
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
        parser.error(f"{args.csv}: {error}")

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
