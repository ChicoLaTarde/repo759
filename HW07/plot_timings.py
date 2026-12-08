"""Create HW07 plots from measured CSVs; no performance data is synthesized."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task1", type=Path)
    parser.add_argument("--task2", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.task1 is None and args.task2 is None:
        parser.error("provide --task1 and/or --task2 CSV paths")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.task1:
        rows = read_csv(args.task1)
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = {"int": "tab:blue", "float": "tab:orange", "double": "tab:green"}
        styles = {8: ":", 16: "--", 32: "-"}
        for kind in ("int", "float", "double"):
            tiles = sorted({int(r["block_dim"]) for r in rows if r["type"] == kind})
            for tile in tiles:
                series = sorted(
                    ((int(r["n"]), float(r["time_ms"])) for r in rows
                     if r["type"] == kind and int(r["block_dim"]) == tile)
                )
                if series:
                    ax.plot(*zip(*series), marker="o", markersize=3,
                            color=colors[kind], linestyle=styles.get(tile, "-"),
                            label=f"{kind}, block_dim={tile}")
            largest = [r for r in rows if r["type"] == kind and int(r["n"]) == 2**14]
            if largest:
                best = min(largest, key=lambda r: float(r["time_ms"]))
                print(f"n=16384 {kind}: best measured block_dim={best['block_dim']}, "
                      f"time={best['time_ms']} ms")
        ax.set(xlabel="Matrix dimension n", ylabel="Time (ms)",
               title="HW07 tiled matrix multiplication")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(args.output_dir / "task1.pdf")
        plt.close(fig)

    if args.task2:
        rows = read_csv(args.task2)
        fig, ax = plt.subplots(figsize=(8, 5))
        for threads in sorted({int(r["threads_per_block"]) for r in rows}):
            series = sorted(
                ((int(r["N"]), float(r["time_ms"])) for r in rows
                 if int(r["threads_per_block"]) == threads)
            )
            ax.plot(*zip(*series), marker="o", markersize=3, label=f"{threads} threads/block")
        ax.set(xlabel="Array length N", ylabel="Time (ms)", title="HW07 parallel reduction")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output_dir / "task2.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
