from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

# Data sourced from Table 4 of:
# "A Local-Neighborhood Information Based Overlapping Community Detection Algorithm
#  for Large-scale Complex Networks" (Cheng et al., IEEE/ACM TON)


@dataclass
class BenchmarkRecord:
    communities: float  # number of communities (absolute count)
    runtime_seconds: float


# helper to convert units
MINUTE = 60
HOUR = 3600

REAL_WORLD_DATA: Dict[str, Dict[str, BenchmarkRecord]] = {
    "Amazon": {
        "SCP": BenchmarkRecord(23_100, 34.513),
        "LFM": BenchmarkRecord(52_500, 23.1 * MINUTE),
        "LC": BenchmarkRecord(34_500, 42.1),
        "FOCS": BenchmarkRecord(21_100, 3.76),
        "NISE": BenchmarkRecord(27_800, 1.16 * HOUR),
        "OCLN": BenchmarkRecord(19_000, 2.6),
    },
    "DBLP": {
        "SCP": BenchmarkRecord(47_300, 32.525),
        "LFM": BenchmarkRecord(64_500, 24.2 * MINUTE),
        "LC": BenchmarkRecord(55_600, 128.7),
        "FOCS": BenchmarkRecord(24_200, 2.71),
        "NISE": BenchmarkRecord(26_500, 22.4 * MINUTE),
        "OCLN": BenchmarkRecord(28_600, 3.4),
    },
    "YouTube": {
        "SCP": BenchmarkRecord(7_400, 43.5 * MINUTE),
        "LFM": BenchmarkRecord(7_400, 10.6 * HOUR),
        "LC": BenchmarkRecord(200, 4.9 * HOUR),
        "FOCS": BenchmarkRecord(7_300, 1.1 * MINUTE),
        "NISE": BenchmarkRecord(30_500, 2.19 * HOUR),
        "OCLN": BenchmarkRecord(119_600, 3.2 * MINUTE),
    },
}


def make_line(ax, labels: List[str], values: List[float], title: str, ylabel: str):
    x = list(range(len(labels)))
    ax.plot(x, values, marker="o", color="#4f81bd")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.grid(which="both", axis="y", linestyle="--", alpha=0.4)


def plot_dataset(name: str, data: Dict[str, BenchmarkRecord], out_dir: Path):
    algorithms = list(data.keys())
    runtimes = [data[a].runtime_seconds for a in algorithms]
    communities = [data[a].communities for a in algorithms]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    make_line(
        axes[0],
        algorithms,
        runtimes,
        f"{name}: Runtime",
        "Seconds",
    )
    make_line(
        axes[1],
        algorithms,
        communities,
        f"{name}: #Communities",
        "Count",
    )
    fig.tight_layout()
    out_path = out_dir / f"{name.lower()}_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def compute_speedups(data: Dict[str, BenchmarkRecord]) -> Dict[str, float]:
    baseline = data["OCLN"].runtime_seconds
    speedups = {}
    for algo, record in data.items():
        if algo == "OCLN":
            continue
        speedups[algo] = record.runtime_seconds / baseline
    return speedups


def summarize_to_json(out_dir: Path):
    summary: Dict[str, Dict[str, float]] = {}
    for dataset, records in REAL_WORLD_DATA.items():
        summary[dataset] = compute_speedups(records)
    out_path = out_dir / "comparison_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return out_path


def main():
    out_dir = Path("comparison_outputs")
    out_dir.mkdir(exist_ok=True)

    generated = []
    for dataset, records in REAL_WORLD_DATA.items():
        generated.append(plot_dataset(dataset, records, out_dir))

    summary_path = summarize_to_json(out_dir)
    print("Generated comparison plots:")
    for path in generated:
        print(" -", path)
    print("Speedup summary saved to:", summary_path)
    print("All statistics derive from Table 4 of the OCLN paper.")


if __name__ == "__main__":
    main()


