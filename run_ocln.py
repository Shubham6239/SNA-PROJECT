from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ocln import (
    OCLNConfig,
    OCLNDetector,
    load_edge_list,
    load_ground_truth,
    membership_from_communities,
    omega_index,
    summarize_communities,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the OCLN overlapping community detection algorithm."
    )
    parser.add_argument(
        "--edges",
        type=Path,
        default=Path("lfr_1000_edges.csv"),
        help="Path to the CSV file containing an undirected edge list.",
    )
    parser.add_argument(
        "--truth",
        type=Path,
        default=Path("lfr_1000_communities.csv"),
        help="Optional path to ground-truth overlapping communities.",
    )
    parser.add_argument(
        "--p",
        type=float,
        default=4.0,
        help="Local neighborhood expansion parameter (paper recommends 4).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.2,
        help="Belonging coefficient threshold (paper recommends 0.2).",
    )
    parser.add_argument(
        "--communities_out",
        type=Path,
        default=Path("ocln_predicted_communities.csv"),
        help="Destination CSV for detected communities.",
    )
    parser.add_argument(
        "--summary_out",
        type=Path,
        default=Path("ocln_summary.json"),
        help="Destination JSON file for run metadata.",
    )
    return parser.parse_args()


def save_communities(path: Path, communities):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["community_id", "node"])
        for cid, community in enumerate(communities):
            for node in sorted(community):
                writer.writerow([cid, node])


def main():
    args = parse_args()
    adjacency = load_edge_list(args.edges)
    detector = OCLNDetector(adjacency, OCLNConfig(p=args.p, beta=args.beta))
    communities = detector.detect()
    save_communities(args.communities_out, communities)

    summary = summarize_communities(communities)
    predicted_membership = membership_from_communities(communities)

    if args.truth.exists():
        truth_membership = load_ground_truth(args.truth)
        summary["omega_index"] = omega_index(truth_membership, predicted_membership)
    else:
        summary["omega_index"] = None

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== OCLN run complete ===")
    print(json.dumps(summary, indent=2))
    print(f"Communities saved to: {args.communities_out}")
    print(f"Summary saved to: {args.summary_out}")


if __name__ == "__main__":
    main()


