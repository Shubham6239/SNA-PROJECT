from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


Adjacency = Dict[int, Set[int]]
Membership = Dict[int, Set[int]]


def load_edge_list(path: Path) -> Adjacency:
    """Load an undirected graph from a CSV edge list."""
    adjacency: Adjacency = defaultdict(set)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        has_header = header and not header[0].isdigit()
        if not has_header and header:
            # First row is data, rewind handling.
            source, target = map(int, header)
            adjacency[source].add(target)
            adjacency[target].add(source)
        for row in reader:
            if not row:
                continue
            source, target = map(int, row[:2])
            adjacency[source].add(target)
            adjacency[target].add(source)
    # Ensure nodes with zero degree are included if mentioned once.
    for node in list(adjacency.keys()):
        adjacency[node]  # touch key
    return adjacency


def load_ground_truth(path: Path) -> Membership:
    """Load overlapping ground-truth communities from CSV."""
    memberships: Membership = defaultdict(set)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        has_header = header and not header[0].isdigit()
        if not has_header and header:
            node, community = map(int, header)
            memberships[node].add(community)
        for row in reader:
            if not row:
                continue
            node, community = map(int, row[:2])
            memberships[node].add(community)
    return memberships


@dataclass
class OCLNConfig:
    p: float = 4.0
    beta: float = 0.2


class OCLNDetector:
    """Implementation of OCLN per Cheng et al. (IEEE/ACM TON)."""

    def __init__(self, adjacency: Adjacency, config: Optional[OCLNConfig] = None):
        self.graph = adjacency
        self.config = config or OCLNConfig()
        self.degrees = {node: len(neigh) for node, neigh in adjacency.items()}

    def detect(self) -> List[Set[int]]:
        communities: List[Set[int]] = []
        remaining = set(self.graph.keys())

        while remaining:
            core = max(remaining, key=lambda node: self.degrees.get(node, 0))
            initial = self._initialize_community(core)
            if not initial:
                initial = {core}
            expanded = self._expand_community(initial, core)
            filtered = self._filter_community(expanded)

            if not filtered:
                filtered = {core}

            communities.append(filtered)
            remaining -= filtered
        return communities

    def _initialize_community(self, core: int) -> Set[int]:
        initial = {core}
        initial.update(self.graph.get(core, set()))
        changed = True
        while changed:
            changed = False
            for node in list(initial):
                internal = len(self.graph[node] & initial)
                external = self.degrees.get(node, 0) - internal
                if internal < external:
                    initial.remove(node)
                    changed = True
        return initial

    def _expand_community(self, initial: Set[int], core: int) -> Set[int]:
        expand_c = set(initial)
        new_added = set(initial - {core})
        p = self.config.p

        while new_added:
            candidate: Set[int] = set()
            for node in new_added:
                candidate.update(self.graph.get(node, set()))

            added: Set[int] = set()
            for node in candidate:
                if node in expand_c:
                    continue
                dv_int = len(self.graph.get(node, set()) & new_added)
                if dv_int == 0:
                    continue
                dv_ext = self.degrees.get(node, 0) - dv_int
                delta = dv_int - (dv_ext / p)
                if delta > 0:
                    added.add(node)

            if not added:
                break

            expand_c.update(added)
            new_added = added

        return expand_c

    def _filter_community(self, expanded: Set[int]) -> Set[int]:
        beta = self.config.beta
        filtered: Set[int] = set()

        for node in expanded:
            neighbors = self.graph.get(node, set())
            if not neighbors:
                filtered.add(node)
                continue

            neighbor_subset = neighbors & expanded
            if not neighbor_subset:
                filtered.add(node)
                continue

            bcoef = 0.0
            for nb in neighbor_subset:
                degree_nb = len(self.graph.get(nb, set()))
                if degree_nb == 0:
                    continue
                internal_nb = len(self.graph[nb] & expanded)
                bcoef += internal_nb / degree_nb

            bcoef /= max(len(neighbors), 1)
            if bcoef > beta:
                filtered.add(node)

        return filtered


def membership_from_communities(communities: Sequence[Set[int]]) -> Membership:
    membership: Membership = defaultdict(set)
    for cid, community in enumerate(communities):
        for node in community:
            membership[node].add(cid)
    return membership


def omega_index(truth: Membership, predicted: Membership) -> float:
    """Compute the Omega Index between two overlapping covers."""
    nodes = sorted(set(truth.keys()) | set(predicted.keys()))
    n = len(nodes)
    if n < 2:
        return 1.0

    def shared_counts(membership: Membership) -> Dict[int, int]:
        count: Dict[int, int] = defaultdict(int)
        for i in range(n):
            for j in range(i + 1, n):
                shared = len(membership.get(nodes[i], set()) & membership.get(nodes[j], set()))
                count[shared] += 1
        return count

    pair_total = n * (n - 1) // 2
    gt_counts = shared_counts(truth)
    pred_counts = shared_counts(predicted)

    observed = 0
    for i in range(n):
        for j in range(i + 1, n):
            shared_truth = len(truth.get(nodes[i], set()) & truth.get(nodes[j], set()))
            shared_pred = len(predicted.get(nodes[i], set()) & predicted.get(nodes[j], set()))
            if shared_truth == shared_pred:
                observed += 1

    observed /= pair_total

    expected = 0.0
    for k in set(gt_counts) | set(pred_counts):
        expected += (gt_counts.get(k, 0) / pair_total) * (pred_counts.get(k, 0) / pair_total)

    if expected == 1.0:
        return 1.0

    return (observed - expected) / (1 - expected)


def summarize_communities(communities: Sequence[Set[int]]) -> Dict[str, float]:
    sizes = [len(c) for c in communities if c]
    if not sizes:
        return {"num_communities": 0, "min_size": 0, "max_size": 0, "avg_size": 0.0}
    return {
        "num_communities": len(sizes),
        "min_size": min(sizes),
        "max_size": max(sizes),
        "avg_size": sum(sizes) / len(sizes),
    }


