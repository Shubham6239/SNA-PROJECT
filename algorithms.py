from __future__ import annotations

import itertools
from collections import Counter, defaultdict, deque
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import networkx as nx

from ocln import OCLNConfig, OCLNDetector, membership_from_communities


CommunityList = List[Set[int]]


def graph_from_adjacency(adjacency: Dict[int, Set[int]]) -> nx.Graph:
    g = nx.Graph()
    for node, neighbors in adjacency.items():
        for neighbor in neighbors:
            g.add_edge(node, neighbor)
    return g


def run_ocln(adjacency: Dict[int, Set[int]], p: float = 4.0, beta: float = 0.2) -> CommunityList:
    detector = OCLNDetector(adjacency, OCLNConfig(p=p, beta=beta))
    return detector.detect()


def run_scp(g: nx.Graph, k: int = 4) -> CommunityList:
    cliques = [set(clique) for clique in nx.find_cliques(g) if len(clique) >= k]
    if not cliques:
        return []
    clique_graph = nx.Graph()
    for idx, clique in enumerate(cliques):
        clique_graph.add_node(idx)
    for i in range(len(cliques)):
        for j in range(i + 1, len(cliques)):
            if len(cliques[i].intersection(cliques[j])) >= k - 1:
                clique_graph.add_edge(i, j)
    communities: CommunityList = []
    for component in nx.connected_components(clique_graph):
        nodes = set()
        for clique_idx in component:
            nodes.update(cliques[clique_idx])
        if nodes:
            communities.append(nodes)
    return communities


def _fitness(g: nx.Graph, community: Set[int], alpha: float = 1.0) -> float:
    if not community:
        return 0.0
    k_in = 0
    k_out = 0
    for node in community:
        neighbors = set(g.neighbors(node))
        internal = len(neighbors & community)
        external = len(neighbors - community)
        k_in += internal
        k_out += external
    if (k_in + k_out) == 0:
        return 0.0
    return k_in / ((k_in + k_out) ** alpha)


def run_lfm(g: nx.Graph, alpha: float = 1.0) -> CommunityList:
    remaining = set(g.nodes())
    communities: CommunityList = []
    while remaining:
        seed = max(remaining, key=lambda n: g.degree(n))
        community = {seed}
        improved = True
        while improved:
            improved = False
            boundary_nodes = set()
            for node in community:
                boundary_nodes.update(set(g.neighbors(node)) - community)
            best_gain = 0.0
            best_node = None
            current_fitness = _fitness(g, community, alpha)
            for node in boundary_nodes:
                candidate = set(community)
                candidate.add(node)
                fit = _fitness(g, candidate, alpha)
                gain = fit - current_fitness
                if gain > best_gain:
                    best_gain = gain
                    best_node = node
            if best_node is not None and best_gain > 0:
                community.add(best_node)
                improved = True
                changed = True
                while changed and len(community) > 1:
                    changed = False
                    for node in list(community):
                        if node == seed and len(community) == 1:
                            continue
                        candidate = set(community)
                        candidate.remove(node)
                        if _fitness(g, candidate, alpha) > _fitness(g, community, alpha):
                            community.remove(node)
                            changed = True
                            break
        communities.append(set(community))
        remaining -= community
    return communities


def _edge_signature(edge: Tuple[int, int]) -> Tuple[int, int]:
    return tuple(sorted(edge))


def run_link_community(g: nx.Graph, threshold: float = 0.2) -> CommunityList:
    if g.number_of_edges() == 0:
        return []
    edge_list = [tuple(sorted(edge)) for edge in g.edges()]
    edge_sets = {}
    for edge in edge_list:
        u, v = edge
        neighbors = set(g.neighbors(u)) | {u}
        neighbors |= set(g.neighbors(v)) | {v}
        edge_sets[edge] = neighbors
    similarity_graph = nx.Graph()
    for idx, edge in enumerate(edge_list):
        similarity_graph.add_node(idx)
    for i in range(len(edge_list)):
        for j in range(i + 1, len(edge_list)):
            edge_i = edge_list[i]
            edge_j = edge_list[j]
            if len(set(edge_i).intersection(edge_j)) == 0:
                continue
            set_i = edge_sets[edge_i]
            set_j = edge_sets[edge_j]
            union = len(set_i | set_j)
            if union == 0:
                continue
            sim = len(set_i & set_j) / union
            if sim >= threshold:
                similarity_graph.add_edge(i, j)
    communities: CommunityList = []
    for component in nx.connected_components(similarity_graph):
        nodes = set()
        for edge_idx in component:
            nodes.update(edge_list[edge_idx])
        if nodes:
            communities.append(nodes)
    return communities


def run_focs(g: nx.Graph, k: int = 2, overlap_threshold: float = 0.6) -> CommunityList:
    """Simplified FOCS-style search based on high-degree seeds and local BFS expansions."""
    seeds = sorted(g.nodes(), key=lambda n: g.degree(n), reverse=True)
    node_memberships: Dict[int, int] = Counter()
    communities: CommunityList = []
    for seed in seeds:
        if g.degree(seed) == 0:
            continue
        community = {seed}
        frontier = deque(sorted(g.neighbors(seed), key=lambda n: g.degree(n), reverse=True))
        while frontier:
            node = frontier.popleft()
            if node in community:
                continue
            internal_links = len(set(g.neighbors(node)) & community)
            if internal_links >= k:
                community.add(node)
                for nb in g.neighbors(node):
                    if nb not in community:
                        frontier.append(nb)
        if len(community) > 1:
            overlap = sum(node_memberships[n] for n in community) / len(community)
            if overlap <= overlap_threshold * seeds.index(seed):
                for node in community:
                    node_memberships[node] += 1
                communities.append(community)
    return communities


def run_nise(g: nx.Graph, radius: int = 2) -> CommunityList:
    """Approximate NISE using spread-hub seeding and neighborhood-inflated expansion."""
    remaining = set(g.nodes())
    communities: CommunityList = []
    while remaining:
        core = max(remaining, key=lambda n: g.degree(n))
        visited = {core}
        frontier = deque([(core, 0)])
        community = {core}
        while frontier:
            node, dist = frontier.popleft()
            if dist >= radius:
                continue
            for nb in g.neighbors(node):
                if nb in visited:
                    continue
                visited.add(nb)
                frontier.append((nb, dist + 1))
                local_density = len(set(g.neighbors(nb)) & community) / max(g.degree(nb), 1)
                if local_density >= 0.3:
                    community.add(nb)
        communities.append(community)
        remaining -= community
    return communities


def ensure_cover(communities: CommunityList, nodes: Iterable[int]) -> CommunityList:
    covered = set(itertools.chain.from_iterable(communities))
    missing = set(nodes) - covered
    for node in missing:
        communities.append({node})
    return communities


