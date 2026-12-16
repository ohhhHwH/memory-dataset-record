# SPDX-License-Identifier: MulanPSL-2.0
"""Frontier extraction and greedy scoring adapted for GO2.

Source: https://github.com/syswonder/skill-explore-rbnx/blob/e30faa7fd850a4b03dcc9ec8b6d7f2cca801ff70/explore_skill/frontier.py
Upstream license included in LICENSE. Grid/cluster metadata reduced to the
fields used here. GO2 supplies reachable paths and clearance to the scorer.
"""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class FrontierCluster:
    centroid_xy: Tuple[float, float]
    size: int
    cell_indices: np.ndarray


def find_frontier_cells(g: np.ndarray) -> np.ndarray:
    """Return (N, 2) array of (cx, cy) for cells that are free AND
    have at least one unknown 4-neighbour. Vectorised via shifted
    masks to avoid per-cell python loops."""
    free    = (g == 0)
    unknown = (g == -1)

    # Pad unknown by 1 in each direction; OR them and intersect with free.
    has_unknown_neighbour = np.zeros_like(free, dtype=bool)
    has_unknown_neighbour[1:, :]   |= unknown[:-1, :]   # neighbour above
    has_unknown_neighbour[:-1, :]  |= unknown[1:, :]    # below
    has_unknown_neighbour[:, 1:]   |= unknown[:, :-1]   # left
    has_unknown_neighbour[:, :-1]  |= unknown[:, 1:]    # right

    frontier_mask = free & has_unknown_neighbour
    yy, xx = np.where(frontier_mask)
    return np.stack([xx, yy], axis=1)  # (N, 2) as (cx, cy)


def cluster_frontiers(cells: np.ndarray, min_size: int = 3,
                       max_link_cells: int = 2) -> List[FrontierCluster]:
    """Connected-components style clustering with 8-neighbour adjacency
    extended by `max_link_cells` (cells within this Chebyshev distance
    are merged into the same cluster). This is cheaper than a real
    DBSCAN since we already have integer grid coords.

    Drops clusters smaller than `min_size` cells — those are usually
    noise from boundary cells against partially-mapped obstacles.
    """
    if cells.size == 0:
        return []

    # Bucket into a sparse grid for fast neighbour lookup.
    cell_set = {(int(c[0]), int(c[1])): i for i, c in enumerate(cells)}
    parent = list(range(len(cells)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    r = max_link_cells
    for (cx, cy), idx in cell_set.items():
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx == 0 and dy == 0:
                    continue
                nb = (cx + dx, cy + dy)
                j = cell_set.get(nb)
                if j is not None:
                    union(idx, j)

    groups: dict[int, list[int]] = {}
    for i in range(len(cells)):
        groups.setdefault(find(i), []).append(i)

    clusters: List[FrontierCluster] = []
    for _, members in groups.items():
        if len(members) < min_size:
            continue
        member_arr = cells[members]
        # Centroid in world frame computed by caller (needs GridView);
        # here we just produce cell-space mean and let the caller
        # convert.
        clusters.append(FrontierCluster(
            centroid_xy=(float(member_arr[:, 0].mean()),
                         float(member_arr[:, 1].mean())),  # cell-space, will convert
            size=len(members),
            cell_indices=member_arr,
        ))
    return clusters


def anchor_cell(c: FrontierCluster) -> Tuple[int, int]:
    """Return the frontier cell of `c` closest to its cell-space mean.

    The mean of a curved or ring-shaped cluster can fall inside the
    unknown region or a wall it wraps around. Every member cell is
    known free by construction, so a frontier anchored on one is never
    in unknown space."""
    cells = c.cell_indices
    mx, my = c.centroid_xy
    d2 = (cells[:, 0] - mx) ** 2 + (cells[:, 1] - my) ** 2
    best = cells[int(np.argmin(d2))]
    return int(best[0]), int(best[1])


def greedy_score(cluster, travel, clearance, revisited=False):
    """score_clusters formula, with route length in place of straight-line cost."""
    penalty = 1.5 if revisited else 0.0
    preferred_clearance_m = 0.8
    room = min(clearance, preferred_clearance_m)
    return cluster.size / (travel + penalty + 1.0) * room / preferred_clearance_m
