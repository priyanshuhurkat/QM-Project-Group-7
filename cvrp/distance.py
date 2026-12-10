"""EUC_2D integer distances: d(i, j) = floor(sqrt((xi-xj)^2 + (yi-yj)^2) + 0.5).

The objective is the sum of these integer edge lengths over every route,
including the depot->first and last->depot legs.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def euc2d(a, b) -> int:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return int(math.floor(math.sqrt(dx * dx + dy * dy) + 0.5))


def distance_matrix(coords) -> np.ndarray:
    """Full integer distance matrix (int64), vectorised with numpy."""
    xy = np.asarray(coords, dtype=np.float64)
    dx = xy[:, 0][:, None] - xy[:, 0][None, :]
    dy = xy[:, 1][:, None] - xy[:, 1][None, :]
    return np.floor(np.sqrt(dx * dx + dy * dy) + 0.5).astype(np.int64)


def route_distance(route: Sequence[int], D) -> int:
    """Distance of a route given as internal customer indices (depot 0 implicit at both ends)."""
    d = 0
    prev = 0
    for c in route:
        d += D[prev][c]
        prev = c
    return d + D[prev][0]


def routes_distance(routes, D) -> int:
    return sum(route_distance(r, D) for r in routes if r)
