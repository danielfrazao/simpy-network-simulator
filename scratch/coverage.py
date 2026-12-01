"""Area coverage computation.

The area is sampled with a regular grid of points (cell centers).
A point is covered when at least one node is within ``sensing_radius``.
Coverage is the fraction of covered points, in the range [0, 1].
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from node import Node


def coverage_ratio(
    nodes: Sequence[Node],
    sensing_radius: float,
    width: float,
    height: float,
    resolution: float = 1.0,
) -> float:
    """Fraction of the area covered by the nodes (0.0 to 1.0)."""
    if sensing_radius < 0:
        raise ValueError('sensing_radius must be >= 0')
    if resolution <= 0:
        raise ValueError('resolution must be > 0')
    if not nodes:
        return 0.0

    xs = np.arange(resolution / 2, width, resolution)
    ys = np.arange(resolution / 2, height, resolution)
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])

    positions = np.array([n.position for n in nodes])
    covered = np.zeros(len(points), dtype=bool)
    radius_sq = sensing_radius**2
    for px, py in positions:
        covered |= (points[:, 0] - px) ** 2 + (points[:, 1] - py) ** 2 <= radius_sq

    return float(covered.mean())
