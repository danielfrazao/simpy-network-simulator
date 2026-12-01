"""Node definition shared by all simulation scenarios.

Nodes are created at random positions inside the simulation area and,
in this base environment, they never move (static positioning).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class Node:
    """A wireless node with a 2D position (in meters)."""

    node_id: int
    x: float
    y: float

    @property
    def position(self) -> tuple[float, float]:
        return (self.x, self.y)

    def distance_to(self, other: Node) -> float:
        """Euclidean distance to another node, in meters."""
        return math.hypot(self.x - other.x, self.y - other.y)


def create_static_nodes(
    n_nodes: int, width: float, height: float, rng: random.Random
) -> list[Node]:
    """Create ``n_nodes`` nodes uniformly distributed inside the area.

    The ``rng`` argument makes the placement reproducible: the same seed
    always produces the same positions.
    """
    if n_nodes < 0:
        raise ValueError('n_nodes must be >= 0')
    if width <= 0 or height <= 0:
        raise ValueError('width and height must be > 0')

    return [
        Node(node_id=i, x=rng.uniform(0, width), y=rng.uniform(0, height))
        for i in range(n_nodes)
    ]
