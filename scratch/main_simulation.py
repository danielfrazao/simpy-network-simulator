"""Wireless network simulation built on SimPy.

Behavior:
  * N nodes placed at random, STATIC positions inside a W x H area
  * A SimPy process samples the area coverage every TIME_STEP seconds

Usage:
    python scratch/main_simulation.py --nNodes=50 --simulIteration=1 --verbose=true
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

try:
    import simpy
except ImportError:  # use the SimPy source of this repository if not installed
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
    import simpy

from coverage import coverage_ratio
from node import Node, create_static_nodes


@dataclass(frozen=True)
class SimulationConfig:
    """Fixed scenario parameters (not exposed on the command line)."""

    area_width: float = 100.0  # m
    area_height: float = 100.0  # m
    sensing_radius: float = 10.0  # m
    sim_time: float = 100.0  # s
    time_step: float = 1.0  # s
    grid_resolution: float = 1.0  # m


@dataclass
class IterationResult:
    """Everything produced by one simulation iteration."""

    iteration: int
    nodes: list[Node]
    coverage_samples: list[tuple[float, float]] = field(default_factory=list)

    @property
    def mean_coverage(self) -> float:
        if not self.coverage_samples:
            return 0.0
        return sum(c for _, c in self.coverage_samples) / len(
            self.coverage_samples
        )


def str2bool(value: str) -> bool:
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', '1', 'yes', 'y'):
        return True
    if value.lower() in ('false', '0', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError(f'invalid boolean value: {value!r}')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='SimPy wireless base simulation')
    parser.add_argument('--nNodes', type=int, default=50, help='number of nodes')
    parser.add_argument(
        '--simulIteration', type=int, default=1, help='number of iterations'
    )
    parser.add_argument(
        '--verbose', type=str2bool, default=False, help='true/false'
    )
    parser.add_argument('--seed', type=int, default=42, help='base random seed')
    args = parser.parse_args(argv)

    if args.nNodes < 0:
        parser.error('--nNodes must be >= 0')
    if args.simulIteration < 1:
        parser.error('--simulIteration must be >= 1')
    return args


def coverage_monitor(env, nodes, config, samples, verbose):
    """SimPy process: sample coverage every ``config.time_step`` seconds."""
    while True:
        cov = coverage_ratio(
            nodes,
            config.sensing_radius,
            config.area_width,
            config.area_height,
            config.grid_resolution,
        )
        samples.append((env.now, cov))
        if verbose:
            print(f'  [t={env.now:6.1f}s] coverage = {cov * 100:6.2f}%')
        yield env.timeout(config.time_step)


def print_nodes(nodes: list[Node]) -> None:
    print('  Node positions (m):')
    for n in nodes:
        print(f'    node {n.node_id:3d}: x={n.x:7.2f}  y={n.y:7.2f}')


def run_iteration(
    iteration: int,
    n_nodes: int,
    seed: int,
    config: SimulationConfig | None = None,
    verbose: bool = False,
) -> IterationResult:
    """Run one independent simulation iteration."""
    config = config or SimulationConfig()
    rng = random.Random(seed + iteration)

    env = simpy.Environment()
    nodes = create_static_nodes(
        n_nodes, config.area_width, config.area_height, rng
    )
    result = IterationResult(iteration=iteration, nodes=nodes)

    if verbose:
        print(f'\n=== Iteration {iteration} (seed={seed + iteration}) ===')
        print_nodes(nodes)

    env.process(
        coverage_monitor(env, nodes, config, result.coverage_samples, verbose)
    )
    env.run(until=config.sim_time)
    return result


def main(argv: list[str] | None = None) -> list[IterationResult]:
    args = parse_args(argv)
    config = SimulationConfig()

    print(
        f'Simulation: nNodes={args.nNodes}, iterations={args.simulIteration}, '
        f'area={config.area_width:.0f}x{config.area_height:.0f} m, '
        f'sensing radius={config.sensing_radius:.0f} m, '
        f'time={config.sim_time:.0f} s'
    )

    results = [
        run_iteration(i, args.nNodes, args.seed, config, args.verbose)
        for i in range(args.simulIteration)
    ]

    print('\nSummary:')
    for r in results:
        print(f'  iteration {r.iteration}: mean coverage = {r.mean_coverage * 100:.2f}%')
    return results


if __name__ == '__main__':
    main()
