"""Tests of the base environment (use them as a model for new tests)."""

import math
import random

import pytest
from coverage import coverage_ratio
from main_simulation import SimulationConfig, parse_args, run_iteration
from node import Node, create_static_nodes


def test_nodes_are_inside_area():
    nodes = create_static_nodes(200, 100, 50, random.Random(1))
    assert len(nodes) == 200
    assert all(0 <= n.x <= 100 and 0 <= n.y <= 50 for n in nodes)


def test_same_seed_gives_same_positions():
    a = create_static_nodes(10, 100, 100, random.Random(7))
    b = create_static_nodes(10, 100, 100, random.Random(7))
    assert [n.position for n in a] == [n.position for n in b]


def test_single_node_coverage_matches_circle_area():
    node = Node(0, 50, 50)
    cov = coverage_ratio([node], 10, 100, 100, resolution=0.5)
    assert cov == pytest.approx(math.pi * 10**2 / (100 * 100), rel=0.02)


def test_static_nodes_keep_coverage_constant():
    config = SimulationConfig(sim_time=10)
    result = run_iteration(0, n_nodes=20, seed=42, config=config)
    values = {c for _, c in result.coverage_samples}
    assert len(result.coverage_samples) == 10
    assert len(values) == 1


def test_command_line_arguments():
    args = parse_args(['--nNodes=50', '--simulIteration=2', '--verbose=true'])
    assert (args.nNodes, args.simulIteration, args.verbose) == (50, 2, True)


def test_invalid_command_line_values():
    with pytest.raises(SystemExit):
        parse_args(['--nNodes=-1'])
    with pytest.raises(SystemExit):
        parse_args(['--simulIteration=0'])
    with pytest.raises(SystemExit):
        parse_args(['--verbose=maybe'])
