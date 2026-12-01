"""Wireless IoT network simulation built on SimPy.

Behavior:
  * N nodes placed at random, STATIC positions inside a W x H area
  * Radio technology selectable with --radio (see the ``radio`` package):
      wifi  -> Wi-Fi HaLow (IEEE 802.11ah, TGah / 3GPP TR 36.814 based)
      5g    -> 5G NR (3GPP TR 38.901)
      nbiot -> NB-IoT (3GPP Rel-13, TR 36.942 / TR 45.820)
      ltem  -> LTE-M (3GPP Rel-13, TR 36.942 / TR 36.888)
  * A SimPy process samples the area coverage every TIME_STEP seconds
  * Optional network traffic (--traffic): nodes send packets to a
    gateway at the center through the MAC of the radio (CSMA/CA for
    Wi-Fi, uplink scheduler for cellular), with energy accounting
  * Optional settings file (--config) and result export (--output)

Usage:
    python scratch/main_simulation.py --nNodes=50 --simulIteration=1 --verbose=true
    python scratch/main_simulation.py --nNodes=50 --radio=5g --verbose=true
    python scratch/main_simulation.py --nNodes=50 --radio=nbiot --traffic=periodic
    python scratch/main_simulation.py --config=scratch/examples/config.json --output=results
"""

from __future__ import annotations

import argparse
import math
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
from mac.traffic import available_traffic_models
from metrics import MetricsCollector, aggregate_summaries, series_rows, write_csv, write_json
from network import Network
from node import Node, create_static_nodes
from radio import RadioProfile, available_radios, create_radio
from settings import Settings, SimulationConfig, load_settings

__all__ = ['IterationResult', 'SimulationConfig', 'main', 'parse_args', 'run_iteration']


@dataclass
class IterationResult:
    """Everything produced by one simulation iteration."""

    iteration: int
    nodes: list[Node]
    radio: RadioProfile
    coverage_samples: list[tuple[float, float]] = field(default_factory=list)
    network: Network | None = None
    metrics: MetricsCollector = field(default_factory=MetricsCollector)

    @property
    def mean_coverage(self) -> float:
        if not self.coverage_samples:
            return 0.0
        return sum(c for _, c in self.coverage_samples) / len(
            self.coverage_samples
        )

    def summary(self) -> dict:
        result = {'iteration': self.iteration, 'coverage_mean': self.mean_coverage}
        if self.network is not None:
            result.update(self.network.summary())
        return result


def str2bool(value: str) -> bool:
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', '1', 'yes', 'y'):
        return True
    if value.lower() in ('false', '0', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError(f'invalid boolean value: {value!r}')


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='SimPy wireless IoT base simulation')
    parser.add_argument('--nNodes', type=int, default=50, help='number of nodes')
    parser.add_argument(
        '--simulIteration', type=int, default=1, help='number of iterations'
    )
    parser.add_argument(
        '--verbose', type=str2bool, default=False, help='true/false'
    )
    parser.add_argument('--seed', type=int, default=42, help='base random seed')
    parser.add_argument(
        '--radio',
        type=str.lower,
        default=None,
        choices=available_radios(),
        help='radio technology (default: wifi, or the one in --config)',
    )
    parser.add_argument(
        '--traffic',
        type=str.lower,
        default=None,
        choices=available_traffic_models(),
        help='traffic model (default: none, or the one in --config)',
    )
    parser.add_argument('--config', type=Path, default=None, help='JSON/YAML settings file')
    parser.add_argument('--output', type=str, default=None, help='directory for result files')
    args = parser.parse_args(argv)

    if args.nNodes < 0:
        parser.error('--nNodes must be >= 0')
    if args.simulIteration < 1:
        parser.error('--simulIteration must be >= 1')
    if args.config is not None and not args.config.is_file():
        parser.error(f'--config file not found: {args.config}')
    return args


def resolve_settings(args: argparse.Namespace) -> Settings:
    """Settings file (if any) + command-line overrides."""
    settings = load_settings(args.config) if args.config else Settings()
    return settings.with_overrides(radio=args.radio, traffic=args.traffic, output=args.output)


def stream_rng(seed: int, iteration: int, stream: str) -> random.Random:
    """Independent, reproducible random stream for one purpose."""
    return random.Random(f'{seed}:{iteration}:{stream}')


def coverage_monitor(env, nodes, config, samples, verbose, metrics=None):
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
        if metrics is not None:
            metrics.record('coverage', env.now, cov)
        if verbose:
            print(f'  [t={env.now:6.1f}s] coverage = {cov * 100:6.2f}%')
        yield env.timeout(config.time_step)


def print_nodes(nodes: list[Node]) -> None:
    print('  Node positions (m):')
    for n in nodes:
        print(f'    node {n.node_id:3d}: x={n.x:7.2f}  y={n.y:7.2f}')


def print_rssi_sample(nodes: list[Node], radio: RadioProfile, rng) -> None:
    """Show RSSI from node 0 to the next few nodes."""
    if len(nodes) < 2:
        return
    print(f'  RSSI sample (node 0 -> others), {radio.describe()}:')
    for other in nodes[1:4]:
        d = nodes[0].distance_to(other)
        print(
            f'    0 -> {other.node_id:3d}: d={d:7.2f} m  '
            f'RSSI={radio.rssi_dbm(d, rng):7.2f} dBm'
        )


def print_network(network: Network) -> None:
    gw = network.gateway
    print(
        f'  Gateway {gw.node_id} at ({gw.x:.1f}, {gw.y:.1f}); '
        f'{network.reachable_nodes()}/{len(network.nodes)} nodes reachable; '
        f'traffic={network.traffic.name}'
    )


def run_iteration(
    iteration: int,
    n_nodes: int,
    seed: int,
    config: SimulationConfig | None = None,
    verbose: bool = False,
    radio: RadioProfile | None = None,
    settings: Settings | None = None,
) -> IterationResult:
    """Run one independent simulation iteration."""
    settings = settings or Settings()
    config = config or settings.simulation
    rng = random.Random(seed + iteration)  # node placement

    env = simpy.Environment()
    nodes = create_static_nodes(
        n_nodes, config.area_width, config.area_height, rng
    )
    radio = radio or create_radio(settings.radio.name, **settings.radio.params)
    result = IterationResult(iteration=iteration, nodes=nodes, radio=radio)

    if verbose:
        print(f'\n=== Iteration {iteration} (seed={seed + iteration}) ===')
        print_nodes(nodes)
        print_rssi_sample(nodes, radio, stream_rng(seed, iteration, 'rssi'))

    if settings.traffic.name != 'none':
        network_settings = settings
        if config is not settings.simulation:
            from dataclasses import replace  # noqa: PLC0415

            network_settings = replace(settings, simulation=config)
        result.network = Network(
            env,
            nodes,
            network_settings,
            stream_rng(seed, iteration, 'network'),
            metrics=result.metrics,
            radio=radio,
        )
        if verbose:
            print_network(result.network)

    env.process(
        coverage_monitor(
            env, nodes, config, result.coverage_samples, verbose, result.metrics
        )
    )
    env.run(until=config.sim_time)
    if result.network is not None:
        result.network.finalize()
    return result


def export_results(results: list[IterationResult], directory: str) -> None:
    out = Path(directory)
    for r in results:
        prefix = out / f'iteration_{r.iteration}'
        write_json(r.summary(), f'{prefix}_summary.json')
        write_csv(series_rows(r.metrics.series), f'{prefix}_series.csv')
        if r.network is not None:
            write_csv(r.metrics.per_node_rows(), f'{prefix}_nodes.csv')
    aggregate = aggregate_summaries([r.summary() for r in results])
    write_json(
        {k: {'mean': ci.mean, 'std': ci.std, 'ci95': ci.half_width, 'n': ci.n}
         for k, ci in aggregate.items()},
        out / 'aggregate.json',
    )


def _fmt(value, scale=1.0, unit='', digits=2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 'n/a'
    return f'{value * scale:.{digits}f}{unit}'


def print_summary(results: list[IterationResult]) -> None:
    print('\nSummary:')
    for r in results:
        line = f'  iteration {r.iteration}: mean coverage = {r.mean_coverage * 100:.2f}%'
        if r.network is not None:
            s = r.network.summary()
            line += (
                f' | PDR = {_fmt(s["pdr"], 100, "%")}'
                f' | delay = {_fmt(s["delay_mean_s"], 1000, " ms")}'
                f' | throughput = {_fmt(s["throughput_bps"], 1e-3, " kbps")}'
                f' | mean power = {_fmt(s["power_mean_mw"], 1, " mW")}'
            )
        print(line)

    if len(results) > 1:
        aggregate = aggregate_summaries([r.summary() for r in results])
        print('  mean over iterations (95% CI):')
        for key in ('coverage_mean', 'pdr', 'delay_mean_s', 'throughput_bps', 'power_mean_mw'):
            if key in aggregate:
                ci = aggregate[key]
                print(f'    {key}: {ci.mean:.4g} +/- {ci.half_width:.2g}')


def main(argv: list[str] | None = None) -> list[IterationResult]:
    args = parse_args(argv)
    settings = resolve_settings(args)
    config = settings.simulation
    radio = create_radio(settings.radio.name, **settings.radio.params)

    print(
        f'Simulation: nNodes={args.nNodes}, iterations={args.simulIteration}, '
        f'area={config.area_width:.0f}x{config.area_height:.0f} m, '
        f'sensing radius={config.sensing_radius:.0f} m, '
        f'time={config.sim_time:.0f} s'
    )
    print(f'Radio: {radio.describe()}')
    if settings.traffic.name != 'none':
        print(
            f'Traffic: {settings.traffic.name}, '
            f'power saving: {settings.energy.power_saving.name}'
        )

    results = [
        run_iteration(i, args.nNodes, args.seed, config, args.verbose, radio, settings)
        for i in range(args.simulIteration)
    ]

    print_summary(results)
    if settings.output.directory:
        export_results(results, settings.output.directory)
        print(f'\nResults written to {settings.output.directory}')
    return results


if __name__ == '__main__':
    main()
