"""Collection of simulation metrics.

Packet metrics (per node and global): generated, delivered, dropped by
reason, delay statistics and delivered throughput. Arbitrary time series
(e.g. coverage) can be recorded with ``record``.

Packet delivery ratio (PDR) = delivered / (delivered + dropped), where
packets dropped because the simulation ended are not counted.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

# two-sided 95 % Student t critical values for n - 1 degrees of freedom
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042}


def t_critical_95(dof: int) -> float:
    if dof < 1:
        raise ValueError('need at least 1 degree of freedom')
    if dof in _T95:
        return _T95[dof]
    if dof > 30:
        return 1.96
    lower = max(k for k in _T95 if k < dof)
    return _T95[lower]  # conservative (larger) value


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile, q in [0, 100]."""
    if not values:
        return math.nan
    if not 0 <= q <= 100:
        raise ValueError('q must be in [0, 100]')
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    low = math.floor(pos)
    high = math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


@dataclass(frozen=True)
class ConfidenceInterval:
    mean: float
    std: float
    half_width: float
    n: int

    @property
    def low(self) -> float:
        return self.mean - self.half_width

    @property
    def high(self) -> float:
        return self.mean + self.half_width


def confidence_interval_95(values: Iterable[float]) -> ConfidenceInterval:
    data = [v for v in values if not math.isnan(v)]
    if not data:
        return ConfidenceInterval(math.nan, math.nan, math.nan, 0)
    if len(data) == 1:
        return ConfidenceInterval(data[0], 0.0, 0.0, 1)
    mean = statistics.fmean(data)
    std = statistics.stdev(data)
    half = t_critical_95(len(data) - 1) * std / math.sqrt(len(data))
    return ConfidenceInterval(mean, std, half, len(data))


@dataclass
class NodeStats:
    generated: int = 0
    delivered: int = 0
    dropped: int = 0
    bytes_delivered: int = 0
    attempts: int = 0
    delays: list = field(default_factory=list)


class MetricsCollector:
    def __init__(self):
        self.nodes: dict[int, NodeStats] = defaultdict(NodeStats)
        self.drop_reasons: Counter = Counter()
        self.series: dict[str, list[tuple[float, float]]] = defaultdict(list)
        self.extra: dict[str, float] = {}

    # ---- packet events -------------------------------------------
    def on_generated(self, packet) -> None:
        self.nodes[packet.src].generated += 1

    def on_delivered(self, packet) -> None:
        stats = self.nodes[packet.src]
        stats.delivered += 1
        stats.bytes_delivered += packet.size_bytes
        stats.attempts += packet.attempts
        stats.delays.append(packet.delay)

    def on_dropped(self, packet, reason: str) -> None:
        self.nodes[packet.src].dropped += 1
        self.drop_reasons[reason] += 1

    # ---- time series ---------------------------------------------
    def record(self, name: str, time: float, value: float) -> None:
        self.series[name].append((time, value))

    def series_mean(self, name: str) -> float:
        values = [v for _, v in self.series.get(name, [])]
        return statistics.fmean(values) if values else math.nan

    # ---- aggregates ----------------------------------------------
    @property
    def generated(self) -> int:
        return sum(s.generated for s in self.nodes.values())

    @property
    def delivered(self) -> int:
        return sum(s.delivered for s in self.nodes.values())

    @property
    def dropped(self) -> int:
        return sum(s.dropped for s in self.nodes.values())

    def all_delays(self) -> list[float]:
        return [d for s in self.nodes.values() for d in s.delays]

    def packet_delivery_ratio(self) -> float:
        finished = self.delivered + self.dropped - self.drop_reasons['sim_end']
        return self.delivered / finished if finished else math.nan

    def summary(self, duration_s: float) -> dict:
        if duration_s <= 0:
            raise ValueError('duration must be > 0')
        delays = self.all_delays()
        delivered_bytes = sum(s.bytes_delivered for s in self.nodes.values())
        attempts = sum(s.attempts for s in self.nodes.values())
        result = {
            'generated': self.generated,
            'delivered': self.delivered,
            'dropped': self.dropped,
            'pdr': self.packet_delivery_ratio(),
            'throughput_bps': 8 * delivered_bytes / duration_s,
            'delay_mean_s': statistics.fmean(delays) if delays else math.nan,
            'delay_p50_s': percentile(delays, 50),
            'delay_p95_s': percentile(delays, 95),
            'delay_max_s': max(delays) if delays else math.nan,
            'attempts_per_delivery': attempts / self.delivered if self.delivered else math.nan,
        }
        for reason, count in sorted(self.drop_reasons.items()):
            result[f'dropped_{reason}'] = count
        for name in sorted(self.series):
            result[f'{name}_mean'] = self.series_mean(name)
        result.update(self.extra)
        return result

    def per_node_rows(self) -> list[dict]:
        rows = []
        for node_id in sorted(self.nodes):
            s = self.nodes[node_id]
            finished = s.delivered + s.dropped
            rows.append({
                'node_id': node_id,
                'generated': s.generated,
                'delivered': s.delivered,
                'dropped': s.dropped,
                'pdr': s.delivered / finished if finished else math.nan,
                'bytes_delivered': s.bytes_delivered,
                'delay_mean_s': statistics.fmean(s.delays) if s.delays else math.nan,
            })
        return rows


def aggregate_summaries(summaries: Sequence[dict]) -> dict[str, ConfidenceInterval]:
    """Mean and 95 % confidence interval of each numeric field."""
    keys = sorted({k for s in summaries for k, v in s.items() if isinstance(v, (int, float))})
    return {
        k: confidence_interval_95(
            float(s[k]) for s in summaries if isinstance(s.get(k), (int, float))
        )
        for k in keys
    }
