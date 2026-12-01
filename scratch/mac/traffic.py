"""Application traffic generators (SimPy processes).

Each generator is a SimPy process that calls ``on_packet(src, size)``
whenever the node has a new packet. Available models:

  * ``periodic`` - fixed interval with optional uniform jitter and a
    random initial offset (avoids all nodes sending at t = 0)
  * ``poisson``  - exponential inter-arrival times (rate in packets/s)
  * ``tr45820``  - Mobile Autonomous Reporting (MAR) periodic traffic of
    3GPP TR 45.820 Annex E: report interval of 1 day (40 %), 2 h (40 %),
    1 h (15 %) or 30 min (5 %); payload Pareto with alpha = 2.5,
    minimum 20 bytes and cut-off 200 bytes.
  * ``none``     - no traffic
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

PacketCallback = Callable[[int, int], None]  # (src, size_bytes)

# TR 45.820 Annex E, MAR periodic: (interval in s, probability)
TR45820_INTERVALS = ((86400.0, 0.40), (7200.0, 0.40), (3600.0, 0.15), (1800.0, 0.05))


def pareto_bounded(rng: random.Random, alpha: float, minimum: float, cutoff: float) -> float:
    """Pareto sample truncated at ``cutoff`` (values above are clipped)."""
    if alpha <= 0 or minimum <= 0 or cutoff < minimum:
        raise ValueError('invalid Pareto parameters')
    u = 1.0 - rng.random()  # (0, 1]
    return min(minimum / u ** (1 / alpha), cutoff)


class TrafficModel(ABC):
    """Base class: one instance per node."""

    name = 'traffic'

    @abstractmethod
    def process(self, env, src: int, on_packet: PacketCallback, rng: random.Random):
        """SimPy generator producing the node's packets."""


@dataclass(frozen=True)
class NoTraffic(TrafficModel):
    name = 'none'

    def process(self, env, src, on_packet, rng):  # noqa: ARG002
        return
        yield  # pragma: no cover - makes this a generator


@dataclass(frozen=True)
class PeriodicTraffic(TrafficModel):
    interval_s: float = 10.0
    size_bytes: int = 50
    jitter_s: float = 0.0
    random_offset: bool = True

    name = 'periodic'

    def __post_init__(self):
        if self.interval_s <= 0:
            raise ValueError('interval must be > 0')
        if self.size_bytes <= 0:
            raise ValueError('size must be > 0')
        if not 0 <= self.jitter_s < self.interval_s:
            raise ValueError('jitter must be in [0, interval)')

    def process(self, env, src, on_packet, rng):
        if self.random_offset:
            yield env.timeout(rng.uniform(0, self.interval_s))
        while True:
            on_packet(src, self.size_bytes)
            wait = self.interval_s
            if self.jitter_s:
                wait += rng.uniform(-self.jitter_s, self.jitter_s)
            yield env.timeout(wait)


@dataclass(frozen=True)
class PoissonTraffic(TrafficModel):
    rate_pps: float = 0.1
    size_bytes: int = 50

    name = 'poisson'

    def __post_init__(self):
        if self.rate_pps <= 0:
            raise ValueError('rate must be > 0')
        if self.size_bytes <= 0:
            raise ValueError('size must be > 0')

    def process(self, env, src, on_packet, rng):
        while True:
            yield env.timeout(rng.expovariate(self.rate_pps))
            on_packet(src, self.size_bytes)


@dataclass(frozen=True)
class TR45820Traffic(TrafficModel):
    """MAR periodic traffic of 3GPP TR 45.820 Annex E.

    ``time_scale`` divides every interval, so a 100 s simulation can
    still show reports (e.g. time_scale=3600 turns 1 day into 24 s).
    """

    alpha: float = 2.5
    min_bytes: int = 20
    cutoff_bytes: int = 200
    time_scale: float = 1.0

    name = 'tr45820'

    def __post_init__(self):
        if self.time_scale <= 0:
            raise ValueError('time_scale must be > 0')
        if not 0 < self.min_bytes <= self.cutoff_bytes:
            raise ValueError('need 0 < min_bytes <= cutoff_bytes')

    @staticmethod
    def sample_interval_s(rng: random.Random) -> float:
        u = rng.random()
        acc = 0.0
        for interval, prob in TR45820_INTERVALS:
            acc += prob
            if u < acc:
                return interval
        return TR45820_INTERVALS[-1][0]

    def sample_size_bytes(self, rng: random.Random) -> int:
        return round(pareto_bounded(rng, self.alpha, self.min_bytes, self.cutoff_bytes))

    def process(self, env, src, on_packet, rng):
        interval = self.sample_interval_s(rng) / self.time_scale
        yield env.timeout(rng.uniform(0, interval))
        while True:
            on_packet(src, self.sample_size_bytes(rng))
            yield env.timeout(interval)


_MODELS = {
    'none': NoTraffic,
    'periodic': PeriodicTraffic,
    'poisson': PoissonTraffic,
    'tr45820': TR45820Traffic,
}


def available_traffic_models() -> list[str]:
    return sorted(_MODELS)


def create_traffic(name: str, **kwargs) -> TrafficModel:
    try:
        cls = _MODELS[name.lower()]
    except KeyError:
        raise ValueError(
            f'unknown traffic model {name!r}; available: {available_traffic_models()}'
        ) from None
    return cls(**kwargs)
