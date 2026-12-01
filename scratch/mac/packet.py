"""Packet representation shared by all MAC protocols."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

DROP_REASONS = (
    'queue_full',     # MAC queue overflow
    'retry_limit',    # too many failed transmission attempts
    'no_coverage',    # receiver unreachable (below sensitivity / MCL)
    'battery',        # node battery depleted
    'sim_end',        # still queued when the simulation ended
)


@dataclass
class Packet:
    """An application packet travelling from ``src`` to ``dst``."""

    packet_id: int
    src: int
    dst: int
    size_bytes: int
    created_at: float
    attempts: int = 0
    delivered_at: float | None = None
    dropped_at: float | None = None
    drop_reason: str | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.size_bytes <= 0:
            raise ValueError('packet size must be > 0 bytes')

    @property
    def size_bits(self) -> int:
        return 8 * self.size_bytes

    @property
    def delivered(self) -> bool:
        return self.delivered_at is not None

    @property
    def dropped(self) -> bool:
        return self.dropped_at is not None

    @property
    def delay(self) -> float | None:
        """End-to-end delay (s), None if not delivered."""
        if self.delivered_at is None:
            return None
        return self.delivered_at - self.created_at

    def mark_delivered(self, now: float) -> None:
        if self.dropped:
            raise RuntimeError(f'packet {self.packet_id} was already dropped')
        self.delivered_at = now

    def mark_dropped(self, now: float, reason: str) -> None:
        if reason not in DROP_REASONS:
            raise ValueError(f'unknown drop reason {reason!r}')
        if self.delivered:
            raise RuntimeError(f'packet {self.packet_id} was already delivered')
        self.dropped_at = now
        self.drop_reason = reason


class PacketFactory:
    """Creates packets with unique, increasing ids."""

    def __init__(self, start: int = 0):
        self._ids = itertools.count(start)

    def create(self, src: int, dst: int, size_bytes: int, now: float) -> Packet:
        return Packet(next(self._ids), src, dst, size_bytes, now)
