"""Shared wireless medium for contention-based MACs (e.g. Wi-Fi).

The channel keeps the received power between every pair of nodes
(``LinkTable``) and the list of ongoing transmissions. It answers:

  * ``is_busy(node)``  - carrier sense (any ongoing signal >= CCA level)
  * ``start(...)``     - begin a transmission
  * ``end(tx)``        - finish it and tell whether it was decoded

A transmission is decoded when the SINR, computed with the *largest*
interference seen while it was on the air, reaches ``required_sinr_db``
and the receiver was not transmitting at the same time (half duplex).
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field

from phy.noise import noise_power_dbm
from phy.units import dbm_to_mw, mw_to_dbm


class LinkTable:
    """Received power (dBm) between every pair of nodes.

    Path loss includes one shadowing realization per link, drawn once and
    shared by both directions (reciprocal channel). Call ``refresh`` if
    node positions change.
    """

    def __init__(self, radio, nodes: Sequence, rng: random.Random | None):
        self.radio = radio
        self._rng = rng
        self._path_loss: dict[tuple[int, int], float] = {}
        self._los: dict[tuple[int, int], bool] = {}
        self.refresh(nodes)

    @staticmethod
    def _key(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    def refresh(self, nodes: Sequence) -> None:
        self._path_loss.clear()
        self._los.clear()
        for a, b in itertools.combinations(nodes, 2):
            d = a.distance_to(b)
            los = self.radio.is_los(d, self._rng)
            key = self._key(a.node_id, b.node_id)
            self._los[key] = los
            self._path_loss[key] = self.radio.path_loss_db(d, self._rng, los)

    def path_loss_db(self, a: int, b: int) -> float:
        if a == b:
            return 0.0
        return self._path_loss[self._key(a, b)]

    def is_los(self, a: int, b: int) -> bool:
        return self._los[self._key(a, b)]

    def rx_power_dbm(self, tx: int, rx: int, tx_power_dbm: float | None = None) -> float:
        power = self.radio.tx_power_dbm if tx_power_dbm is None else tx_power_dbm
        return power - self.path_loss_db(tx, rx)


@dataclass(eq=False)
class Transmission:
    tx_id: int
    rx_id: int
    start: float
    end: float
    signal_dbm: float
    current_interference_mw: float = 0.0
    max_interference_mw: float = 0.0
    receiver_busy: bool = False
    meta: dict = field(default_factory=dict)

    def add_interference(self, power_mw: float) -> None:
        self.current_interference_mw += power_mw
        self.max_interference_mw = max(
            self.max_interference_mw, self.current_interference_mw
        )

    def remove_interference(self, power_mw: float) -> None:
        self.current_interference_mw = max(self.current_interference_mw - power_mw, 0.0)


class SharedChannel:
    """Single-frequency medium shared by all nodes."""

    def __init__(
        self,
        env,
        links: LinkTable,
        cca_threshold_dbm: float,
        bandwidth_hz: float,
        noise_figure_db: float,
    ):
        self.env = env
        self.links = links
        self.cca_threshold_dbm = cca_threshold_dbm
        self.noise_dbm = noise_power_dbm(bandwidth_hz, noise_figure_db)
        self.active: list[Transmission] = []
        self.started = 0
        self.collisions = 0

    def _power_mw(self, tx: int, rx: int) -> float:
        return dbm_to_mw(self.links.rx_power_dbm(tx, rx))

    def is_transmitting(self, node_id: int) -> bool:
        return any(t.tx_id == node_id for t in self.active)

    def sensed_power_dbm(self, node_id: int) -> float:
        total = sum(self._power_mw(t.tx_id, node_id) for t in self.active if t.tx_id != node_id)
        return mw_to_dbm(total) if total > 0 else -math.inf

    def is_busy(self, node_id: int) -> bool:
        """Carrier sense: True if any other signal is above the CCA level."""
        return any(
            t.tx_id != node_id
            and self.links.rx_power_dbm(t.tx_id, node_id) >= self.cca_threshold_dbm
            for t in self.active
        )

    def start(self, tx_id: int, rx_id: int, duration: float, **meta) -> Transmission:
        if duration <= 0:
            raise ValueError('duration must be > 0')
        now = self.env.now
        new = Transmission(
            tx_id=tx_id,
            rx_id=rx_id,
            start=now,
            end=now + duration,
            signal_dbm=self.links.rx_power_dbm(tx_id, rx_id),
            meta=meta,
        )
        for other in self.active:
            # the new signal interferes with ongoing receptions ...
            if other.rx_id != tx_id:
                other.add_interference(self._power_mw(tx_id, other.rx_id))
            else:
                other.receiver_busy = True  # half duplex
            # ... and ongoing signals interfere with the new one
            if other.tx_id != rx_id:
                new.add_interference(self._power_mw(other.tx_id, rx_id))
            else:
                new.receiver_busy = True
        self.active.append(new)
        self.started += 1
        return new

    def sinr_db(self, tx: Transmission) -> float:
        denominator = dbm_to_mw(self.noise_dbm) + tx.max_interference_mw
        return tx.signal_dbm - mw_to_dbm(denominator)

    def end(self, tx: Transmission, required_sinr_db: float) -> bool:
        """Remove ``tx`` from the air; True when it was decoded."""
        self.active.remove(tx)
        for other in self.active:
            if other.rx_id != tx.tx_id:
                other.remove_interference(self._power_mw(tx.tx_id, other.rx_id))
        ok = not tx.receiver_busy and self.sinr_db(tx) >= required_sinr_db
        if not ok and tx.max_interference_mw > 0:
            self.collisions += 1
        return ok
