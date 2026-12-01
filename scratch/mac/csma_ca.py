"""IEEE 802.11 DCF (CSMA/CA) with S1G (802.11ah) timing, as SimPy processes.

Per node:
  1. wait until the medium is idle for DIFS
  2. draw a backoff in [0, CW] slots; count down only while idle
     (the counter freezes when the medium becomes busy and resumes after
     another DIFS of idle medium)
  3. transmit the data frame to the access point
  4. on success the access point answers with an ACK after SIFS;
     on failure CW doubles (CW = 2 CW + 1, up to CW_max) and the frame
     is retried, up to ``retry_limit`` retransmissions

Simplifications: no RTS/CTS, the ACK itself is never lost, and the MCS
of each node is fixed from its mean received power at the access point.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

import simpy

from phy import halow_phy

from .channel import SharedChannel
from .packet import Packet


@dataclass(frozen=True)
class DcfParameters:
    slot_s: float = halow_phy.SLOT_TIME_S
    sifs_s: float = halow_phy.SIFS_S
    difs_s: float = halow_phy.DIFS_S
    cw_min: int = halow_phy.CW_MIN
    cw_max: int = halow_phy.CW_MAX
    retry_limit: int = 7
    queue_limit: int = 50

    def __post_init__(self):
        if self.cw_min < 1 or self.cw_max < self.cw_min:
            raise ValueError('need 1 <= cw_min <= cw_max')
        if self.retry_limit < 0:
            raise ValueError('retry_limit must be >= 0')
        if self.queue_limit < 1:
            raise ValueError('queue_limit must be >= 1')

    @staticmethod
    def next_cw(cw: int, cw_max: int) -> int:
        return min(2 * cw + 1, cw_max)


class CsmaCaMac:
    """DCF station sending all its packets to ``ap_id``."""

    def __init__(
        self,
        env,
        node_id: int,
        ap_id: int,
        channel: SharedChannel,
        mcs: halow_phy.HaLowMcs | None,
        rng: random.Random,
        on_delivered: Callable[[Packet], None],
        on_dropped: Callable[[Packet, str], None],
        params: DcfParameters | None = None,
        energy=None,
    ):
        self.env = env
        self.node_id = node_id
        self.ap_id = ap_id
        self.channel = channel
        self.mcs = mcs
        self.rng = rng
        self.params = params or DcfParameters()
        self.on_delivered = on_delivered
        self.on_dropped = on_dropped
        self.energy = energy
        self.queue: simpy.Store = simpy.Store(env)
        self.transmissions = 0
        self.failures = 0
        if mcs is not None:
            # decoding threshold equivalent to the MCS sensitivity
            self.required_sinr_db = mcs.sensitivity_dbm - channel.noise_dbm
            self.ack_s = halow_phy.ack_duration_s(mcs.bandwidth_hz)
        self.process = env.process(self.run())

    @property
    def reachable(self) -> bool:
        return self.mcs is not None

    @property
    def queue_length(self) -> int:
        return len(self.queue.items)

    def submit(self, packet: Packet) -> None:
        if not self.reachable:
            self.on_dropped(packet, 'no_coverage')
        elif self.queue_length >= self.params.queue_limit:
            self.on_dropped(packet, 'queue_full')
        else:
            self.queue.put(packet)

    def pending_packets(self) -> list[Packet]:
        return list(self.queue.items)

    # ---- SimPy processes ------------------------------------------
    def run(self):
        while True:
            packet = yield self.queue.get()
            yield from self._send(packet)

    def _set_state(self, state: str) -> None:
        if self.energy is not None:
            self.energy.set_state(state, self.env.now)

    def _wait_idle(self, duration: float):
        """Wait until the medium has been idle for ``duration``."""
        p = self.params
        while True:
            while self.channel.is_busy(self.node_id):
                yield self.env.timeout(p.slot_s)
            yield self.env.timeout(duration)
            if not self.channel.is_busy(self.node_id):
                return

    def _backoff(self, slots: int):
        p = self.params
        yield from self._wait_idle(p.difs_s)
        while slots > 0:
            yield self.env.timeout(p.slot_s)
            if self.channel.is_busy(self.node_id):
                yield from self._wait_idle(p.difs_s)
            else:
                slots -= 1

    def _send(self, packet: Packet):
        p = self.params
        cw = p.cw_min
        airtime = halow_phy.ppdu_duration_s(packet.size_bytes, self.mcs)
        for _ in range(p.retry_limit + 1):
            packet.attempts += 1
            self._set_state('rx')  # listening while contending
            yield from self._backoff(self.rng.randint(0, cw))

            self._set_state('tx')
            tx = self.channel.start(self.node_id, self.ap_id, airtime, packet=packet.packet_id)
            self.transmissions += 1
            yield self.env.timeout(airtime)
            ok = self.channel.end(tx, self.required_sinr_db)

            self._set_state('rx')
            yield self.env.timeout(p.sifs_s)
            if ok:
                ack = self.channel.start(self.ap_id, self.node_id, self.ack_s, ack=True)
                yield self.env.timeout(self.ack_s)
                self.channel.end(ack, required_sinr_db=-100.0)
                self._set_state('idle')
                self.on_delivered(packet)
                return
            yield self.env.timeout(self.ack_s)  # ACK timeout
            self.failures += 1
            cw = DcfParameters.next_cw(cw, p.cw_max)
        self._set_state('idle')
        self.on_dropped(packet, 'retry_limit')
