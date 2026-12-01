"""Centralized uplink scheduling for cellular radios (5G NR, NB-IoT, LTE-M).

The base station (gNB / eNB) owns the uplink carrier. Each scheduling
decision gives the whole carrier to one UE for the time needed to send
its head-of-line packet (a TDMA view of the carrier, equivalent in
capacity to sharing PRBs among UEs). The airtime comes from a
``ResourceModel``:

  * ``NrResourceModel``  - SNR -> CQI (TS 38.214) -> bits per slot
    (TS 38.306), airtime rounded up to whole slots
  * ``IoTResourceModel`` - coupling loss -> repetitions (CE level) ->
    effective rate (NB-IoT / LTE-M), rounded up to 1 ms subframes

Scheduling policies:
  * ``round_robin``        - UEs with data take turns
  * ``proportional_fair``  - maximize rate / average throughput (EWMA)

HARQ: link adaptation targets a block error rate ``bler`` (10 % by
default); a failed transmission is retried up to ``max_harq`` times.
Random access is not modelled (UEs are assumed RRC connected).
"""

from __future__ import annotations

import functools
import math
import random
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from phy import nr_phy
from phy.link import LinkBudget

from .packet import Packet

POLICIES = ('round_robin', 'proportional_fair')


class ResourceModel(ABC):
    """Maps a link to an uplink rate and airtime."""

    @abstractmethod
    def rate_bps(self, link: LinkBudget) -> float:
        """Uplink rate for the link (0 = out of coverage)."""

    @abstractmethod
    def airtime_s(self, bits: int, link: LinkBudget) -> float:
        """Time needed to send ``bits`` (inf = impossible)."""


@dataclass(frozen=True)
class NrAllocation:
    n_rb: int
    cqi: object  # nr_phy.CqiEntry
    rate_bps: float


@dataclass(frozen=True)
class NrResourceModel(ResourceModel):
    """5G NR uplink with power-limited PRB allocation.

    The UE spreads its transmit power over the allocated bandwidth
    (n_RB * 12 * SCS), so fewer PRBs give a higher SNR. For each link the
    model picks the number of PRBs that maximizes the rate (cell-edge UEs
    get narrow allocations, close UEs the whole carrier).
    """

    bandwidth_hz: float = 20e6
    scs_hz: float = 30e3
    noise_figure_db: float = 5.0  # gNB receiver
    cqi_table: str = '64QAM'

    @property
    def mu(self) -> int:
        return nr_phy.numerology_from_scs(self.scs_hz)

    @property
    def n_rb(self) -> int:
        return nr_phy.max_resource_blocks(self.bandwidth_hz, self.scs_hz)

    def snr_db(self, link: LinkBudget, n_rb: int) -> float:
        allocated_hz = n_rb * nr_phy.SUBCARRIERS_PER_RB * self.scs_hz
        return link.snr_db(allocated_hz, self.noise_figure_db)

    @functools.lru_cache(maxsize=4096)  # noqa: B019 - model and links are immutable
    def allocation(self, link: LinkBudget) -> NrAllocation | None:
        """Best PRB allocation for the link (None = out of coverage)."""
        best = None
        for n_rb in range(1, self.n_rb + 1):
            cqi = nr_phy.select_cqi(self.snr_db(link, n_rb), self.cqi_table)
            if cqi is None:
                break  # more PRBs only lower the SNR further
            rate = nr_phy.data_rate_bps(n_rb, self.mu, cqi.efficiency, direction='UL')
            if best is None or rate > best.rate_bps:
                best = NrAllocation(n_rb, cqi, rate)
        return best

    def cqi(self, link: LinkBudget):
        alloc = self.allocation(link)
        return None if alloc is None else alloc.cqi

    def rate_bps(self, link: LinkBudget) -> float:
        alloc = self.allocation(link)
        return 0.0 if alloc is None else alloc.rate_bps

    def airtime_s(self, bits: int, link: LinkBudget) -> float:
        alloc = self.allocation(link)
        if alloc is None:
            return math.inf
        per_slot = nr_phy.bits_per_slot(alloc.n_rb, alloc.cqi.efficiency, self.mu)
        return math.ceil(bits / per_slot) * nr_phy.slot_duration_s(self.mu)


@dataclass(frozen=True)
class IoTResourceModel(ResourceModel):
    """NB-IoT / LTE-M: rate = peak rate / repetitions."""

    radio: object  # NBIoTProfile or LTEMProfile
    subframe_s: float = 1e-3

    def rate_bps(self, link: LinkBudget) -> float:
        return self.radio.effective_rate_bps(link.coupling_loss_db, uplink=True)

    def airtime_s(self, bits: int, link: LinkBudget) -> float:
        rate = self.rate_bps(link)
        if rate <= 0:
            return math.inf
        return math.ceil(bits / rate / self.subframe_s) * self.subframe_s


@dataclass
class UeContext:
    node_id: int
    link: LinkBudget
    rate_bps: float
    queue: deque = field(default_factory=deque)
    average_throughput_bps: float = 1.0
    bits_sent: int = 0


class UplinkScheduler:
    """Base-station uplink scheduler (one SimPy process)."""

    def __init__(
        self,
        env,
        resources: ResourceModel,
        rng: random.Random,
        on_delivered: Callable[[Packet], None],
        on_dropped: Callable[[Packet, str], None],
        policy: str = 'round_robin',
        bler: float = 0.1,
        max_harq: int = 4,
        queue_limit: int = 50,
        pf_window: float = 100.0,
        energy: dict | None = None,
    ):
        if policy not in POLICIES:
            raise ValueError(f'policy must be one of {POLICIES}')
        if not 0 <= bler < 1:
            raise ValueError('bler must be in [0, 1)')
        if max_harq < 0 or queue_limit < 1 or pf_window < 1:
            raise ValueError('invalid scheduler parameters')
        self.env = env
        self.resources = resources
        self.rng = rng
        self.on_delivered = on_delivered
        self.on_dropped = on_dropped
        self.policy = policy
        self.bler = bler
        self.max_harq = max_harq
        self.queue_limit = queue_limit
        self.pf_window = pf_window
        self.energy = energy or {}
        self.ues: dict[int, UeContext] = {}
        self._rr_order: deque[int] = deque()
        self._wakeup = env.event()
        self.busy_time = 0.0
        self.process = env.process(self.run())

    # ---- registration / submission ---------------------------------
    def attach(self, node_id: int, link: LinkBudget) -> UeContext:
        ctx = UeContext(node_id, link, self.resources.rate_bps(link))
        self.ues[node_id] = ctx
        self._rr_order.append(node_id)
        return ctx

    def is_reachable(self, node_id: int) -> bool:
        return self.ues[node_id].rate_bps > 0

    def submit(self, node_id: int, packet: Packet) -> None:
        ctx = self.ues[node_id]
        if ctx.rate_bps <= 0:
            self.on_dropped(packet, 'no_coverage')
            return
        if len(ctx.queue) >= self.queue_limit:
            self.on_dropped(packet, 'queue_full')
            return
        ctx.queue.append(packet)
        if not self._wakeup.triggered:
            self._wakeup.succeed()

    def pending_packets(self) -> list[Packet]:
        return [p for ctx in self.ues.values() for p in ctx.queue]

    # ---- scheduling ------------------------------------------------
    def _backlogged(self) -> list[UeContext]:
        return [c for c in self.ues.values() if c.queue]

    def select(self) -> UeContext | None:
        """Pick the next UE according to the policy."""
        candidates = self._backlogged()
        if not candidates:
            return None
        if self.policy == 'proportional_fair':
            return max(
                candidates,
                key=lambda c: (c.rate_bps / c.average_throughput_bps, -c.node_id),
            )
        for _ in range(len(self._rr_order)):
            node_id = self._rr_order[0]
            self._rr_order.rotate(-1)
            if self.ues[node_id].queue:
                return self.ues[node_id]
        return None  # pragma: no cover

    def _update_averages(self, served: UeContext, bits: int, airtime: float) -> None:
        beta = 1 / self.pf_window
        for ctx in self.ues.values():
            sample = bits / airtime if ctx is served else 0.0
            ctx.average_throughput_bps = max(
                (1 - beta) * ctx.average_throughput_bps + beta * sample, 1e-9
            )

    def _set_state(self, node_id: int, state: str) -> None:
        monitor = self.energy.get(node_id)
        if monitor is not None:
            monitor.set_state(state, self.env.now)

    def run(self):
        while True:
            ctx = self.select()
            if ctx is None:
                self._wakeup = self.env.event()
                yield self._wakeup
                continue
            packet = ctx.queue[0]
            airtime = self.resources.airtime_s(packet.size_bits, ctx.link)
            packet.attempts += 1
            self._set_state(ctx.node_id, 'tx')
            yield self.env.timeout(airtime)
            self._set_state(ctx.node_id, 'idle')
            self.busy_time += airtime
            self._update_averages(ctx, packet.size_bits, airtime)

            failed = self.rng.random() < self.bler
            if failed and packet.attempts <= self.max_harq:
                continue  # HARQ retransmission, packet stays at the head
            ctx.queue.popleft()
            if failed:
                self.on_dropped(packet, 'retry_limit')
            else:
                ctx.bits_sent += packet.size_bits
                self.on_delivered(packet)


class CellularUeMac:
    """Per-node facade so cellular and Wi-Fi MACs share ``submit``."""

    def __init__(self, scheduler: UplinkScheduler, node_id: int, link: LinkBudget):
        self.scheduler = scheduler
        self.node_id = node_id
        self.context = scheduler.attach(node_id, link)

    @property
    def reachable(self) -> bool:
        return self.scheduler.is_reachable(self.node_id)

    @property
    def queue_length(self) -> int:
        return len(self.context.queue)

    def submit(self, packet: Packet) -> None:
        self.scheduler.submit(self.node_id, packet)

    def pending_packets(self) -> list[Packet]:
        return list(self.context.queue)
