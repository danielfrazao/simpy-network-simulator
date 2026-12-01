"""Network assembly: nodes + gateway + radio + MAC + traffic + energy.

All nodes send their packets to one gateway placed at the center of the
area (Wi-Fi access point or cellular base station). The MAC is chosen
from the radio:

  * ``wifi``              -> CSMA/CA (802.11ah DCF) over a shared channel
  * ``5g``/``nbiot``/``ltem`` -> base-station uplink scheduler

Random streams are independent from the one used to place the nodes, so
changing the radio or the traffic never moves the nodes.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import replace

from energy import Battery, EnergyMonitor, PowerProfile, create_policy, power_profile
from mac import (
    CellularUeMac,
    CsmaCaMac,
    DcfParameters,
    IoTResourceModel,
    LinkTable,
    NrResourceModel,
    PacketFactory,
    SharedChannel,
    UplinkScheduler,
    create_traffic,
)
from metrics import MetricsCollector
from node import Node
from phy import halow_phy
from phy.link import LinkBudget
from radio import CELLULAR, NR5GProfile, RadioProfile, create_radio, radio_name
from settings import Settings


def build_power_profile(name: str, overrides: dict) -> PowerProfile:
    base = power_profile(name)
    return replace(base, **overrides) if overrides else base


class Network:
    """One simulated IoT network (create a new one per iteration)."""

    def __init__(
        self,
        env,
        nodes: Sequence[Node],
        settings: Settings,
        rng: random.Random,
        metrics: MetricsCollector | None = None,
        radio: RadioProfile | None = None,
    ):
        self.env = env
        self.nodes = list(nodes)
        self.settings = settings
        self.rng = rng
        self.metrics = metrics or MetricsCollector()
        self.radio = radio or create_radio(settings.radio.name, **settings.radio.params)
        self.radio_name = radio_name(self.radio)

        sim = settings.simulation
        gateway_id = max((n.node_id for n in self.nodes), default=-1) + 1
        self.gateway = Node(gateway_id, sim.area_width / 2, sim.area_height / 2)

        self.packets = PacketFactory()
        self.links = LinkTable(self.radio, [*self.nodes, self.gateway], rng)
        self.energy = self._build_energy()
        self.macs = self._build_macs()
        self.traffic = create_traffic(settings.traffic.name, **settings.traffic.params)
        for node in self.nodes:
            node_rng = random.Random(rng.getrandbits(64))
            env.process(self.traffic.process(env, node.node_id, self._on_packet, node_rng))

    # ---- construction ----------------------------------------------
    def _build_energy(self) -> dict[int, EnergyMonitor]:
        cfg = self.settings.energy
        profile = build_power_profile(self.radio_name, cfg.power_profile)
        monitors = {}
        for node in self.nodes:
            monitors[node.node_id] = EnergyMonitor(
                profile=profile,
                battery=Battery(**cfg.battery),
                policy=create_policy(cfg.power_saving.name, **cfg.power_saving.params),
                since=self.env.now,
            )
        return monitors

    def _build_macs(self) -> dict:
        if self.radio_name in CELLULAR:
            return self._build_cellular()
        return self._build_wifi()

    def _build_wifi(self) -> dict:
        bw = self.radio.bandwidth_hz
        cca = halow_phy.mcs_table(bw)[0].sensitivity_dbm  # most robust MCS
        self.channel = SharedChannel(
            self.env, self.links, cca, bw, self.radio.noise_figure_db
        )
        mac_cfg = self.settings.mac
        params = DcfParameters(retry_limit=mac_cfg.retry_limit, queue_limit=mac_cfg.queue_limit)
        macs = {}
        for node in self.nodes:
            rx = self.links.rx_power_dbm(node.node_id, self.gateway.node_id)
            macs[node.node_id] = CsmaCaMac(
                self.env,
                node.node_id,
                self.gateway.node_id,
                self.channel,
                halow_phy.select_mcs(rx, bw),
                random.Random(self.rng.getrandbits(64)),
                self._on_delivered,
                self._on_dropped,
                params,
                energy=self.energy[node.node_id],
            )
        return macs

    def uplink_budget(self, node: Node) -> LinkBudget:
        """Uplink link budget of a node towards the base station."""
        tx_power = self.radio.tx_power_dbm
        if isinstance(self.radio, NR5GProfile):
            tx_power = self.settings.mac.uplink_tx_power_dbm  # UE, not gNB
        return LinkBudget(
            tx_power_dbm=tx_power,
            path_loss_db=self.links.path_loss_db(node.node_id, self.gateway.node_id),
        )

    def _build_cellular(self) -> dict:
        mac_cfg = self.settings.mac
        if isinstance(self.radio, NR5GProfile):
            resources = NrResourceModel(
                bandwidth_hz=self.radio.bandwidth_hz,
                scs_hz=self.radio.subcarrier_spacing_hz,
                noise_figure_db=mac_cfg.gnb_noise_figure_db,
            )
        else:
            resources = IoTResourceModel(self.radio)
        self.scheduler = UplinkScheduler(
            self.env,
            resources,
            random.Random(self.rng.getrandbits(64)),
            self._on_delivered,
            self._on_dropped,
            policy=mac_cfg.policy,
            bler=mac_cfg.bler,
            max_harq=mac_cfg.max_harq,
            queue_limit=mac_cfg.queue_limit,
            energy=self.energy,
        )
        return {
            node.node_id: CellularUeMac(self.scheduler, node.node_id, self.uplink_budget(node))
            for node in self.nodes
        }

    # ---- packet flow -----------------------------------------------
    def _on_packet(self, src: int, size_bytes: int) -> None:
        now = self.env.now
        packet = self.packets.create(src, self.gateway.node_id, size_bytes, now)
        self.metrics.on_generated(packet)
        monitor = self.energy[src]
        if monitor.depleted:
            self._on_dropped(packet, 'battery')
            return
        wait = monitor.policy.uplink_wait_s(now)
        if wait > 0:
            self.env.process(self._delayed_submit(packet, wait))
        else:
            self.macs[src].submit(packet)

    def _delayed_submit(self, packet, wait: float):
        yield self.env.timeout(wait)
        self.macs[packet.src].submit(packet)

    def _on_delivered(self, packet) -> None:
        packet.mark_delivered(self.env.now)
        self.metrics.on_delivered(packet)

    def _on_dropped(self, packet, reason: str) -> None:
        packet.mark_dropped(self.env.now, reason)
        self.metrics.on_dropped(packet, reason)

    # ---- results -----------------------------------------------------
    def reachable_nodes(self) -> int:
        return sum(1 for mac in self.macs.values() if mac.reachable)

    def finalize(self) -> None:
        """Close energy accounting and mark queued packets (call once)."""
        now = self.env.now
        for monitor in self.energy.values():
            monitor.finalize(now)
        for mac in self.macs.values():
            for packet in mac.pending_packets():
                self._on_dropped(packet, 'sim_end')

    def summary(self) -> dict:
        duration = self.env.now
        monitors = list(self.energy.values())
        result = self.metrics.summary(duration) if duration > 0 else {}
        result.update({
            'radio': self.radio_name,
            'traffic': self.traffic.name,
            'nodes': len(self.nodes),
            'reachable_nodes': self.reachable_nodes(),
            'energy_mean_j': sum(m.energy_j for m in monitors) / len(monitors) if monitors else 0.0,
            'power_mean_mw': 1000 * sum(m.average_power_w() for m in monitors) / len(monitors)
            if monitors else 0.0,
            'lifetime_min_days': min((m.lifetime_estimate_s() for m in monitors), default=0.0)
            / 86400,
        })
        if hasattr(self, 'channel'):
            result['channel_transmissions'] = self.channel.started
            result['channel_collisions'] = self.channel.collisions
        if hasattr(self, 'scheduler') and duration > 0:
            result['scheduler_utilization'] = self.scheduler.busy_time / duration
        return result
