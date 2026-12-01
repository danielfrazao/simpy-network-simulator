"""Tests of the MAC layer: packets, traffic, channel, CSMA/CA and scheduler."""

import math
import random
import statistics

import pytest
import simpy
from mac import (
    CellularUeMac,
    CsmaCaMac,
    DcfParameters,
    IoTResourceModel,
    LinkTable,
    NrResourceModel,
    PacketFactory,
    PeriodicTraffic,
    PoissonTraffic,
    SharedChannel,
    TR45820Traffic,
    UplinkScheduler,
    create_traffic,
)
from mac.traffic import TR45820_INTERVALS, pareto_bounded
from node import Node
from phy import halow_phy
from phy.link import LinkBudget
from radio import NBIoTProfile, WifiHaLowProfile


# ---------- packets ---------------------------------------------------------
def test_packet_factory_ids_are_unique():
    factory = PacketFactory()
    ids = [factory.create(0, 1, 10, 0.0).packet_id for _ in range(5)]
    assert ids == [0, 1, 2, 3, 4]


def test_packet_lifecycle():
    packet = PacketFactory().create(3, 9, 25, now=1.0)
    assert packet.size_bits == 200
    assert packet.delay is None
    packet.mark_delivered(1.5)
    assert packet.delay == pytest.approx(0.5)
    with pytest.raises(RuntimeError):
        packet.mark_dropped(2.0, 'retry_limit')


def test_packet_drop_reason_is_validated():
    packet = PacketFactory().create(0, 1, 10, 0.0)
    with pytest.raises(ValueError):
        packet.mark_dropped(1.0, 'aliens')
    with pytest.raises(ValueError):
        PacketFactory().create(0, 1, 0, 0.0)


# ---------- traffic ---------------------------------------------------------
def _run_traffic(model, duration, seed=1):
    env = simpy.Environment()
    times = []
    sizes = []

    def on_packet(src, size):
        times.append(env.now)
        sizes.append(size)

    env.process(model.process(env, 0, on_packet, random.Random(seed)))
    env.run(until=duration)
    return times, sizes


def test_periodic_traffic_interval():
    times, sizes = _run_traffic(PeriodicTraffic(interval_s=10, size_bytes=30, random_offset=False), 100)
    assert times == pytest.approx([0, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    assert set(sizes) == {30}


def test_periodic_traffic_with_offset_and_jitter():
    times, _ = _run_traffic(PeriodicTraffic(interval_s=10, jitter_s=2), 1000)
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert 0 <= times[0] < 10
    assert all(8 <= g <= 12 for g in gaps)


def test_poisson_traffic_rate():
    times, _ = _run_traffic(PoissonTraffic(rate_pps=2.0), 2000)
    assert len(times) / 2000 == pytest.approx(2.0, rel=0.05)


def test_pareto_bounded():
    rng = random.Random(2)
    samples = [pareto_bounded(rng, 2.5, 20, 200) for _ in range(20000)]
    assert min(samples) >= 20
    assert max(samples) <= 200
    # untruncated Pareto mean alpha * xm / (alpha - 1) = 33.3
    assert statistics.fmean(samples) == pytest.approx(33.3, rel=0.05)


def test_tr45820_interval_mix():
    rng = random.Random(3)
    samples = [TR45820Traffic.sample_interval_s(rng) for _ in range(20000)]
    for interval, prob in TR45820_INTERVALS:
        assert samples.count(interval) / len(samples) == pytest.approx(prob, abs=0.015)


def test_tr45820_time_scale():
    model = TR45820Traffic(time_scale=3600)
    times, sizes = _run_traffic(model, 500, seed=4)
    assert len(times) >= 1
    assert all(20 <= s <= 200 for s in sizes)


def test_traffic_factory():
    assert create_traffic('none').name == 'none'
    assert isinstance(create_traffic('poisson', rate_pps=1), PoissonTraffic)
    with pytest.raises(ValueError):
        create_traffic('video')
    with pytest.raises(ValueError):
        PeriodicTraffic(interval_s=5, jitter_s=5)


# ---------- link table / channel ------------------------------------------
def _nodes(*positions):
    return [Node(i, x, y) for i, (x, y) in enumerate(positions)]


def test_link_table_is_symmetric_and_deterministic():
    radio = WifiHaLowProfile()
    nodes = _nodes((0, 0), (30, 0), (0, 60))
    links = LinkTable(radio, nodes, rng=None)
    assert links.path_loss_db(0, 1) == links.path_loss_db(1, 0)
    assert links.path_loss_db(0, 1) == pytest.approx(radio.mean_path_loss_db(30, True))
    assert links.rx_power_dbm(0, 2) < links.rx_power_dbm(0, 1)
    assert links.path_loss_db(2, 2) == 0.0


def test_link_table_shadowing_is_reproducible():
    radio = WifiHaLowProfile()
    nodes = _nodes((0, 0), (100, 0))
    a = LinkTable(radio, nodes, random.Random(5)).path_loss_db(0, 1)
    b = LinkTable(radio, nodes, random.Random(5)).path_loss_db(0, 1)
    assert a == b != radio.mean_path_loss_db(100, True)


def _channel(env, nodes, cca=-95.0):
    links = LinkTable(WifiHaLowProfile(), nodes, rng=None)
    return SharedChannel(env, links, cca, 1e6, 10.0)


def test_single_transmission_is_decoded():
    env = simpy.Environment()
    ch = _channel(env, _nodes((0, 0), (20, 0)))
    tx = ch.start(0, 1, 0.001)
    assert ch.is_busy(1)
    assert not ch.is_busy(0)  # own transmission is not sensed
    assert ch.end(tx, required_sinr_db=10)
    assert not ch.active


def test_overlapping_transmissions_collide():
    env = simpy.Environment()
    ch = _channel(env, _nodes((0, 0), (20, 0), (40, 0)))
    a = ch.start(0, 1, 0.001)
    b = ch.start(2, 1, 0.001)
    assert not ch.end(a, required_sinr_db=5)
    assert not ch.end(b, required_sinr_db=5)
    assert ch.collisions == 2


def test_capture_effect_with_strong_signal():
    env = simpy.Environment()
    ch = _channel(env, _nodes((0, 0), (5, 0), (400, 0)))
    strong = ch.start(0, 1, 0.001)
    weak = ch.start(2, 1, 0.001)
    assert ch.end(strong, required_sinr_db=10)
    assert not ch.end(weak, required_sinr_db=10)


def test_half_duplex_receiver():
    env = simpy.Environment()
    ch = _channel(env, _nodes((0, 0), (20, 0)))
    to_one = ch.start(0, 1, 0.001)
    from_one = ch.start(1, 0, 0.001)
    assert not ch.end(to_one, required_sinr_db=-100)
    assert not ch.end(from_one, required_sinr_db=-100)


def test_cca_threshold():
    env = simpy.Environment()
    ch = _channel(env, _nodes((0, 0), (20, 0), (5000, 0)), cca=-95)
    tx = ch.start(0, 1, 0.001)
    assert ch.is_busy(1)
    assert not ch.is_busy(2)  # too far to sense: hidden terminal
    ch.end(tx, 0)


def test_channel_rejects_non_positive_duration():
    env = simpy.Environment()
    ch = _channel(env, _nodes((0, 0), (20, 0)))
    with pytest.raises(ValueError):
        ch.start(0, 1, 0)


# ---------- CSMA/CA ---------------------------------------------------------
def test_dcf_parameters():
    p = DcfParameters()
    assert (p.cw_min, p.cw_max, p.retry_limit) == (15, 1023, 7)
    assert DcfParameters.next_cw(15, 1023) == 31
    assert DcfParameters.next_cw(1023, 1023) == 1023
    with pytest.raises(ValueError):
        DcfParameters(cw_min=0)


def _wifi_network(positions, ap=(0.0, 0.0), queue_limit=50):
    env = simpy.Environment()
    nodes = _nodes(*positions)
    ap_node = Node(len(nodes), *ap)
    links = LinkTable(WifiHaLowProfile(), [*nodes, ap_node], rng=None)
    cca = halow_phy.mcs_table(1e6)[0].sensitivity_dbm
    channel = SharedChannel(env, links, cca, 1e6, 10.0)
    delivered, dropped = [], []

    def on_delivered(p):
        p.mark_delivered(env.now)
        delivered.append(p)

    def on_dropped(p, reason):
        p.mark_dropped(env.now, reason)
        dropped.append((p, reason))

    macs = []
    for i, node in enumerate(nodes):
        rx = links.rx_power_dbm(node.node_id, ap_node.node_id)
        macs.append(CsmaCaMac(
            env, node.node_id, ap_node.node_id, channel,
            halow_phy.select_mcs(rx, 1e6), random.Random(i),
            on_delivered, on_dropped, DcfParameters(queue_limit=queue_limit),
        ))
    return env, macs, channel, delivered, dropped


def test_csma_single_station_delivers_everything():
    env, macs, _, delivered, dropped = _wifi_network([(30, 0)])
    factory = PacketFactory()
    for _ in range(10):
        macs[0].submit(factory.create(0, 1, 100, env.now))
    env.run(until=5)
    assert len(delivered) == 10
    assert not dropped
    assert all(p.attempts == 1 for p in delivered)


def test_csma_contention_still_delivers_when_all_hear_each_other():
    positions = [(10 * i, 5) for i in range(1, 6)]
    env, macs, channel, delivered, dropped = _wifi_network(positions)
    factory = PacketFactory()
    for mac in macs:
        for _ in range(5):
            mac.submit(factory.create(mac.node_id, 5, 100, 0.0))
    env.run(until=20)
    assert len(delivered) == 25
    assert not dropped
    assert channel.started >= 25


def test_csma_unreachable_station_drops():
    env, macs, _, delivered, dropped = _wifi_network([(50000, 0)])
    assert not macs[0].reachable
    macs[0].submit(PacketFactory().create(0, 1, 50, 0.0))
    assert dropped[0][1] == 'no_coverage'
    assert not delivered


def test_csma_queue_limit():
    env, macs, _, _, dropped = _wifi_network([(30, 0)], queue_limit=2)
    factory = PacketFactory()
    for _ in range(5):
        macs[0].submit(factory.create(0, 1, 50, 0.0))
    # the first packet leaves the queue only when the MAC process runs
    assert [r for _, r in dropped] == ['queue_full'] * 3


# ---------- scheduler -------------------------------------------------------
def test_nr_allocation_narrows_at_cell_edge():
    model = NrResourceModel(bandwidth_hz=20e6, scs_hz=30e3)
    near = model.allocation(LinkBudget(23, 90))
    far = model.allocation(LinkBudget(23, 140))
    assert near.n_rb == model.n_rb == 51
    assert far.n_rb < near.n_rb
    assert far.rate_bps < near.rate_bps
    assert model.allocation(LinkBudget(23, 200)) is None
    assert model.airtime_s(1000, LinkBudget(23, 200)) == math.inf


def test_nr_airtime_is_whole_slots():
    model = NrResourceModel()
    airtime = model.airtime_s(800, LinkBudget(23, 100))
    slots = airtime / 0.5e-3
    assert slots == pytest.approx(round(slots))
    assert slots >= 1


def test_iot_resource_model_uses_repetitions():
    model = IoTResourceModel(NBIoTProfile())
    good = LinkBudget(23, 140)
    bad = LinkBudget(23, 150)
    assert model.rate_bps(bad) == pytest.approx(model.rate_bps(good) / 4)
    assert model.airtime_s(800, good) == pytest.approx(0.013)  # 12.8 ms -> 13 subframes
    assert model.airtime_s(800, LinkBudget(23, 170)) == math.inf


def _scheduler(policy='round_robin', bler=0.0, links=(100.0, 100.0), queue_limit=50):
    env = simpy.Environment()
    delivered, dropped = [], []

    def on_delivered(p):
        p.mark_delivered(env.now)
        delivered.append(p)

    def on_dropped(p, reason):
        p.mark_dropped(env.now, reason)
        dropped.append((p, reason))

    sched = UplinkScheduler(env, NrResourceModel(), random.Random(1), on_delivered,
                            on_dropped, policy=policy, bler=bler, queue_limit=queue_limit)
    macs = [CellularUeMac(sched, i, LinkBudget(23, pl)) for i, pl in enumerate(links)]
    return env, sched, macs, delivered, dropped


def test_scheduler_delivers_all_packets():
    env, sched, macs, delivered, dropped = _scheduler()
    factory = PacketFactory()
    for mac in macs:
        for _ in range(20):
            mac.submit(factory.create(mac.node_id, 99, 100, 0.0))
    env.run(until=10)
    assert len(delivered) == 40
    assert not dropped
    assert 0 < sched.busy_time < 10


def test_round_robin_alternates_users():
    env, _, macs, delivered, _ = _scheduler()
    factory = PacketFactory()
    for mac in macs:
        for _ in range(3):
            mac.submit(factory.create(mac.node_id, 99, 100, 0.0))
    env.run(until=1)
    assert [p.src for p in delivered] == [0, 1, 0, 1, 0, 1]


def test_proportional_fair_serves_everybody():
    env, _, macs, delivered, _ = _scheduler('proportional_fair', links=(90.0, 140.0))
    factory = PacketFactory()
    for mac in macs:
        for _ in range(10):
            mac.submit(factory.create(mac.node_id, 99, 100, 0.0))
    env.run(until=5)
    assert {p.src for p in delivered} == {0, 1}
    assert len(delivered) == 20


def test_harq_retransmissions_and_drops():
    env, _, macs, delivered, dropped = _scheduler(bler=0.5, queue_limit=500)
    factory = PacketFactory()
    for _ in range(200):
        macs[0].submit(factory.create(0, 99, 50, 0.0))
    env.run(until=60)
    assert len(delivered) + len(dropped) == 200
    assert dropped  # 0.5^5 of packets fail every HARQ attempt
    assert all(reason == 'retry_limit' for _, reason in dropped)
    assert statistics.fmean(p.attempts for p in delivered) > 1.5


def test_scheduler_out_of_coverage_and_queue_limit():
    env, sched, macs, _, dropped = _scheduler(links=(200.0, 100.0))
    factory = PacketFactory()
    macs[0].submit(factory.create(0, 99, 100, 0.0))
    assert dropped[-1][1] == 'no_coverage'
    for _ in range(sched.queue_limit + 3):
        macs[1].submit(factory.create(1, 99, 100, 0.0))
    assert sum(1 for _, r in dropped if r == 'queue_full') == 3


def test_scheduler_rejects_bad_parameters():
    env = simpy.Environment()
    with pytest.raises(ValueError):
        UplinkScheduler(env, NrResourceModel(), random.Random(), print, print, policy='fifo')
    with pytest.raises(ValueError):
        UplinkScheduler(env, NrResourceModel(), random.Random(), print, print, bler=1.0)
