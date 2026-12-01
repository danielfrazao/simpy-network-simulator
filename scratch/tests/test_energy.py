"""Tests of the energy package."""

import math

import pytest
from energy import (
    EDRX,
    PRESETS,
    PSM,
    TWT,
    Battery,
    EnergyMonitor,
    NoPowerSaving,
    PowerProfile,
    allowed_edrx_cycles,
    create_policy,
    power_profile,
)


# ---------- battery ---------------------------------------------------------
def test_battery_capacity_in_joules():
    battery = Battery(capacity_mah=1000, voltage_v=3.0)
    assert battery.capacity_j == pytest.approx(10800.0)


def test_battery_consumption_and_depletion():
    battery = Battery(capacity_mah=1, voltage_v=1)  # 3.6 J
    battery.consume(1.8)
    assert battery.remaining_fraction == pytest.approx(0.5)
    assert not battery.depleted
    battery.consume(2.0)
    assert battery.depleted
    assert battery.remaining_j == 0.0
    with pytest.raises(ValueError):
        battery.consume(-1)


def test_battery_lifetime():
    battery = Battery(capacity_mah=1000, voltage_v=3.0)
    assert battery.lifetime_s(1.0) == pytest.approx(10800.0)
    assert battery.lifetime_s(0.0) == math.inf
    with pytest.raises(ValueError):
        Battery(capacity_mah=0)


# ---------- power profiles --------------------------------------------------
def test_presets_exist_for_every_radio():
    assert set(PRESETS) == {'wifi', '5g', 'nbiot', 'ltem'}
    for profile in PRESETS.values():
        assert profile.tx_mw > profile.rx_mw > profile.sleep_mw
    with pytest.raises(ValueError):
        power_profile('zigbee')


def test_power_profile_validation():
    with pytest.raises(ValueError):
        PowerProfile(tx_mw=1, rx_mw=1, idle_mw=1, sleep_mw=2)
    with pytest.raises(ValueError):
        PowerProfile(tx_mw=-1, rx_mw=1, idle_mw=1, sleep_mw=0)
    with pytest.raises(ValueError):
        PRESETS['wifi'].power_mw('boost')


# ---------- power saving ----------------------------------------------------
def test_no_power_saving_is_always_awake():
    policy = NoPowerSaving()
    assert policy.awake_fraction() == 1.0
    assert policy.idle_power_mw(10, 1) == pytest.approx(10)


def test_psm_duty_cycle():
    policy = PSM(active_timer_s=36, periodic_tau_s=3600)
    assert policy.awake_fraction() == pytest.approx(0.01)
    assert policy.idle_power_mw(100, 0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        PSM(active_timer_s=100, periodic_tau_s=10)


def test_edrx_allowed_cycles():
    nbiot = allowed_edrx_cycles('nbiot')
    ltem = allowed_edrx_cycles('ltem')
    assert nbiot[0] == 20.48
    assert nbiot[-1] == pytest.approx(10485.76)
    assert ltem[0] == 5.12
    assert ltem[-1] == pytest.approx(2621.44)
    with pytest.raises(ValueError):
        allowed_edrx_cycles('wifi')


def test_edrx_duty_cycle():
    policy = EDRX(technology='nbiot', cycle_s=81.92, ptw_s=2.56, drx_cycle_s=1.28,
                  paging_occasion_s=0.01)
    assert policy.paging_occasions_per_cycle() == 2
    assert policy.awake_fraction() == pytest.approx(0.02 / 81.92)


def test_edrx_rejects_invalid_values():
    with pytest.raises(ValueError):
        EDRX(technology='nbiot', cycle_s=30.0)
    with pytest.raises(ValueError):
        EDRX(technology='nbiot', cycle_s=20.48, ptw_s=3.0)
    with pytest.raises(ValueError):
        EDRX(technology='ltem', cycle_s=5.12, ptw_s=1.28 * 17)


def test_longer_edrx_cycle_saves_energy():
    short = EDRX(technology='ltem', cycle_s=5.12, ptw_s=1.28)
    long = EDRX(technology='ltem', cycle_s=655.36, ptw_s=1.28)
    assert long.idle_power_mw(5, 0.01) < short.idle_power_mw(5, 0.01)


def test_twt_duty_cycle_and_wait():
    policy = TWT(wake_interval_s=10, wake_duration_s=1, enforce_service_period=True)
    assert policy.awake_fraction() == pytest.approx(0.1)
    assert policy.uplink_wait_s(20.5) == 0.0  # inside the service period
    assert policy.uplink_wait_s(23.0) == pytest.approx(7.0)
    assert TWT(enforce_service_period=False).uplink_wait_s(23.0) == 0.0
    with pytest.raises(ValueError):
        TWT(wake_interval_s=1, wake_duration_s=2)


def test_policy_factory():
    assert isinstance(create_policy('psm', active_timer_s=10), PSM)
    assert create_policy('NONE').name == 'none'
    with pytest.raises(ValueError):
        create_policy('hibernate')


# ---------- energy monitor --------------------------------------------------
def _monitor(policy=None):
    profile = PowerProfile(tx_mw=1000, rx_mw=100, idle_mw=10, sleep_mw=1)
    return EnergyMonitor(profile=profile, battery=Battery(1000, 3.0),
                         policy=policy or NoPowerSaving())


def test_monitor_integrates_energy_per_state():
    monitor = _monitor()
    monitor.set_state('tx', 0.0)
    monitor.set_state('rx', 2.0)    # 2 s tx  -> 2 J
    monitor.set_state('idle', 3.0)  # 1 s rx  -> 0.1 J
    monitor.finalize(13.0)          # 10 s idle -> 0.1 J
    assert monitor.energy_in_state['tx'] == pytest.approx(2.0)
    assert monitor.energy_in_state['rx'] == pytest.approx(0.1)
    assert monitor.energy_in_state['idle'] == pytest.approx(0.1)
    assert monitor.energy_j == pytest.approx(2.2)
    assert monitor.elapsed_s() == pytest.approx(13.0)
    assert monitor.battery.consumed_j == pytest.approx(2.2)


def test_monitor_idle_power_follows_policy():
    monitor = _monitor(PSM(active_timer_s=10, periodic_tau_s=100))
    monitor.finalize(100.0)
    # idle power = 0.1 * 10 + 0.9 * 1 = 1.9 mW
    assert monitor.average_power_w() == pytest.approx(1.9e-3)


def test_monitor_lifetime_estimate():
    monitor = _monitor()
    monitor.finalize(100.0)  # 10 mW
    expected = monitor.battery.remaining_j / 0.01
    assert monitor.lifetime_estimate_s() == pytest.approx(expected)


def test_monitor_rejects_bad_input():
    monitor = _monitor()
    with pytest.raises(ValueError):
        monitor.set_state('turbo', 1.0)
    monitor.set_state('tx', 5.0)
    with pytest.raises(ValueError):
        monitor.set_state('idle', 4.0)
