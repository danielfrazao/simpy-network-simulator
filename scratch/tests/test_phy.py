"""Tests of the physical layer."""

import math

import pytest
from phy import (
    AttenuatedShannon,
    LinkBudget,
    db_to_linear,
    dbm_to_mw,
    linear_to_db,
    mw_to_dbm,
    noise_density_dbm_hz,
    noise_power_dbm,
    shannon_efficiency,
    sinr_db,
    sum_dbm,
)
from phy import halow_phy as halow
from phy import nr_phy as nr


# ---------- units / noise ---------------------------------------------------
def test_unit_round_trips():
    assert mw_to_dbm(dbm_to_mw(-37.5)) == pytest.approx(-37.5)
    assert linear_to_db(db_to_linear(12.3)) == pytest.approx(12.3)
    assert dbm_to_mw(0) == pytest.approx(1.0)
    assert dbm_to_mw(30) == pytest.approx(1000.0)


def test_sum_dbm_of_equal_signals_adds_3db():
    assert sum_dbm([-80, -80]) == pytest.approx(-80 + 10 * math.log10(2))
    assert sum_dbm([]) == -math.inf


def test_thermal_noise_density():
    assert noise_density_dbm_hz() == pytest.approx(-173.975, abs=0.01)


def test_noise_power_for_common_bandwidths():
    assert noise_power_dbm(1e6) == pytest.approx(-113.975, abs=0.01)
    assert noise_power_dbm(20e6, 9) == pytest.approx(-91.965, abs=0.01)
    with pytest.raises(ValueError):
        noise_power_dbm(0)
    with pytest.raises(ValueError):
        noise_power_dbm(1e6, -1)


# ---------- link budget / SINR ----------------------------------------------
def test_link_budget():
    link = LinkBudget(tx_power_dbm=23, path_loss_db=120, tx_antenna_gain_dbi=2,
                      rx_antenna_gain_dbi=5, other_losses_db=1)
    assert link.rx_power_dbm == pytest.approx(-91)
    assert link.coupling_loss_db == pytest.approx(113)
    assert link.snr_db(1e6, 0) == pytest.approx(-91 + 113.975, abs=0.01)


def test_sinr_without_interference_is_snr():
    assert sinr_db(-80, [], -100) == pytest.approx(20)


def test_sinr_with_interference_equal_to_noise():
    assert sinr_db(-80, [-100], -100) == pytest.approx(20 - 10 * math.log10(2))


def test_shannon_efficiency():
    assert shannon_efficiency(0) == pytest.approx(1.0)
    assert shannon_efficiency(linear_to_db(3)) == pytest.approx(2.0)


def test_attenuated_shannon_regions():
    model = AttenuatedShannon()
    assert model.efficiency(-11) == 0.0
    assert model.efficiency(5) == pytest.approx(0.6 * shannon_efficiency(5))
    assert model.efficiency(30) == pytest.approx(4.4)
    assert model.sinr_max_db == pytest.approx(22.05, abs=0.01)
    assert model.throughput_bps(30, 10e6) == pytest.approx(44e6)


# ---------- 5G NR -----------------------------------------------------------
def test_numerology():
    assert nr.numerology_from_scs(30e3) == 1
    assert nr.slot_duration_s(1) == pytest.approx(0.5e-3)
    assert nr.symbol_duration_s(0) == pytest.approx(1e-3 / 14)
    with pytest.raises(ValueError):
        nr.numerology_from_scs(45e3)


def test_resource_block_table():
    assert nr.max_resource_blocks(20e6, 15e3) == 106
    assert nr.max_resource_blocks(100e6, 30e3) == 273
    assert nr.max_resource_blocks(100e6, 60e3) == 135
    with pytest.raises(ValueError):
        nr.max_resource_blocks(100e6, 15e3)


@pytest.mark.parametrize('table', ['64QAM', '256QAM'])
def test_cqi_tables_are_monotonic(table):
    entries = nr.CQI_TABLES[table]
    assert len(entries) == 15
    effs = [e.efficiency for e in entries]
    assert effs == sorted(effs)
    for e in entries:
        assert e.efficiency == pytest.approx(e.bits_per_symbol * e.code_rate_x1024 / 1024, abs=1e-3)


def test_cqi_selection():
    assert nr.select_cqi(-15) is None
    assert nr.select_cqi(30).cqi == 15
    low = nr.select_cqi(0).cqi
    high = nr.select_cqi(15).cqi
    assert 1 <= low < high <= 15


def test_peak_rate_matches_ts38306_example():
    # 100 MHz, 30 kHz, 4 layers, 256QAM -> ~2.34 Gbps
    rate = nr.peak_data_rate_bps(100e6, 30e3, layers=4, modulation_order=8)
    assert rate == pytest.approx(2.337e9, rel=1e-3)


def test_data_rate_scales_with_resources():
    one = nr.data_rate_bps(10, 1, 2.0)
    assert nr.data_rate_bps(20, 1, 2.0) == pytest.approx(2 * one)
    assert nr.data_rate_bps(10, 1, 2.0, layers=2) == pytest.approx(2 * one)
    assert nr.data_rate_bps(10, 1, 2.0, direction='DL') < one  # higher overhead
    with pytest.raises(ValueError):
        nr.data_rate_bps(10, 1, 2.0, direction='SL')


def test_bits_per_slot():
    bits = nr.bits_per_slot(51, 1.0, 1)
    assert bits == pytest.approx(nr.data_rate_bps(51, 1, 1.0) * 0.5e-3)


# ---------- Wi-Fi HaLow -----------------------------------------------------
@pytest.mark.parametrize(
    ('mcs', 'bw', 'rate_kbps'),
    [(0, 1e6, 300), (7, 1e6, 3000), (9, 1e6, 4000), (10, 1e6, 150),
     (0, 2e6, 650), (7, 2e6, 6500), (0, 4e6, 1350), (0, 8e6, 2925)],
)
def test_halow_data_rates(mcs, bw, rate_kbps):
    assert halow.data_rate_bps(mcs, bw) == pytest.approx(rate_kbps * 1e3)


def test_halow_short_guard_interval_is_faster():
    assert halow.data_rate_bps(7, 2e6, 'short') == pytest.approx(6500e3 * 40 / 36)


def test_halow_invalid_mcs_combinations():
    assert not halow.is_valid_mcs(9, 2e6)
    assert not halow.is_valid_mcs(10, 2e6)
    assert halow.is_valid_mcs(9, 1e6)
    with pytest.raises(ValueError):
        halow.data_rate_bps(9, 2e6)
    with pytest.raises(ValueError):
        halow.data_rate_bps(0, 3e6)


def test_halow_sensitivity():
    assert halow.sensitivity_dbm(0, 2e6) == pytest.approx(-92)
    assert halow.sensitivity_dbm(10, 1e6) == pytest.approx(halow.sensitivity_dbm(0, 1e6) - 3)
    table = halow.mcs_table(1e6)
    sens = [m.sensitivity_dbm for m in table]
    assert sens == sorted(sens)  # faster MCS needs more power


def test_halow_mcs_selection():
    assert halow.select_mcs(-120, 1e6) is None
    assert halow.select_mcs(-97, 1e6).index == 10
    assert halow.select_mcs(-30, 1e6).index == 9
    assert halow.select_mcs(-30, 2e6).index == 8


def test_halow_timing():
    assert halow.DIFS_S == pytest.approx(264e-6)
    assert halow.preamble_duration_s(1e6) == pytest.approx(560e-6)
    assert halow.preamble_duration_s(2e6) == pytest.approx(240e-6)


def test_halow_frame_duration():
    mcs = halow.mcs_table(2e6)[0]  # MCS 0, 650 kbps, 26 bits/symbol
    bits = 8 * (100 + 30) + 22
    symbols = math.ceil(bits / 26)
    assert halow.ppdu_duration_s(100, mcs) == pytest.approx(240e-6 + symbols * 40e-6)
    assert halow.ppdu_duration_s(200, mcs) > halow.ppdu_duration_s(100, mcs)
    assert halow.ack_duration_s(1e6) > halow.ack_duration_s(2e6)
