"""Tests of the NB-IoT and LTE-M models (3GPP Rel-13)."""

import math

import pytest
from radio import LTEMProfile, NBIoTProfile, create_radio
from radio.cellular_iot import LEGACY_MCL_DB, tr36942_macro_path_loss_db


# ---------- NB-IoT / LTE-M --------------------------------------------------
def test_tr36942_gives_classic_900mhz_formula():
    for r_km in (0.5, 1, 3):
        expected = 120.9 + 37.6 * math.log10(r_km)
        assert tr36942_macro_path_loss_db(r_km * 1000, 900e6, 15) == pytest.approx(
            expected, abs=0.05
        )


def test_nbiot_path_loss_includes_extra_loss():
    base = NBIoTProfile()
    deep = NBIoTProfile(extra_loss_db=20)
    assert deep.mean_path_loss_db(1000, True) - base.mean_path_loss_db(1000, True) == (
        pytest.approx(20)
    )


@pytest.mark.parametrize(
    ('coupling_loss', 'expected'),
    [(140, 1), (144, 1), (145, 2), (150, 4), (160, 64), (164, 128), (165, 0)],
)
def test_nbiot_repetitions(coupling_loss, expected):
    assert NBIoTProfile().repetitions_needed(coupling_loss) == expected


def test_nbiot_coverage_classes():
    radio = NBIoTProfile()
    assert radio.coverage_class(140).level == 0
    assert radio.coverage_class(150).level == 1
    assert radio.coverage_class(160).level == 2
    assert not radio.coverage_class(170).in_coverage


def test_ltem_ce_modes():
    radio = LTEMProfile()
    assert radio.ce_mode(LEGACY_MCL_DB) == 'A'
    assert radio.ce_mode(150) == 'B'
    assert radio.ce_mode(156) is None


def test_effective_rate_drops_with_repetitions():
    radio = NBIoTProfile()
    assert radio.effective_rate_bps(140) == pytest.approx(62.5e3)
    assert radio.effective_rate_bps(150) == pytest.approx(62.5e3 / 4)
    assert radio.effective_rate_bps(170) == 0.0
    assert radio.effective_rate_bps(140, uplink=False) == pytest.approx(25.5e3)


def test_nbiot_reaches_further_than_ltem():
    assert NBIoTProfile().max_coupling_loss_db > LTEMProfile().max_coupling_loss_db


def test_cellular_iot_power_classes():
    with pytest.raises(ValueError):
        NBIoTProfile(tx_power_dbm=30)
    with pytest.raises(ValueError):
        LTEMProfile(tx_power_dbm=14)
    assert NBIoTProfile(tx_power_dbm=14).tx_power_dbm == 14


def test_cellular_iot_created_from_registry():
    assert isinstance(create_radio('nbiot'), NBIoTProfile)
    assert isinstance(create_radio('ltem'), LTEMProfile)
