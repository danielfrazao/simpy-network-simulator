"""Tests of the radio interface and the Wi-Fi HaLow (IEEE 802.11ah) model."""

import math
import random

import pytest
from main_simulation import parse_args
from radio import WifiHaLowProfile, available_radios, create_radio

DISTANCES = [1, 10, 50, 100, 300, 1000]


# ---------- registry ----------------------------------------------------
def test_wifi_is_registered():
    assert 'wifi' in available_radios()
    assert isinstance(create_radio('WIFI'), WifiHaLowProfile)


def test_unknown_radio_raises():
    with pytest.raises(ValueError, match='unknown radio'):
        create_radio('lora')


def test_radio_command_line_argument():
    assert parse_args(['--radio=WIFI']).radio == 'wifi'
    with pytest.raises(SystemExit):
        parse_args(['--radio=lora'])


# ---------- Wi-Fi HaLow (IEEE 802.11ah) --------------------------------
def test_halow_pico_matches_tgah_formula():
    radio = WifiHaLowProfile(scenario='pico', frequency_hz=900e6)
    assert radio.mean_path_loss_db(100, True) == pytest.approx(23.3 + 36.7 * 2)


def test_halow_macro_matches_tgah_formula():
    radio = WifiHaLowProfile(scenario='macro', frequency_hz=868e6)
    expected = 8.0 + 37.6 * 2 + 21 * math.log10(868 / 900)
    assert radio.mean_path_loss_db(100, True) == pytest.approx(expected)


def test_halow_indoor_is_continuous_at_breakpoint():
    radio = WifiHaLowProfile(scenario='indoor')
    assert radio.mean_path_loss_db(10.0, True) == pytest.approx(
        radio.mean_path_loss_db(10.0 + 1e-9, True), abs=1e-6
    )


def test_halow_rejects_non_sub_ghz_frequency():
    with pytest.raises(ValueError):
        WifiHaLowProfile(frequency_hz=2.4e9)

def test_halow_rejects_invalid_bandwidth():
    with pytest.raises(ValueError):
        WifiHaLowProfile(bandwidth_hz=3e6)


# ---------- common behavior --------------------------------------------
def test_path_loss_increases_with_distance():
    radio = create_radio('wifi')
    losses = [radio.path_loss_db(d) for d in DISTANCES[1:]]
    assert losses == sorted(losses)


def test_rssi_decreases_with_distance():
    radio = create_radio('wifi')
    assert radio.rssi_dbm(5) > radio.rssi_dbm(50) > radio.rssi_dbm(500)


def test_same_seed_gives_same_rssi():
    radio = create_radio('wifi')
    a = [radio.rssi_dbm(d, random.Random(3)) for d in DISTANCES]
    b = [radio.rssi_dbm(d, random.Random(3)) for d in DISTANCES]
    assert a == b


def test_shadowing_has_expected_spread():
    radio = WifiHaLowProfile(scenario='pico')
    rng = random.Random(0)
    samples = [radio.path_loss_db(100, rng) for _ in range(5000)]
    mean = sum(samples) / len(samples)
    std = math.sqrt(sum((s - mean) ** 2 for s in samples) / len(samples))
    assert mean == pytest.approx(radio.mean_path_loss_db(100, True), abs=0.5)
    assert std == pytest.approx(8.0, abs=0.5)
