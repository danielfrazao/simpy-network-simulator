"""Tests of the 5G NR model (3GPP TR 38.901), including O2I penetration."""

import math
import random
import statistics

import pytest
from radio import NR5GProfile, O2IPenetration, create_radio
from radio.o2i import material_loss_db

C = 299_792_458.0
DISTANCES = [1, 10, 50, 100, 300, 1000]


def test_5g_is_registered():
    assert isinstance(create_radio('5G', scenario='UMi'), NR5GProfile)


# ---------- 5G NR (3GPP TR 38.901) -------------------------------------
def test_5g_uma_los_matches_38901_formula():
    radio = NR5GProfile(scenario='UMa', frequency_hz=3.5e9)
    d2d = 100.0
    d3d = math.hypot(d2d, 25 - 1.5)
    expected = 28.0 + 22 * math.log10(d3d) + 20 * math.log10(3.5)
    assert radio.mean_path_loss_db(d2d, los=True) == pytest.approx(expected)


def test_5g_inh_nlos_matches_38901_formula():
    radio = NR5GProfile(scenario='InH', frequency_hz=28e9)
    d3d = math.hypot(30, 3 - 1)
    expected = 17.3 + 38.3 * math.log10(d3d) + 24.9 * math.log10(28)
    assert radio.mean_path_loss_db(30, los=False) == pytest.approx(expected)


@pytest.mark.parametrize('scenario', ['UMa', 'UMi', 'InH'])
def test_5g_nlos_loss_is_never_below_los(scenario):
    radio = NR5GProfile(scenario=scenario)
    for d in DISTANCES:
        assert radio.mean_path_loss_db(d, False) >= radio.mean_path_loss_db(d, True)


@pytest.mark.parametrize('scenario', ['UMa', 'UMi', 'InH'])
def test_5g_los_probability_is_valid(scenario):
    radio = NR5GProfile(scenario=scenario)
    probs = [radio.los_probability(d) for d in DISTANCES]
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert probs[0] == 1.0
    assert probs[-1] < probs[0]


def test_5g_los_mode_forces_state():
    assert NR5GProfile(los_mode='los').los_probability(1000) == 1.0
    assert NR5GProfile(los_mode='nlos').los_probability(1) == 0.0


def test_5g_higher_frequency_means_more_loss():
    low = NR5GProfile(frequency_hz=3.5e9)
    high = NR5GProfile(frequency_hz=28e9)
    assert high.mean_path_loss_db(100, True) > low.mean_path_loss_db(100, True)


def test_5g_invalid_parameters_raise():
    with pytest.raises(ValueError):
        NR5GProfile(scenario='SMa')
    with pytest.raises(ValueError):
        NR5GProfile(frequency_hz=200e9)


def test_5g_path_loss_increases_with_distance():
    radio = create_radio('5g', los_mode='los')
    losses = [radio.path_loss_db(d) for d in DISTANCES[1:]]
    assert losses == sorted(losses)


def test_5g_rssi_decreases_with_distance():
    radio = create_radio('5g')
    assert radio.rssi_dbm(5) > radio.rssi_dbm(50) > radio.rssi_dbm(500)


def test_5g_same_seed_gives_same_rssi():
    radio = create_radio('5g')
    a = [radio.rssi_dbm(d, random.Random(3)) for d in DISTANCES]
    b = [radio.rssi_dbm(d, random.Random(3)) for d in DISTANCES]
    assert a == b


# ---------- RMa -----------------------------------------------------------
def test_rma_breakpoint_distance():
    radio = NR5GProfile(scenario='RMa', frequency_hz=3.5e9)
    expected = 2 * math.pi * 35 * 1.5 * 3.5e9 / C
    assert radio.breakpoint_distance_m() == pytest.approx(expected)


def test_rma_los_pl1_matches_formula():
    radio = NR5GProfile(scenario='RMa', frequency_hz=2e9)
    d3d = math.hypot(500, 35 - 1.5)
    h = 5.0
    expected = (
        20 * math.log10(40 * math.pi * d3d * 2 / 3)
        + min(0.03 * h**1.72, 10) * math.log10(d3d)
        - min(0.044 * h**1.72, 14.77)
        + 0.002 * math.log10(h) * d3d
    )
    assert radio.mean_path_loss_db(500, los=True) == pytest.approx(expected)


def test_rma_los_is_continuous_at_breakpoint():
    radio = NR5GProfile(scenario='RMa', frequency_hz=0.7e9)
    dbp = radio.breakpoint_distance_m()
    before = radio.mean_path_loss_db(dbp * 0.9999, True)
    after = radio.mean_path_loss_db(dbp * 1.0001, True)
    assert after == pytest.approx(before, abs=0.1)


def test_rma_nlos_matches_formula():
    radio = NR5GProfile(scenario='RMa', frequency_hz=2e9, los_mode='nlos')
    d3d = math.hypot(2000, 35 - 1.5)
    w, h, h_bs, h_ut = 20, 5, 35, 1.5
    pl_nlos = (
        161.04 - 7.1 * math.log10(w) + 7.5 * math.log10(h)
        - (24.37 - 3.7 * (h / h_bs) ** 2) * math.log10(h_bs)
        + (43.42 - 3.1 * math.log10(h_bs)) * (math.log10(d3d) - 3)
        + 20 * math.log10(2) - (3.2 * (math.log10(11.75 * h_ut)) ** 2 - 4.97)
    )
    pl = radio.mean_path_loss_db(2000, los=False)
    assert pl == pytest.approx(max(pl_nlos, radio.mean_path_loss_db(2000, True)))


def test_rma_shadowing_changes_after_breakpoint():
    radio = NR5GProfile(scenario='RMa', frequency_hz=0.7e9)
    dbp = radio.breakpoint_distance_m()
    assert radio.shadowing_std_db(dbp / 2, True) == 4.0
    assert radio.shadowing_std_db(dbp * 2, True) == 6.0
    assert radio.shadowing_std_db(100, False) == 8.0


def test_rma_los_probability():
    radio = NR5GProfile(scenario='RMa')
    assert radio.los_probability(10) == 1.0
    assert radio.los_probability(1010) == pytest.approx(math.exp(-1))


def test_rma_parameter_ranges():
    with pytest.raises(ValueError):
        NR5GProfile(scenario='RMa', frequency_hz=40e9)
    with pytest.raises(ValueError):
        NR5GProfile(scenario='RMa', rma_street_width_m=60)


# ---------- InH open office ------------------------------------------------
def test_inh_open_office_los_probability():
    radio = NR5GProfile(scenario='InH', indoor_layout='open')
    assert radio.los_probability(5) == 1.0
    assert radio.los_probability(30) == pytest.approx(math.exp(-25 / 70.8))
    assert radio.los_probability(100) == pytest.approx(math.exp(-51 / 211.7) * 0.54)


def test_open_office_is_more_los_than_mixed():
    mixed = NR5GProfile(scenario='InH', indoor_layout='mixed')
    open_ = NR5GProfile(scenario='InH', indoor_layout='open')
    for d in (3, 10, 40, 80):
        assert open_.los_probability(d) >= mixed.los_probability(d)


# ---------- O2I -------------------------------------------------------------
def test_material_losses():
    assert material_loss_db('glass', 10e9) == pytest.approx(4.0)
    assert material_loss_db('concrete', 10e9) == pytest.approx(45.0)
    with pytest.raises(ValueError):
        material_loss_db('steel', 1e9)


def test_o2i_low_loss_through_wall():
    o2i = O2IPenetration('low', 3.5e9)
    l_glass = 2 + 0.2 * 3.5
    l_concrete = 5 + 4 * 3.5
    expected = 5 - 10 * math.log10(0.3 * 10 ** (-l_glass / 10) + 0.7 * 10 ** (-l_concrete / 10))
    assert o2i.through_wall_loss_db == pytest.approx(expected)
    assert o2i.mean_loss_db() == pytest.approx(expected + 0.5 * 25 / 3)


def test_o2i_high_loss_exceeds_low_loss():
    for f in (1e9, 3.5e9, 28e9):
        assert O2IPenetration('high', f).mean_loss_db() > O2IPenetration('low', f).mean_loss_db()


def test_o2i_indoor_distance_mean():
    o2i = O2IPenetration('low', 3.5e9)
    rng = random.Random(4)
    samples = [o2i.sample_indoor_distance_m(rng) for _ in range(20000)]
    assert statistics.fmean(samples) == pytest.approx(25 / 3, rel=0.03)
    assert all(0 <= s <= 25 for s in samples)


def test_o2i_car_penetration_statistics():
    o2i = O2IPenetration('car', 3.5e9)
    rng = random.Random(5)
    samples = [o2i.sample_loss_db(rng) for _ in range(20000)]
    assert statistics.fmean(samples) == pytest.approx(9.0, abs=0.15)
    assert statistics.pstdev(samples) == pytest.approx(5.0, abs=0.15)


def test_profile_with_o2i_adds_loss():
    outdoor = NR5GProfile(scenario='UMi')
    indoor = NR5GProfile(scenario='UMi', o2i='high')
    expected = indoor.penetration.mean_loss_db()
    assert indoor.mean_path_loss_db(100, True) - outdoor.mean_path_loss_db(100, True) == (
        pytest.approx(expected)
    )
    assert indoor.shadowing_std_db(100, True) == pytest.approx(math.hypot(4.0, 6.5))


def test_o2i_not_allowed_indoors():
    with pytest.raises(ValueError):
        NR5GProfile(scenario='InH', o2i='low')
