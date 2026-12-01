"""Tests of the fast fading model."""

import random
import statistics

import pytest
from radio.fading import (
    FadingProcess,
    bessel_j0,
    doppler_frequency_hz,
    rayleigh_power_gain,
    rician_power_gain,
    sample_k_factor_db,
)

C = 299_792_458.0


# ---------- fast fading -----------------------------------------------------
def test_bessel_j0_known_values():
    assert bessel_j0(0) == pytest.approx(1.0)
    assert bessel_j0(2.404825557695773) == pytest.approx(0.0, abs=1e-9)
    assert bessel_j0(10) == pytest.approx(-0.2459357644513483, abs=1e-9)


def test_doppler_frequency():
    assert doppler_frequency_hz(30, 3e9) == pytest.approx(30 * 3e9 / C)
    with pytest.raises(ValueError):
        doppler_frequency_hz(-1, 3e9)


@pytest.mark.parametrize('k', [0.0, 1.0, 10.0])
def test_fading_has_unit_mean_power(k):
    rng = random.Random(6)
    samples = [rician_power_gain(k, rng) for _ in range(30000)]
    assert statistics.fmean(samples) == pytest.approx(1.0, rel=0.03)


def test_rician_fades_less_than_rayleigh():
    rng = random.Random(7)
    rayleigh = [rayleigh_power_gain(rng) for _ in range(20000)]
    rician = [rician_power_gain(10.0, rng) for _ in range(20000)]
    assert statistics.pvariance(rician) < statistics.pvariance(rayleigh)


def test_k_factor_distribution():
    rng = random.Random(8)
    samples = [sample_k_factor_db('UMi', rng) for _ in range(20000)]
    assert statistics.fmean(samples) == pytest.approx(9.0, abs=0.15)
    assert statistics.pstdev(samples) == pytest.approx(5.0, abs=0.15)
    with pytest.raises(ValueError):
        sample_k_factor_db('XYZ', rng)


def test_static_link_keeps_fading_constant():
    process = FadingProcess.for_link('UMa', True, 0.0, 3.5e9, random.Random(9))
    values = {round(process.gain_db(t), 12) for t in (0, 1, 5, 50)}
    assert len(values) == 1


def test_fading_process_decorrelates_with_speed():
    process = FadingProcess(k_linear=0.0, doppler_hz=100.0, rng=random.Random(10))
    first = process.gain_db(0.0)
    later = process.gain_db(1.0)
    assert first != later
    with pytest.raises(ValueError):
        process.gain_db(0.5)  # time must not go back
