"""Small-scale (fast) fading.

Line of sight links follow a Rician distribution and NLOS links a
Rayleigh distribution (Rician with K = 0). The Ricean K-factor is
log-normal with the parameters of 3GPP TR 38.901 Table 7.5-6:

    scenario   mu_K (dB)   sigma_K (dB)
    UMa        9           3.5
    UMi        9           5
    RMa        7           4
    InH        7           4

Time correlation follows the Clarke/Jakes model: the scattered component
is a first-order Gauss-Markov process with coefficient

    rho = J0(2 pi f_D dt),     f_D = v f_c / c

so static nodes (v = 0) keep the same fading value over time.

All gains are power gains normalized to unit mean (E[|h|^2] = 1).
"""

from __future__ import annotations

import cmath
import math
import random
from dataclasses import dataclass, field

import numpy as np

from .base import SPEED_OF_LIGHT

K_FACTOR_DB = {
    'UMa': (9.0, 3.5),
    'UMi': (9.0, 5.0),
    'RMa': (7.0, 4.0),
    'InH': (7.0, 4.0),
}

_J0_GRID = np.linspace(0.0, math.pi, 513)


def bessel_j0(x: float) -> float:
    """Bessel function of the first kind, order 0.

    Uses the integral form J0(x) = (1/pi) * int_0^pi cos(x sin t) dt,
    evaluated with the trapezoidal rule (accurate to ~1e-10 for |x| < 50).
    """
    values = np.cos(x * np.sin(_J0_GRID))
    step = _J0_GRID[1] - _J0_GRID[0]
    integral = step * (values.sum() - 0.5 * (values[0] + values[-1]))
    return float(integral / math.pi)


def doppler_frequency_hz(speed_mps: float, frequency_hz: float) -> float:
    """Maximum Doppler shift f_D = v f_c / c."""
    if speed_mps < 0:
        raise ValueError('speed must be >= 0')
    return speed_mps * frequency_hz / SPEED_OF_LIGHT


def sample_k_factor_db(scenario: str, rng: random.Random) -> float:
    """Draw a K-factor (dB) from the TR 38.901 log-normal distribution."""
    try:
        mu, sigma = K_FACTOR_DB[scenario]
    except KeyError:
        raise ValueError(f'no K-factor for scenario {scenario!r}') from None
    return rng.gauss(mu, sigma)


def _complex_gauss(rng: random.Random) -> complex:
    """CN(0, 1): unit-power circularly symmetric complex Gaussian."""
    s = 1 / math.sqrt(2)
    return complex(rng.gauss(0, s), rng.gauss(0, s))


def rician_power_gain(k_linear: float, rng: random.Random) -> float:
    """One sample of |h|^2 for a Rician channel with factor K (linear)."""
    if k_linear < 0:
        raise ValueError('K must be >= 0')
    los = math.sqrt(k_linear / (k_linear + 1))
    scatter = math.sqrt(1 / (k_linear + 1)) * _complex_gauss(rng)
    phase = cmath.exp(1j * rng.uniform(0, 2 * math.pi))
    return abs(los * phase + scatter) ** 2


def rayleigh_power_gain(rng: random.Random) -> float:
    """One sample of |h|^2 for a Rayleigh channel (exponential, mean 1)."""
    return rician_power_gain(0.0, rng)


def power_gain_db(gain_linear: float) -> float:
    return 10 * math.log10(max(gain_linear, 1e-30))


@dataclass
class FadingProcess:
    """Time-correlated Rician/Rayleigh fading for one link.

    Call ``gain_db(t)`` with non-decreasing times; the process evolves
    according to the Jakes correlation between consecutive calls.
    """

    k_linear: float
    doppler_hz: float
    rng: random.Random
    _scatter: complex = field(init=False)
    _los_phase: complex = field(init=False)
    _last_t: float | None = field(default=None, init=False)

    def __post_init__(self):
        if self.k_linear < 0:
            raise ValueError('K must be >= 0')
        if self.doppler_hz < 0:
            raise ValueError('Doppler must be >= 0')
        self._scatter = _complex_gauss(self.rng)
        self._los_phase = cmath.exp(1j * self.rng.uniform(0, 2 * math.pi))

    @classmethod
    def for_link(
        cls,
        scenario: str,
        los: bool,
        speed_mps: float,
        frequency_hz: float,
        rng: random.Random,
    ) -> FadingProcess:
        """Build the process of a link using TR 38.901 parameters."""
        k_lin = 10 ** (sample_k_factor_db(scenario, rng) / 10) if los else 0.0
        fd = doppler_frequency_hz(speed_mps, frequency_hz)
        return cls(k_linear=k_lin, doppler_hz=fd, rng=rng)

    def correlation(self, dt: float) -> float:
        return bessel_j0(2 * math.pi * self.doppler_hz * dt)

    def _advance(self, t: float) -> None:
        if self._last_t is None:
            self._last_t = t
            return
        dt = t - self._last_t
        if dt < 0:
            raise ValueError('time must be non-decreasing')
        if dt > 0 and self.doppler_hz > 0:
            rho = self.correlation(dt)
            innovation = math.sqrt(max(1 - rho**2, 0.0)) * _complex_gauss(self.rng)
            self._scatter = rho * self._scatter + innovation
        self._last_t = t

    def gain_linear(self, t: float) -> float:
        self._advance(t)
        k = self.k_linear
        los = math.sqrt(k / (k + 1)) * self._los_phase
        scatter = math.sqrt(1 / (k + 1)) * self._scatter
        return abs(los + scatter) ** 2

    def gain_db(self, t: float) -> float:
        return power_gain_db(self.gain_linear(t))
