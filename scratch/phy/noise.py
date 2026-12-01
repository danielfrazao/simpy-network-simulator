"""Thermal noise.

    N = k T B F

In dBm: N = 10 log10(k T * 1000) + 10 log10(B) + NF, which is the well
known -174 dBm/Hz + 10 log10(B) + NF at T = 290 K.
"""

from __future__ import annotations

import math

BOLTZMANN = 1.380649e-23  # J/K
REFERENCE_TEMPERATURE_K = 290.0


def noise_density_dbm_hz(temperature_k: float = REFERENCE_TEMPERATURE_K) -> float:
    """Thermal noise power spectral density, in dBm/Hz."""
    if temperature_k <= 0:
        raise ValueError('temperature must be > 0 K')
    return 10 * math.log10(BOLTZMANN * temperature_k * 1000)


def noise_power_dbm(
    bandwidth_hz: float,
    noise_figure_db: float = 0.0,
    temperature_k: float = REFERENCE_TEMPERATURE_K,
) -> float:
    """Noise power at the receiver over ``bandwidth_hz``, in dBm."""
    if bandwidth_hz <= 0:
        raise ValueError('bandwidth must be > 0')
    if noise_figure_db < 0:
        raise ValueError('noise figure must be >= 0 dB')
    return (
        noise_density_dbm_hz(temperature_k)
        + 10 * math.log10(bandwidth_hz)
        + noise_figure_db
    )
