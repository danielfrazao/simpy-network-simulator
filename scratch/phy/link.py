"""Link budget, SINR and spectral efficiency.

Spectral efficiency models:

  * Shannon:           C/B = log2(1 + SINR)
  * Attenuated Shannon (3GPP TR 36.942 Annex A.1):

        Thr = 0                        SINR < SINR_min
        Thr = alpha log2(1 + SINR)     SINR_min <= SINR < SINR_max
        Thr = Thr_max                  SINR >= SINR_max

    with alpha = 0.6, SINR_min = -10 dB, Thr_max = 4.4 bps/Hz (baseline
    values of the report). SINR_max is where alpha log2(1+SINR) reaches
    Thr_max.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from .noise import noise_power_dbm
from .units import db_to_linear, dbm_to_mw, linear_to_db, mw_to_dbm


@dataclass(frozen=True)
class LinkBudget:
    """Received power of a link, in dB terms."""

    tx_power_dbm: float
    path_loss_db: float
    tx_antenna_gain_dbi: float = 0.0
    rx_antenna_gain_dbi: float = 0.0
    fading_db: float = 0.0
    other_losses_db: float = 0.0

    @property
    def rx_power_dbm(self) -> float:
        return (
            self.tx_power_dbm
            + self.tx_antenna_gain_dbi
            + self.rx_antenna_gain_dbi
            + self.fading_db
            - self.path_loss_db
            - self.other_losses_db
        )

    @property
    def coupling_loss_db(self) -> float:
        """Path loss minus antenna gains (used for MCL comparisons)."""
        return self.path_loss_db - self.tx_antenna_gain_dbi - self.rx_antenna_gain_dbi

    def snr_db(self, bandwidth_hz: float, noise_figure_db: float) -> float:
        return self.rx_power_dbm - noise_power_dbm(bandwidth_hz, noise_figure_db)


def sinr_db(
    signal_dbm: float,
    interference_dbm: Iterable[float],
    noise_dbm: float,
) -> float:
    """SINR in dB; interference and noise are added in linear scale."""
    denominator_mw = dbm_to_mw(noise_dbm) + sum(
        dbm_to_mw(i) for i in interference_dbm
    )
    return signal_dbm - mw_to_dbm(denominator_mw)


def shannon_efficiency(sinr_value_db: float) -> float:
    """Shannon spectral efficiency, bps/Hz."""
    return math.log2(1 + db_to_linear(sinr_value_db))


@dataclass(frozen=True)
class AttenuatedShannon:
    """Truncated/attenuated Shannon bound (TR 36.942 Annex A.1)."""

    alpha: float = 0.6
    sinr_min_db: float = -10.0
    max_efficiency: float = 4.4

    def __post_init__(self):
        if not 0 < self.alpha <= 1:
            raise ValueError('alpha must be in (0, 1]')
        if self.max_efficiency <= 0:
            raise ValueError('max_efficiency must be > 0')

    @property
    def sinr_max_db(self) -> float:
        return linear_to_db(2 ** (self.max_efficiency / self.alpha) - 1)

    def efficiency(self, sinr_value_db: float) -> float:
        """Spectral efficiency in bps/Hz."""
        if sinr_value_db < self.sinr_min_db:
            return 0.0
        if sinr_value_db >= self.sinr_max_db:
            return self.max_efficiency
        return self.alpha * shannon_efficiency(sinr_value_db)

    def throughput_bps(self, sinr_value_db: float, bandwidth_hz: float) -> float:
        if bandwidth_hz <= 0:
            raise ValueError('bandwidth must be > 0')
        return self.efficiency(sinr_value_db) * bandwidth_hz
