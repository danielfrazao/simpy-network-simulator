"""Common interface for all radio technologies.

Every technology implements three methods:

  * ``mean_path_loss_db(distance_m, los)`` - deterministic path loss (dB)
  * ``shadowing_std_db(distance_m, los)``  - shadow-fading std. dev. (dB)
  * ``los_probability(distance_m)``        - probability of line of sight

The base class combines them into ``path_loss_db`` and ``rssi_dbm``:

    RSSI = P_tx - (PL_mean + X_sigma),   X_sigma ~ N(0, sigma^2)

Without ``rng`` the result is deterministic (no shadowing, LOS when
P_LOS >= 0.5). With ``rng`` the LOS state and the shadowing are random.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod

SPEED_OF_LIGHT = 299_792_458.0  # m/s


class RadioProfile(ABC):
    """Abstract radio technology (subclasses are frozen dataclasses)."""

    name: str = 'radio'
    tx_power_dbm: float
    frequency_hz: float
    bandwidth_hz: float = 1e6
    noise_figure_db: float = 9.0

    @abstractmethod
    def mean_path_loss_db(self, distance_m: float, los: bool) -> float:
        """Path loss without shadowing, in dB."""

    @abstractmethod
    def shadowing_std_db(self, distance_m: float, los: bool) -> float:
        """Standard deviation of the log-normal shadowing, in dB."""

    def los_probability(self, distance_m: float) -> float:  # noqa: ARG002
        """Probability of line of sight (default: always LOS)."""
        return 1.0

    def is_los(self, distance_m: float, rng: random.Random | None = None) -> bool:
        p = self.los_probability(distance_m)
        if rng is None:
            return p >= 0.5
        return rng.random() < p

    def path_loss_db(
        self,
        distance_m: float,
        rng: random.Random | None = None,
        los: bool | None = None,
    ) -> float:
        """Path loss in dB (with shadowing when ``rng`` is given)."""
        if distance_m < 0:
            raise ValueError('distance must be >= 0')
        if los is None:
            los = self.is_los(distance_m, rng)
        pl = self.mean_path_loss_db(distance_m, los)
        if rng is not None:
            std = self.shadowing_std_db(distance_m, los)
            if std > 0:
                pl += rng.gauss(0.0, std)
        return pl

    def rssi_dbm(
        self,
        distance_m: float,
        rng: random.Random | None = None,
        los: bool | None = None,
    ) -> float:
        """Received signal strength in dBm."""
        return self.tx_power_dbm - self.path_loss_db(distance_m, rng, los)

    def describe(self) -> str:
        return f'{self.name} @ {self.frequency_hz / 1e9:.3f} GHz, {self.tx_power_dbm:.1f} dBm'
