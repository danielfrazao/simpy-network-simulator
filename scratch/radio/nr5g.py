"""5G NR radio based on 3GPP TR 38.901 (V17), section 7.4.

Implemented scenarios (Table 7.4.1-1 path loss, Table 7.4.2-1 LOS
probability):

  * ``UMa`` - Urban Macro                     (h_BS = 25 m)
  * ``UMi`` - Urban Micro, street canyon      (h_BS = 10 m)
  * ``RMa`` - Rural Macro                     (h_BS = 35 m)
  * ``InH`` - Indoor Hotspot, office          (h_BS = 3 m)
              ``indoor_layout`` = ``'mixed'`` or ``'open'`` (LOS prob.)

Optional outdoor-to-indoor penetration (section 7.4.3) through the
``o2i`` field: ``None``, ``'low'``, ``'high'`` or ``'car'``.

Units follow the standard: f_c in GHz, distances and heights in meters.
Valid for 0.5 GHz <= f_c <= 100 GHz (RMa: up to 30 GHz). 2D distances
below the minimum of the model (10 m outdoor, 1 m indoor) are clamped.

LOS mode:
  * ``'auto'`` - LOS probability from Table 7.4.2-1 (default)
  * ``'los'``  - always line of sight
  * ``'nlos'`` - never line of sight

Default transmit powers are typical calibration values (TR 38.901 /
TR 38.802): 46 dBm UMa/RMa, 44 dBm UMi, 24 dBm InH. Noise figure
defaults to 9 dB (UE receiver, TR 38.802 calibration).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .base import SPEED_OF_LIGHT, RadioProfile
from .o2i import O2IPenetration

SCENARIOS = ('UMa', 'UMi', 'RMa', 'InH')
LOS_MODES = ('auto', 'los', 'nlos')
INDOOR_LAYOUTS = ('mixed', 'open')

# scenario: (tx_power_dbm, bs_height_m, ut_height_m, min_distance_2d_m)
_DEFAULTS = {
    'UMa': (46.0, 25.0, 1.5, 10.0),
    'UMi': (44.0, 10.0, 1.5, 10.0),
    'RMa': (46.0, 35.0, 1.5, 10.0),
    'InH': (24.0, 3.0, 1.0, 1.0),
}

# scenario: (sigma_LOS, sigma_NLOS) in dB. RMa LOS uses 4 dB before and
# 6 dB after the breakpoint (handled in ``shadowing_std_db``).
_SHADOWING = {
    'UMa': (4.0, 6.0),
    'UMi': (4.0, 7.82),
    'RMa': (4.0, 8.0),
    'InH': (3.0, 8.03),
}

_ENV_HEIGHT_M = 1.0  # effective environment height h_E (UMa / UMi)


@dataclass(frozen=True)
class NR5GProfile(RadioProfile):
    """5G NR link following 3GPP TR 38.901."""

    scenario: str = 'UMa'
    frequency_hz: float = 3.5e9  # FR1, band n78
    tx_power_dbm: float | None = None
    bs_height_m: float | None = None
    ut_height_m: float | None = None
    los_mode: str = 'auto'
    indoor_layout: str = 'mixed'
    o2i: str | None = None
    bandwidth_hz: float = 20e6
    subcarrier_spacing_hz: float = 30e3
    noise_figure_db: float = 9.0
    # RMa only: average building height and street width (meters)
    rma_building_height_m: float = 5.0
    rma_street_width_m: float = 20.0

    name = '5G NR (3GPP TR 38.901)'

    def __post_init__(self):
        if self.scenario not in SCENARIOS:
            raise ValueError(f'scenario must be one of {SCENARIOS}')
        if self.los_mode not in LOS_MODES:
            raise ValueError(f'los_mode must be one of {LOS_MODES}')
        if self.indoor_layout not in INDOOR_LAYOUTS:
            raise ValueError(f'indoor_layout must be one of {INDOOR_LAYOUTS}')
        if not 0.5e9 <= self.frequency_hz <= 100e9:
            raise ValueError('TR 38.901 is valid for 0.5-100 GHz')
        if self.scenario == 'RMa' and self.frequency_hz > 30e9:
            raise ValueError('the RMa model is only validated up to 30 GHz')
        if self.scenario == 'InH' and self.o2i is not None:
            raise ValueError('O2I penetration does not apply to InH')
        if self.bandwidth_hz <= 0:
            raise ValueError('bandwidth_hz must be > 0')
        if self.subcarrier_spacing_hz not in (15e3, 30e3, 60e3, 120e3, 240e3):
            raise ValueError('subcarrier spacing must be 15/30/60/120/240 kHz')

        tx, h_bs, h_ut, _ = _DEFAULTS[self.scenario]
        for attr, default in (
            ('tx_power_dbm', tx),
            ('bs_height_m', h_bs),
            ('ut_height_m', h_ut),
        ):
            if getattr(self, attr) is None:
                object.__setattr__(self, attr, default)

        if self.bs_height_m <= self.ut_height_m:
            raise ValueError('bs_height_m must be greater than ut_height_m')
        if self.scenario == 'RMa':
            if not 5 <= self.rma_building_height_m <= 50:
                raise ValueError('RMa building height must be 5-50 m')
            if not 5 <= self.rma_street_width_m <= 50:
                raise ValueError('RMa street width must be 5-50 m')
            if not 10 <= self.bs_height_m <= 150:
                raise ValueError('RMa h_BS must be 10-150 m')
            if not 1 <= self.ut_height_m <= 10:
                raise ValueError('RMa h_UT must be 1-10 m')

        penetration = None
        if self.o2i is not None:
            penetration = O2IPenetration(
                model=self.o2i,
                frequency_hz=self.frequency_hz,
                max_indoor_distance_m=10.0 if self.scenario == 'RMa' else 25.0,
            )
        object.__setattr__(self, '_penetration', penetration)

    # ---- helpers -----------------------------------------------------
    @property
    def fc_ghz(self) -> float:
        return self.frequency_hz / 1e9

    @property
    def penetration(self) -> O2IPenetration | None:
        return self._penetration

    def _d2d(self, distance_m: float) -> float:
        return max(distance_m, _DEFAULTS[self.scenario][3])

    def _d3d(self, d2d: float) -> float:
        return math.hypot(d2d, self.bs_height_m - self.ut_height_m)

    def breakpoint_distance_m(self) -> float:
        """Breakpoint distance (notes 1 and 5 of Table 7.4.1-1).

        UMa / UMi: d'_BP = 4 h'_BS h'_UT f_c / c, with h' = h - h_E.
        RMa:       d_BP  = 2 pi h_BS h_UT f_c / c.
        InH has no breakpoint (returns 0).
        """
        if self.scenario == 'InH':
            return 0.0
        if self.scenario == 'RMa':
            return (
                2 * math.pi * self.bs_height_m * self.ut_height_m
                * self.frequency_hz / SPEED_OF_LIGHT
            )
        h_bs = self.bs_height_m - _ENV_HEIGHT_M
        h_ut = self.ut_height_m - _ENV_HEIGHT_M
        return 4 * h_bs * h_ut * self.frequency_hz / SPEED_OF_LIGHT

    # ---- path loss (Table 7.4.1-1) ----------------------------------
    def _los_uma(self, d2d: float, d3d: float) -> float:
        fc = self.fc_ghz
        dbp = self.breakpoint_distance_m()
        if d2d <= dbp:
            return 28.0 + 22 * math.log10(d3d) + 20 * math.log10(fc)
        dh2 = (self.bs_height_m - self.ut_height_m) ** 2
        return (
            28.0 + 40 * math.log10(d3d) + 20 * math.log10(fc)
            - 9 * math.log10(dbp**2 + dh2)
        )

    def _los_umi(self, d2d: float, d3d: float) -> float:
        fc = self.fc_ghz
        dbp = self.breakpoint_distance_m()
        if d2d <= dbp:
            return 32.4 + 21 * math.log10(d3d) + 20 * math.log10(fc)
        dh2 = (self.bs_height_m - self.ut_height_m) ** 2
        return (
            32.4 + 40 * math.log10(d3d) + 20 * math.log10(fc)
            - 9.5 * math.log10(dbp**2 + dh2)
        )

    def _rma_pl1(self, d3d: float) -> float:
        fc = self.fc_ghz
        h = self.rma_building_height_m
        return (
            20 * math.log10(40 * math.pi * d3d * fc / 3)
            + min(0.03 * h**1.72, 10) * math.log10(d3d)
            - min(0.044 * h**1.72, 14.77)
            + 0.002 * math.log10(h) * d3d
        )

    def _los_rma(self, d2d: float, d3d: float) -> float:
        dbp = self.breakpoint_distance_m()
        if d2d <= dbp:
            return self._rma_pl1(d3d)
        return self._rma_pl1(dbp) + 40 * math.log10(d3d / dbp)

    def _nlos_rma(self, d3d: float) -> float:
        fc = self.fc_ghz
        h = self.rma_building_height_m
        w = self.rma_street_width_m
        h_bs = self.bs_height_m
        h_ut = self.ut_height_m
        return (
            161.04
            - 7.1 * math.log10(w)
            + 7.5 * math.log10(h)
            - (24.37 - 3.7 * (h / h_bs) ** 2) * math.log10(h_bs)
            + (43.42 - 3.1 * math.log10(h_bs)) * (math.log10(d3d) - 3)
            + 20 * math.log10(fc)
            - (3.2 * (math.log10(11.75 * h_ut)) ** 2 - 4.97)
        )

    def outdoor_path_loss_db(self, distance_m: float, los: bool) -> float:
        """Basic path loss PL_b (Table 7.4.1-1), without O2I loss."""
        fc = self.fc_ghz
        d2d = self._d2d(distance_m)
        d3d = self._d3d(d2d)
        h_ut = self.ut_height_m

        if self.scenario == 'InH':
            pl_los = 32.4 + 17.3 * math.log10(d3d) + 20 * math.log10(fc)
            if los:
                return pl_los
            pl_nlos = 17.3 + 38.3 * math.log10(d3d) + 24.9 * math.log10(fc)
            return max(pl_los, pl_nlos)

        if self.scenario == 'RMa':
            pl_los = self._los_rma(d2d, d3d)
            return pl_los if los else max(pl_los, self._nlos_rma(d3d))

        if self.scenario == 'UMa':
            pl_los = self._los_uma(d2d, d3d)
            if los:
                return pl_los
            pl_nlos = (
                13.54 + 39.08 * math.log10(d3d) + 20 * math.log10(fc)
                - 0.6 * (h_ut - 1.5)
            )
            return max(pl_los, pl_nlos)

        # UMi street canyon
        pl_los = self._los_umi(d2d, d3d)
        if los:
            return pl_los
        pl_nlos = (
            22.4 + 35.3 * math.log10(d3d) + 21.3 * math.log10(fc)
            - 0.3 * (h_ut - 1.5)
        )
        return max(pl_los, pl_nlos)

    def mean_path_loss_db(self, distance_m: float, los: bool) -> float:
        pl = self.outdoor_path_loss_db(distance_m, los)
        if self._penetration is not None:
            pl += self._penetration.mean_loss_db()
        return pl

    def shadowing_std_db(self, distance_m: float, los: bool) -> float:
        sigma_los, sigma_nlos = _SHADOWING[self.scenario]
        if not los:
            sigma = sigma_nlos
        elif self.scenario == 'RMa' and self._d2d(distance_m) > (
            self.breakpoint_distance_m()
        ):
            sigma = 6.0
        else:
            sigma = sigma_los
        if self._penetration is not None:
            # independent Gaussian terms: variances add
            sigma = math.hypot(sigma, self._penetration.std_db)
        return sigma

    def path_loss_db(
        self,
        distance_m: float,
        rng: random.Random | None = None,
        los: bool | None = None,
    ) -> float:
        """Path loss in dB; with ``rng`` the indoor distance is random too."""
        if self._penetration is None or rng is None:
            return super().path_loss_db(distance_m, rng, los)
        if distance_m < 0:
            raise ValueError('distance must be >= 0')
        if los is None:
            los = self.is_los(distance_m, rng)
        pl = self.outdoor_path_loss_db(distance_m, los)
        sigma_out = self.shadowing_std_db(distance_m, los)
        sigma_out = math.sqrt(max(sigma_out**2 - self._penetration.std_db**2, 0))
        pl += rng.gauss(0.0, sigma_out)
        return pl + self._penetration.sample_loss_db(rng)

    # ---- LOS probability (Table 7.4.2-1) ----------------------------
    def los_probability(self, distance_m: float) -> float:
        if self.los_mode == 'los':
            return 1.0
        if self.los_mode == 'nlos':
            return 0.0

        d = max(distance_m, 0.0)
        if self.scenario == 'InH':
            if self.indoor_layout == 'mixed':
                if d <= 1.2:
                    return 1.0
                if d < 6.5:
                    return math.exp(-(d - 1.2) / 4.7)
                return math.exp(-(d - 6.5) / 32.6) * 0.32
            # open office
            if d <= 5:
                return 1.0
            if d <= 49:
                return math.exp(-(d - 5) / 70.8)
            return math.exp(-(d - 49) / 211.7) * 0.54

        if self.scenario == 'RMa':
            return 1.0 if d <= 10 else math.exp(-(d - 10) / 1000)

        if d <= 18:
            return 1.0
        if self.scenario == 'UMi':
            return 18 / d + math.exp(-d / 36) * (1 - 18 / d)

        # UMa
        h_ut = self.ut_height_m
        c_prime = 0.0 if h_ut <= 13 else ((h_ut - 13) / 10) ** 1.5
        base = 18 / d + math.exp(-d / 63) * (1 - 18 / d)
        return base * (
            1 + c_prime * 5 / 4 * (d / 100) ** 3 * math.exp(-d / 150)
        )

    def describe(self) -> str:
        text = f'{super().describe()}, scenario={self.scenario}, LOS={self.los_mode}'
        if self.o2i:
            text += f', O2I={self.o2i}'
        return text
