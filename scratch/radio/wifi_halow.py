"""Wi-Fi HaLow (IEEE 802.11ah) radio - Wi-Fi designed for IoT.

Why 802.11ah for IoT: sub-1 GHz band (long range, better wall
penetration), low power (TWT, RAW), up to 8191 stations per AP.

Path loss follows the IEEE TGah channel model (doc. 11-11/0968), whose
outdoor models are the 3GPP TR 36.814 macro model scaled to 900 MHz:

  * ``macro`` (AP 15 m above rooftop):
        PL = 8.0  + 37.6 log10(d) + 21 log10(f / 900 MHz)
  * ``pico``  (AP at rooftop level, hot zone):
        PL = 23.3 + 36.7 log10(d) + 21 log10(f / 900 MHz)
  * ``indoor`` (TGn model D, adopted by TGah for indoor):
        PL = FSPL(d)                              for d <= d_BP (10 m)
        PL = FSPL(d_BP) + 35 log10(d / d_BP)       for d >  d_BP

Shadowing: 8 dB outdoor (3GPP TR 36.814 macro); 3 dB / 5 dB indoor
before / after the breakpoint (TGn model D).

Distances below 1 m are clamped to 1 m. Regional bands: 863-868 MHz
(EU, max 14 dBm ERP in most sub-bands), 902-928 MHz (US).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .base import SPEED_OF_LIGHT, RadioProfile

SCENARIOS = ('macro', 'pico', 'indoor')

_MIN_DISTANCE_M = 1.0
_INDOOR_BREAKPOINT_M = 10.0


@dataclass(frozen=True)
class WifiHaLowProfile(RadioProfile):
    """IEEE 802.11ah (Wi-Fi HaLow) link."""

    scenario: str = 'pico'
    frequency_hz: float = 900e6
    tx_power_dbm: float = 20.0
    outdoor_shadowing_db: float = 8.0
    bandwidth_hz: float = 1e6  # 1, 2, 4, 8 or 16 MHz
    noise_figure_db: float = 10.0  # IEEE 802.11 sensitivity assumption

    name = 'Wi-Fi HaLow (IEEE 802.11ah)'

    def __post_init__(self):
        if self.scenario not in SCENARIOS:
            raise ValueError(f'scenario must be one of {SCENARIOS}')
        if not 0.7e9 <= self.frequency_hz <= 1.0e9:
            raise ValueError('802.11ah operates in sub-1 GHz bands (0.7-1.0 GHz)')
        if self.bandwidth_hz not in (1e6, 2e6, 4e6, 8e6, 16e6):
            raise ValueError('802.11ah channel widths: 1, 2, 4, 8 or 16 MHz')

    def _freq_correction_db(self) -> float:
        return 21 * math.log10(self.frequency_hz / 900e6)

    def _fspl_db(self, d: float) -> float:
        return 20 * math.log10(4 * math.pi * d * self.frequency_hz / SPEED_OF_LIGHT)

    def mean_path_loss_db(self, distance_m: float, los: bool) -> float:  # noqa: ARG002
        d = max(distance_m, _MIN_DISTANCE_M)
        if self.scenario == 'macro':
            return 8.0 + 37.6 * math.log10(d) + self._freq_correction_db()
        if self.scenario == 'pico':
            return 23.3 + 36.7 * math.log10(d) + self._freq_correction_db()
        # indoor (TGn model D)
        if d <= _INDOOR_BREAKPOINT_M:
            return self._fspl_db(d)
        return self._fspl_db(_INDOOR_BREAKPOINT_M) + 35 * math.log10(
            d / _INDOOR_BREAKPOINT_M
        )

    def shadowing_std_db(self, distance_m: float, los: bool) -> float:  # noqa: ARG002
        if self.scenario == 'indoor':
            return 3.0 if distance_m <= _INDOOR_BREAKPOINT_M else 5.0
        return self.outdoor_shadowing_db

    def describe(self) -> str:
        return f'{super().describe()}, scenario={self.scenario}'
