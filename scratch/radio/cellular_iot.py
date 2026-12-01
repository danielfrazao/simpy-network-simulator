"""3GPP cellular IoT radios: NB-IoT and LTE-M (Release 13+).

Path loss: macro cell model of 3GPP TR 36.942 section 4.5.2 (the model
used by the cellular IoT studies TR 45.820 and TR 36.888):

    L = 40 (1 - 4e-3 Dhb) log10(R) - 18 log10(Dhb) + 21 log10(f) + 80

with R in km, f in MHz and Dhb the base station antenna height above
the rooftop (m). For f = 900 MHz and Dhb = 15 m this gives the well
known L = 120.9 + 37.6 log10(R). Distances below 35 m are clamped
(minimum UE - eNB distance in TR 36.942).

Shadowing: log-normal with 8 dB std. dev. (TR 45.820 / TR 36.888).
An extra penetration loss (``extra_loss_db``, e.g. 20 dB for deep
indoor) can be added.

Coverage enhancement (CE): both technologies extend coverage by
repeating transmissions. Each doubling of the number of repetitions
gives ~3 dB of combining gain (ideal soft combining). The Maximum
Coupling Loss (MCL) targets are 164 dB for NB-IoT and 155.7 dB for
LTE-M (TR 45.820 / TR 36.888), versus ~144 dB for legacy LTE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .base import RadioProfile

LEGACY_MCL_DB = 144.0
_MIN_DISTANCE_M = 35.0


def tr36942_macro_path_loss_db(
    distance_m: float, frequency_hz: float, antenna_height_above_roof_m: float
) -> float:
    """TR 36.942 urban macro path loss, in dB."""
    r_km = max(distance_m, _MIN_DISTANCE_M) / 1000
    f_mhz = frequency_hz / 1e6
    dhb = antenna_height_above_roof_m
    return (
        40 * (1 - 4e-3 * dhb) * math.log10(r_km)
        - 18 * math.log10(dhb)
        + 21 * math.log10(f_mhz)
        + 80
    )


@dataclass(frozen=True)
class CoverageClass:
    """Coverage enhancement level and the repetitions it needs."""

    level: int  # 0, 1, 2 ... (-1 = out of coverage)
    repetitions: int
    in_coverage: bool


class _CellularIoTProfile(RadioProfile):
    """Shared behavior of NB-IoT and LTE-M (subclasses are dataclasses)."""

    max_coupling_loss_db: float
    max_repetitions: int
    ce_thresholds_db: tuple[float, ...]
    peak_uplink_bps: float
    peak_downlink_bps: float

    def _validate(self):
        if self.antenna_height_above_roof_m <= 0:
            raise ValueError('antenna_height_above_roof_m must be > 0')
        if self.extra_loss_db < 0:
            raise ValueError('extra_loss_db must be >= 0')
        if list(self.ce_thresholds_db) != sorted(self.ce_thresholds_db):
            raise ValueError('ce_thresholds_db must be increasing')

    def mean_path_loss_db(self, distance_m: float, los: bool) -> float:  # noqa: ARG002
        return (
            tr36942_macro_path_loss_db(
                distance_m, self.frequency_hz, self.antenna_height_above_roof_m
            )
            + self.extra_loss_db
        )

    def shadowing_std_db(self, distance_m: float, los: bool) -> float:  # noqa: ARG002
        return self.shadowing_db

    # ---- coverage enhancement ---------------------------------------
    def coupling_loss_db(self, path_loss_db: float) -> float:
        """Coupling loss = path loss minus antenna gains."""
        return path_loss_db - self.antenna_gain_dbi

    def repetitions_needed(self, coupling_loss_db: float) -> int:
        """Smallest power-of-two repetition number that closes the link.

        Repetition gain is 10 log10(R) dB over the legacy MCL. Returns 0
        when even the maximum number of repetitions is not enough.
        """
        if coupling_loss_db > self.max_coupling_loss_db:
            return 0
        missing_db = coupling_loss_db - LEGACY_MCL_DB
        if missing_db <= 0:
            return 1
        reps = 2 ** math.ceil(missing_db / (10 * math.log10(2)))
        return reps if reps <= self.max_repetitions else 0

    def coverage_class(self, coupling_loss_db: float) -> CoverageClass:
        """CE level from configurable coupling-loss thresholds."""
        reps = self.repetitions_needed(coupling_loss_db)
        if reps == 0:
            return CoverageClass(level=-1, repetitions=0, in_coverage=False)
        level = sum(coupling_loss_db > t for t in self.ce_thresholds_db)
        return CoverageClass(level=level, repetitions=reps, in_coverage=True)

    def effective_rate_bps(self, coupling_loss_db: float, uplink: bool = True) -> float:
        """Peak rate divided by the repetitions needed (0 if no coverage)."""
        reps = self.repetitions_needed(coupling_loss_db)
        if reps == 0:
            return 0.0
        peak = self.peak_uplink_bps if uplink else self.peak_downlink_bps
        return peak / reps


@dataclass(frozen=True)
class NBIoTProfile(_CellularIoTProfile):
    """NB-IoT (LTE Cat-NB1, 3GPP Rel-13), 180 kHz carrier.

    Defaults: band 8 (900 MHz), UE power class 3 (23 dBm), peak rates of
    Rel-13 (UL 62.5 kbps multi-tone, DL ~25.5 kbps), max 128 repetitions
    for NPUSCH, MCL 164 dB.
    """

    frequency_hz: float = 900e6
    tx_power_dbm: float = 23.0
    antenna_height_above_roof_m: float = 15.0
    antenna_gain_dbi: float = 0.0
    shadowing_db: float = 8.0
    extra_loss_db: float = 0.0
    bandwidth_hz: float = 180e3
    noise_figure_db: float = 5.0
    max_coupling_loss_db: float = 164.0
    max_repetitions: int = 128
    ce_thresholds_db: tuple[float, ...] = (144.0, 154.0)
    peak_uplink_bps: float = 62.5e3
    peak_downlink_bps: float = 25.5e3

    name = 'NB-IoT (3GPP Rel-13, TR 36.942 / TR 45.820)'

    def __post_init__(self):
        if self.tx_power_dbm not in (14.0, 20.0, 23.0):
            raise ValueError('NB-IoT UE power classes: 14, 20 or 23 dBm')
        self._validate()


@dataclass(frozen=True)
class LTEMProfile(_CellularIoTProfile):
    """LTE-M (LTE Cat-M1, 3GPP Rel-13), 1.4 MHz (6 PRB).

    Defaults: 900 MHz, UE power class 3 (23 dBm), peak 1 Mbps (FD-FDD),
    up to 2048 repetitions (CE mode B), MCL 155.7 dB.
    CE mode A covers the first threshold, CE mode B the rest.
    """

    frequency_hz: float = 900e6
    tx_power_dbm: float = 23.0
    antenna_height_above_roof_m: float = 15.0
    antenna_gain_dbi: float = 0.0
    shadowing_db: float = 8.0
    extra_loss_db: float = 0.0
    bandwidth_hz: float = 1.08e6
    noise_figure_db: float = 5.0
    max_coupling_loss_db: float = 155.7
    max_repetitions: int = 2048
    ce_thresholds_db: tuple[float, ...] = (144.0,)
    peak_uplink_bps: float = 1e6
    peak_downlink_bps: float = 1e6

    name = 'LTE-M (3GPP Rel-13, TR 36.942 / TR 36.888)'

    def __post_init__(self):
        if self.tx_power_dbm not in (20.0, 23.0):
            raise ValueError('LTE-M UE power classes: 20 or 23 dBm')
        self._validate()

    def ce_mode(self, coupling_loss_db: float) -> str | None:
        """'A', 'B' or None (out of coverage)."""
        cls = self.coverage_class(coupling_loss_db)
        if not cls.in_coverage:
            return None
        return 'A' if cls.level == 0 else 'B'
