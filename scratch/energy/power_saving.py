"""Power-saving mechanisms of IoT radios.

Each policy tells which fraction of the *idle* time the radio is awake
(``awake_fraction``); the rest is spent in its deepest sleep state.
Transmissions and receptions always happen awake.

  * ``NoPowerSaving`` - always awake when idle
  * ``PSM`` (3GPP TS 24.301, NB-IoT / LTE-M / 5G): after activity the UE
    stays reachable during the active timer T3324, then sleeps until the
    periodic tracking area update timer T3412 expires.
        awake_fraction = T3324 / T3412
  * ``EDRX`` (3GPP TS 24.008 / 36.304): the UE sleeps for an eDRX cycle
    and only listens to paging inside the Paging Time Window (PTW), one
    paging occasion per DRX cycle.
        awake_fraction = (PTW / DRX) * PO_duration / eDRX_cycle
    Allowed cycles: NB-IoT 20.48 s * 2^k (k = 0..9, up to 10485.76 s),
    LTE-M 5.12 s * 2^k (k = 0..9, up to 2621.44 s).
  * ``TWT`` (IEEE 802.11ah/ax Target Wake Time): the station wakes for
    ``wake_duration`` every ``wake_interval``.
        awake_fraction = wake_duration / wake_interval
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

EDRX_BASE_S = {'nbiot': 20.48, 'ltem': 5.12}
PTW_STEP_S = {'nbiot': 2.56, 'ltem': 1.28}


def allowed_edrx_cycles(technology: str) -> list[float]:
    try:
        base = EDRX_BASE_S[technology]
    except KeyError:
        raise ValueError("technology must be 'nbiot' or 'ltem'") from None
    return [round(base * 2**k, 2) for k in range(10)]


class PowerSavingPolicy(ABC):
    name = 'policy'

    @abstractmethod
    def awake_fraction(self) -> float:
        """Fraction of idle time spent awake (0..1)."""

    def uplink_wait_s(self, now: float) -> float:  # noqa: ARG002
        """Extra wait before an uplink transmission can start."""
        return 0.0

    def idle_power_mw(self, idle_mw: float, sleep_mw: float) -> float:
        f = self.awake_fraction()
        return f * idle_mw + (1 - f) * sleep_mw


@dataclass(frozen=True)
class NoPowerSaving(PowerSavingPolicy):
    name = 'none'

    def awake_fraction(self) -> float:
        return 1.0


@dataclass(frozen=True)
class PSM(PowerSavingPolicy):
    active_timer_s: float = 60.0  # T3324
    periodic_tau_s: float = 3600.0  # T3412 (extended)

    name = 'psm'

    def __post_init__(self):
        if self.active_timer_s < 0 or self.periodic_tau_s <= 0:
            raise ValueError('timers must be positive')
        if self.active_timer_s > self.periodic_tau_s:
            raise ValueError('T3324 must not exceed T3412')

    def awake_fraction(self) -> float:
        return self.active_timer_s / self.periodic_tau_s


@dataclass(frozen=True)
class EDRX(PowerSavingPolicy):
    technology: str = 'nbiot'
    cycle_s: float = 20.48
    ptw_s: float = 2.56
    drx_cycle_s: float = 1.28
    paging_occasion_s: float = 0.01

    name = 'edrx'

    def __post_init__(self):
        if not any(math.isclose(self.cycle_s, c) for c in allowed_edrx_cycles(self.technology)):
            raise ValueError(
                f'eDRX cycle {self.cycle_s} s not allowed for {self.technology}: '
                f'{allowed_edrx_cycles(self.technology)}'
            )
        step = PTW_STEP_S[self.technology]
        n = self.ptw_s / step
        if not (1 <= round(n) <= 16 and math.isclose(n, round(n))):
            raise ValueError(f'PTW must be n * {step} s with n = 1..16')
        if self.ptw_s > self.cycle_s:
            raise ValueError('PTW must not exceed the eDRX cycle')
        if self.drx_cycle_s <= 0 or self.paging_occasion_s <= 0:
            raise ValueError('DRX cycle and PO duration must be > 0')

    def paging_occasions_per_cycle(self) -> int:
        return max(1, math.floor(self.ptw_s / self.drx_cycle_s))

    def awake_fraction(self) -> float:
        awake = self.paging_occasions_per_cycle() * self.paging_occasion_s
        return min(awake / self.cycle_s, 1.0)


@dataclass(frozen=True)
class TWT(PowerSavingPolicy):
    wake_interval_s: float = 10.0
    wake_duration_s: float = 0.05
    enforce_service_period: bool = False

    name = 'twt'

    def __post_init__(self):
        if self.wake_interval_s <= 0 or self.wake_duration_s <= 0:
            raise ValueError('TWT interval and duration must be > 0')
        if self.wake_duration_s > self.wake_interval_s:
            raise ValueError('wake duration must not exceed the interval')

    def awake_fraction(self) -> float:
        return self.wake_duration_s / self.wake_interval_s

    def uplink_wait_s(self, now: float) -> float:
        """Wait for the next service period when the AP enforces it."""
        if not self.enforce_service_period:
            return 0.0
        offset = now % self.wake_interval_s
        if offset < self.wake_duration_s:
            return 0.0
        return self.wake_interval_s - offset


_POLICIES = {'none': NoPowerSaving, 'psm': PSM, 'edrx': EDRX, 'twt': TWT}


def available_policies() -> list[str]:
    return sorted(_POLICIES)


def create_policy(name: str, **kwargs) -> PowerSavingPolicy:
    try:
        cls = _POLICIES[name.lower()]
    except KeyError:
        raise ValueError(
            f'unknown power saving policy {name!r}; available: {available_policies()}'
        ) from None
    return cls(**kwargs)
