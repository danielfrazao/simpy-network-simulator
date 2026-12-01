"""Radio power consumption: states, presets and an energy monitor.

States: ``tx``, ``rx``, ``idle`` (awake, nothing on the air) and
``sleep`` (deepest low-power state). While a node is ``idle`` its power
saving policy decides the mix between idle and sleep power.

The presets are typical orders of magnitude for IoT modules (radio
part only). They are illustrative: replace them with the datasheet of
the module you want to model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .battery import Battery
from .power_saving import NoPowerSaving, PowerSavingPolicy

STATES = ('tx', 'rx', 'idle', 'sleep')


@dataclass(frozen=True)
class PowerProfile:
    """Power drawn in each radio state, in mW."""

    tx_mw: float
    rx_mw: float
    idle_mw: float
    sleep_mw: float

    def __post_init__(self):
        values = (self.tx_mw, self.rx_mw, self.idle_mw, self.sleep_mw)
        if any(v < 0 for v in values):
            raise ValueError('power values must be >= 0')
        if not self.sleep_mw <= self.idle_mw:
            raise ValueError('sleep power must not exceed idle power')

    def power_mw(self, state: str) -> float:
        if state not in STATES:
            raise ValueError(f'unknown state {state!r}; states: {STATES}')
        return getattr(self, f'{state}_mw')


# Illustrative values (radio module, 3-3.6 V supply)
PRESETS = {
    'wifi': PowerProfile(tx_mw=800.0, rx_mw=130.0, idle_mw=100.0, sleep_mw=0.03),
    '5g': PowerProfile(tx_mw=1500.0, rx_mw=500.0, idle_mw=50.0, sleep_mw=5.0),
    'nbiot': PowerProfile(tx_mw=800.0, rx_mw=165.0, idle_mw=3.0, sleep_mw=0.01),
    'ltem': PowerProfile(tx_mw=800.0, rx_mw=200.0, idle_mw=5.0, sleep_mw=0.01),
}


def power_profile(radio_name: str) -> PowerProfile:
    try:
        return PRESETS[radio_name]
    except KeyError:
        raise ValueError(f'no power preset for {radio_name!r}') from None


@dataclass
class EnergyMonitor:
    """Tracks the radio state of one node and integrates its energy."""

    profile: PowerProfile
    battery: Battery = field(default_factory=Battery)
    policy: PowerSavingPolicy = field(default_factory=NoPowerSaving)
    state: str = 'idle'
    since: float = 0.0
    energy_j: float = 0.0
    time_in_state: dict = field(default_factory=lambda: dict.fromkeys(STATES, 0.0))
    energy_in_state: dict = field(default_factory=lambda: dict.fromkeys(STATES, 0.0))

    def __post_init__(self):
        if self.state not in STATES:
            raise ValueError(f'unknown state {self.state!r}')

    def state_power_mw(self, state: str) -> float:
        if state == 'idle':
            return self.policy.idle_power_mw(self.profile.idle_mw, self.profile.sleep_mw)
        return self.profile.power_mw(state)

    def _accumulate(self, now: float) -> None:
        dt = now - self.since
        if dt < 0:
            raise ValueError('time must be non-decreasing')
        energy = self.state_power_mw(self.state) * dt / 1000
        self.time_in_state[self.state] += dt
        self.energy_in_state[self.state] += energy
        self.energy_j += energy
        self.battery.consume(energy)
        self.since = now

    def set_state(self, state: str, now: float) -> None:
        if state not in STATES:
            raise ValueError(f'unknown state {state!r}')
        self._accumulate(now)
        self.state = state

    def finalize(self, now: float) -> None:
        """Account the time up to ``now`` (call at the end of the run)."""
        self._accumulate(now)

    @property
    def depleted(self) -> bool:
        return self.battery.depleted

    def elapsed_s(self) -> float:
        return sum(self.time_in_state.values())

    def average_power_w(self) -> float:
        elapsed = self.elapsed_s()
        return self.energy_j / elapsed if elapsed > 0 else 0.0

    def lifetime_estimate_s(self) -> float:
        """Battery lifetime if the observed average power continues."""
        return self.battery.lifetime_s(self.average_power_w())
