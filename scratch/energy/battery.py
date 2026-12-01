"""Battery model.

Energy capacity E = Q * V, with Q in coulombs (mAh * 3.6) and V the
nominal voltage. Defaults describe two AA lithium cells (3000 mAh, 3 V).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Battery:
    capacity_mah: float = 3000.0
    voltage_v: float = 3.0
    consumed_j: float = field(default=0.0, init=False)

    def __post_init__(self):
        if self.capacity_mah <= 0 or self.voltage_v <= 0:
            raise ValueError('capacity and voltage must be > 0')

    @property
    def capacity_j(self) -> float:
        return self.capacity_mah * 3.6 * self.voltage_v

    @property
    def remaining_j(self) -> float:
        return max(self.capacity_j - self.consumed_j, 0.0)

    @property
    def remaining_fraction(self) -> float:
        return self.remaining_j / self.capacity_j

    @property
    def depleted(self) -> bool:
        return self.consumed_j >= self.capacity_j

    def consume(self, energy_j: float) -> None:
        if energy_j < 0:
            raise ValueError('energy must be >= 0')
        self.consumed_j += energy_j

    def lifetime_s(self, average_power_w: float) -> float:
        """Time until depletion at a constant average power."""
        if average_power_w <= 0:
            return float('inf')
        return self.remaining_j / average_power_w
