"""Outdoor-to-indoor (O2I) penetration loss, 3GPP TR 38.901 section 7.4.3.

Building penetration (Table 7.4.3-1 and 7.4.3-2):

    PL = PL_b + PL_tw + PL_in + N(0, sigma_P^2)

  * low-loss model:
        PL_tw = 5 - 10 log10(0.3 * 10^(-L_glass/10) + 0.7 * 10^(-L_concrete/10))
        sigma_P = 4.4 dB
  * high-loss model:
        PL_tw = 5 - 10 log10(0.7 * 10^(-L_IRRglass/10) + 0.3 * 10^(-L_concrete/10))
        sigma_P = 6.5 dB

  with (f in GHz):
        L_glass    = 2 + 0.2 f
        L_IRRglass = 23 + 0.3 f
        L_concrete = 5 + 4 f
        L_wood     = 4.85 + 0.12 f

  and PL_in = 0.5 * d_2D-in, where d_2D-in is the minimum of two
  independent uniform variables in [0, 25] m (UMa / UMi) or [0, 10] m
  (RMa).

Car penetration (section 7.4.3.2):

    PL = PL_b + N(mu, sigma_P^2),  mu = 9 dB, sigma_P = 5 dB
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

MODELS = ('low', 'high', 'car')

_CAR_MEAN_DB = 9.0
_CAR_STD_DB = 5.0


def material_loss_db(material: str, frequency_hz: float) -> float:
    """Penetration loss of a material (Table 7.4.3-1), in dB."""
    f = frequency_hz / 1e9
    losses = {
        'glass': 2 + 0.2 * f,
        'irr_glass': 23 + 0.3 * f,
        'concrete': 5 + 4 * f,
        'wood': 4.85 + 0.12 * f,
    }
    try:
        return losses[material]
    except KeyError:
        raise ValueError(f'unknown material {material!r}') from None


def _combine(parts: list[tuple[float, float]]) -> float:
    """5 - 10 log10(sum(weight * 10^(-loss/10)))."""
    return 5 - 10 * math.log10(sum(w * 10 ** (-loss / 10) for w, loss in parts))


@dataclass(frozen=True)
class O2IPenetration:
    """O2I penetration loss for a given model and carrier frequency."""

    model: str
    frequency_hz: float
    max_indoor_distance_m: float = 25.0

    def __post_init__(self):
        if self.model not in MODELS:
            raise ValueError(f'O2I model must be one of {MODELS}')
        if self.max_indoor_distance_m <= 0:
            raise ValueError('max_indoor_distance_m must be > 0')

    @property
    def through_wall_loss_db(self) -> float:
        """PL_tw (0 for the car model)."""
        f = self.frequency_hz
        if self.model == 'low':
            return _combine([
                (0.3, material_loss_db('glass', f)),
                (0.7, material_loss_db('concrete', f)),
            ])
        if self.model == 'high':
            return _combine([
                (0.7, material_loss_db('irr_glass', f)),
                (0.3, material_loss_db('concrete', f)),
            ])
        return 0.0

    @property
    def std_db(self) -> float:
        return {'low': 4.4, 'high': 6.5, 'car': _CAR_STD_DB}[self.model]

    @property
    def mean_indoor_distance_m(self) -> float:
        """E[min(U1, U2)] for U ~ Uniform(0, D) is D / 3."""
        return self.max_indoor_distance_m / 3

    def mean_loss_db(self) -> float:
        """Expected O2I loss (no randomness)."""
        if self.model == 'car':
            return _CAR_MEAN_DB
        return self.through_wall_loss_db + 0.5 * self.mean_indoor_distance_m

    def sample_indoor_distance_m(self, rng: random.Random) -> float:
        d = self.max_indoor_distance_m
        return min(rng.uniform(0, d), rng.uniform(0, d))

    def sample_loss_db(self, rng: random.Random) -> float:
        """One random realization of the O2I loss."""
        if self.model == 'car':
            return rng.gauss(_CAR_MEAN_DB, _CAR_STD_DB)
        indoor = 0.5 * self.sample_indoor_distance_m(rng)
        return self.through_wall_loss_db + indoor + rng.gauss(0.0, self.std_db)
