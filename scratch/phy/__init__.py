"""Physical layer: units, noise, link budget, SINR and rate models."""

from __future__ import annotations

from .link import AttenuatedShannon, LinkBudget, shannon_efficiency, sinr_db
from .noise import noise_density_dbm_hz, noise_power_dbm
from .units import (
    db_to_linear,
    dbm_to_mw,
    dbm_to_watt,
    linear_to_db,
    mw_to_dbm,
    sum_dbm,
    watt_to_dbm,
)

__all__ = [
    'AttenuatedShannon',
    'LinkBudget',
    'db_to_linear',
    'dbm_to_mw',
    'dbm_to_watt',
    'linear_to_db',
    'mw_to_dbm',
    'noise_density_dbm_hz',
    'noise_power_dbm',
    'shannon_efficiency',
    'sinr_db',
    'sum_dbm',
    'watt_to_dbm',
]
