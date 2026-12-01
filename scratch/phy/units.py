"""Unit conversions used across the physical layer."""

from __future__ import annotations

import math
from collections.abc import Iterable

_MIN_LINEAR = 1e-30


def db_to_linear(value_db: float) -> float:
    return 10 ** (value_db / 10)


def linear_to_db(value: float) -> float:
    return 10 * math.log10(max(value, _MIN_LINEAR))


def dbm_to_mw(value_dbm: float) -> float:
    return 10 ** (value_dbm / 10)


def mw_to_dbm(value_mw: float) -> float:
    return 10 * math.log10(max(value_mw, _MIN_LINEAR))


def dbm_to_watt(value_dbm: float) -> float:
    return dbm_to_mw(value_dbm) / 1000


def watt_to_dbm(value_w: float) -> float:
    return mw_to_dbm(value_w * 1000)


def sum_dbm(values_dbm: Iterable[float]) -> float:
    """Power sum of several signals given in dBm (returns dBm).

    An empty input returns -inf (no power).
    """
    total_mw = sum(dbm_to_mw(v) for v in values_dbm)
    if total_mw <= 0:
        return -math.inf
    return mw_to_dbm(total_mw)
