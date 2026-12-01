"""IEEE 802.11ah (S1G) physical layer: MCS, data rates and sensitivity.

Data rate (1 spatial stream):

    rate = N_SD * N_BPSCS * R / T_SYM

  * N_SD (data subcarriers): 24 (1 MHz), 52 (2 MHz), 108 (4 MHz),
    234 (8 MHz), 468 (16 MHz)
  * T_SYM = 40 us (normal GI) or 36 us (short GI)
  * MCS 0-9 as in 802.11ac; MCS 10 (1 MHz only) is MCS 0 with 2x
    repetition (BPSK 1/2, half rate).
  * An MCS is invalid when N_DBPS = N_SD * N_BPSCS * R is not an
    integer (e.g. MCS 9 at 2 MHz), as in the standard.

Minimum receiver sensitivity: the 802.11ac 20 MHz values scaled by the
bandwidth ratio, 10 log10(B / 20 MHz) (this gives -92 dBm for MCS 0 at
2 MHz); MCS 10 is 3 dB better than MCS 0 at 1 MHz.

MAC/PHY timing (S1G): slot 52 us, SIFS 160 us, DIFS = SIFS + 2 slots.
Preamble: 1 MHz PPDU 14 symbols (560 us); >= 2 MHz short preamble
6 symbols (240 us).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

DATA_SUBCARRIERS = {1e6: 24, 2e6: 52, 4e6: 108, 8e6: 234, 16e6: 468}

SYMBOL_DURATION_S = {'normal': 40e-6, 'short': 36e-6}

SLOT_TIME_S = 52e-6
SIFS_S = 160e-6
DIFS_S = SIFS_S + 2 * SLOT_TIME_S
CW_MIN = 15
CW_MAX = 1023

# MCS: (modulation, bits per subcarrier, code rate)
_MCS = {
    0: ('BPSK', 1, Fraction(1, 2)),
    1: ('QPSK', 2, Fraction(1, 2)),
    2: ('QPSK', 2, Fraction(3, 4)),
    3: ('16QAM', 4, Fraction(1, 2)),
    4: ('16QAM', 4, Fraction(3, 4)),
    5: ('64QAM', 6, Fraction(2, 3)),
    6: ('64QAM', 6, Fraction(3, 4)),
    7: ('64QAM', 6, Fraction(5, 6)),
    8: ('256QAM', 8, Fraction(3, 4)),
    9: ('256QAM', 8, Fraction(5, 6)),
    10: ('BPSK', 1, Fraction(1, 2)),  # with 2x repetition
}

# IEEE 802.11ac minimum sensitivity, 20 MHz, MCS 0..9 (dBm)
_SENSITIVITY_20MHZ = (-82, -79, -77, -74, -70, -66, -65, -64, -59, -57)


@dataclass(frozen=True)
class HaLowMcs:
    index: int
    modulation: str
    bits_per_subcarrier: int
    code_rate: Fraction
    bandwidth_hz: float
    data_rate_bps: float
    sensitivity_dbm: float


def _check_bandwidth(bandwidth_hz: float) -> int:
    try:
        return DATA_SUBCARRIERS[bandwidth_hz]
    except KeyError:
        raise ValueError('802.11ah bandwidth must be 1, 2, 4, 8 or 16 MHz') from None


def is_valid_mcs(index: int, bandwidth_hz: float) -> bool:
    n_sd = _check_bandwidth(bandwidth_hz)
    if index not in _MCS:
        return False
    if index == 10:
        return bandwidth_hz == 1e6
    _, n_bpscs, rate = _MCS[index]
    n_dbps = n_sd * n_bpscs * rate
    return n_dbps.denominator == 1


def data_rate_bps(index: int, bandwidth_hz: float, guard_interval: str = 'normal') -> float:
    """PHY data rate of an MCS (1 spatial stream)."""
    if not is_valid_mcs(index, bandwidth_hz):
        raise ValueError(f'MCS {index} is not valid at {bandwidth_hz / 1e6:g} MHz')
    try:
        t_sym = SYMBOL_DURATION_S[guard_interval]
    except KeyError:
        raise ValueError("guard_interval must be 'normal' or 'short'") from None
    n_sd = DATA_SUBCARRIERS[bandwidth_hz]
    _, n_bpscs, rate = _MCS[index]
    bits_per_symbol = n_sd * n_bpscs * float(rate)
    if index == 10:
        bits_per_symbol /= 2
    return bits_per_symbol / t_sym


def sensitivity_dbm(index: int, bandwidth_hz: float) -> float:
    """Minimum input level for the MCS (see module docstring)."""
    if not is_valid_mcs(index, bandwidth_hz):
        raise ValueError(f'MCS {index} is not valid at {bandwidth_hz / 1e6:g} MHz')
    scale = 10 * math.log10(bandwidth_hz / 20e6)
    if index == 10:
        return _SENSITIVITY_20MHZ[0] + scale - 3
    return _SENSITIVITY_20MHZ[index] + scale


def mcs_table(bandwidth_hz: float, guard_interval: str = 'normal') -> list[HaLowMcs]:
    """All valid MCS for a channel width, ordered by data rate."""
    table = []
    for index, (mod, bits, rate) in _MCS.items():
        if not is_valid_mcs(index, bandwidth_hz):
            continue
        table.append(HaLowMcs(
            index=index,
            modulation=mod,
            bits_per_subcarrier=bits,
            code_rate=rate,
            bandwidth_hz=bandwidth_hz,
            data_rate_bps=data_rate_bps(index, bandwidth_hz, guard_interval),
            sensitivity_dbm=sensitivity_dbm(index, bandwidth_hz),
        ))
    return sorted(table, key=lambda m: m.data_rate_bps)


def select_mcs(rx_power_dbm: float, bandwidth_hz: float) -> HaLowMcs | None:
    """Fastest MCS whose sensitivity is met (None = below MCS 0/10)."""
    best = None
    for mcs in mcs_table(bandwidth_hz):
        if rx_power_dbm >= mcs.sensitivity_dbm:
            best = mcs
    return best


def preamble_duration_s(bandwidth_hz: float) -> float:
    _check_bandwidth(bandwidth_hz)
    return 14 * 40e-6 if bandwidth_hz == 1e6 else 6 * 40e-6


def ppdu_duration_s(payload_bytes: int, mcs: HaLowMcs, mac_overhead_bytes: int = 30) -> float:
    """Airtime of a frame: preamble + ceil(bits / bits per symbol) symbols.

    ``mac_overhead_bytes`` covers MAC header + FCS (802.11 data frame).
    """
    if payload_bytes < 0:
        raise ValueError('payload must be >= 0')
    bits = 8 * (payload_bytes + mac_overhead_bytes) + 16 + 6  # SERVICE + tail
    t_sym = SYMBOL_DURATION_S['normal']
    bits_per_symbol = mcs.data_rate_bps * t_sym
    n_symbols = math.ceil(bits / bits_per_symbol)
    return preamble_duration_s(mcs.bandwidth_hz) + n_symbols * t_sym


def ack_duration_s(bandwidth_hz: float) -> float:
    """ACK frame (14 bytes) at the most robust MCS."""
    robust = mcs_table(bandwidth_hz)[0]
    return ppdu_duration_s(0, robust, mac_overhead_bytes=14)
