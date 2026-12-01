"""5G NR physical layer tables and data-rate model.

  * Numerology (TS 38.211): SCS = 15 * 2^mu kHz, 14 OFDM symbols per
    slot (normal CP), slot duration = 1 ms / 2^mu.
  * Maximum transmission bandwidth N_RB, FR1 (TS 38.101-1 Table 5.3.2-1).
  * CQI tables (TS 38.214 Table 5.2.2.1-2 "64QAM" and 5.2.2.1-3
    "256QAM"): modulation, code rate x 1024 and spectral efficiency.
  * Approximate data rate (TS 38.306 section 4.1.2):

        rate = v * Qm * f * R * (N_RB * 12 / T_s) * (1 - OH)

    with T_s = 1e-3 / (14 * 2^mu). Here ``Qm * R`` is replaced by the
    CQI spectral efficiency and the scaling factor ``f`` by 1.

  * CQI selection: the highest CQI whose efficiency does not exceed the
    attenuated Shannon efficiency of the SINR (a common link-to-system
    abstraction; the standard leaves the mapping to the UE).
"""

from __future__ import annotations

from dataclasses import dataclass

from .link import AttenuatedShannon

SYMBOLS_PER_SLOT = 14
SUBCARRIERS_PER_RB = 12

# overhead OH (TS 38.306): (FR1 DL, FR1 UL, FR2 DL, FR2 UL)
OVERHEAD = {('FR1', 'DL'): 0.14, ('FR1', 'UL'): 0.08,
            ('FR2', 'DL'): 0.18, ('FR2', 'UL'): 0.10}

# TS 38.101-1 Table 5.3.2-1: {SCS kHz: {bandwidth MHz: N_RB}}
FR1_MAX_RB = {
    15: {5: 25, 10: 52, 15: 79, 20: 106, 25: 133, 30: 160, 40: 216, 50: 270},
    30: {5: 11, 10: 24, 15: 38, 20: 51, 25: 65, 30: 78, 40: 106, 50: 133,
         60: 162, 70: 189, 80: 217, 90: 245, 100: 273},
    60: {10: 11, 15: 18, 20: 24, 25: 31, 30: 38, 40: 51, 50: 65, 60: 79,
         70: 93, 80: 107, 90: 121, 100: 135},
}


@dataclass(frozen=True)
class CqiEntry:
    cqi: int
    modulation: str
    bits_per_symbol: int  # Qm
    code_rate_x1024: int
    efficiency: float  # bps/Hz


def _table(rows):
    qm = {'QPSK': 2, '16QAM': 4, '64QAM': 6, '256QAM': 8}
    return tuple(
        CqiEntry(i + 1, mod, qm[mod], rate, eff)
        for i, (mod, rate, eff) in enumerate(rows)
    )


# TS 38.214 Table 5.2.2.1-2 (CQI 1..15; CQI 0 = out of range)
CQI_TABLE_64QAM = _table([
    ('QPSK', 78, 0.1523), ('QPSK', 120, 0.2344), ('QPSK', 193, 0.3770),
    ('QPSK', 308, 0.6016), ('QPSK', 449, 0.8770), ('QPSK', 602, 1.1758),
    ('16QAM', 378, 1.4766), ('16QAM', 490, 1.9141), ('16QAM', 616, 2.4063),
    ('64QAM', 466, 2.7305), ('64QAM', 567, 3.3223), ('64QAM', 666, 3.9023),
    ('64QAM', 772, 4.5234), ('64QAM', 873, 5.1152), ('64QAM', 948, 5.5547),
])

# TS 38.214 Table 5.2.2.1-3 (CQI 1..15)
CQI_TABLE_256QAM = _table([
    ('QPSK', 78, 0.1523), ('QPSK', 193, 0.3770), ('QPSK', 449, 0.8770),
    ('16QAM', 378, 1.4766), ('16QAM', 490, 1.9141), ('16QAM', 616, 2.4063),
    ('64QAM', 466, 2.7305), ('64QAM', 567, 3.3223), ('64QAM', 666, 3.9023),
    ('64QAM', 772, 4.5234), ('64QAM', 873, 5.1152), ('256QAM', 711, 5.5547),
    ('256QAM', 797, 6.2266), ('256QAM', 885, 6.9141), ('256QAM', 948, 7.4063),
])

CQI_TABLES = {'64QAM': CQI_TABLE_64QAM, '256QAM': CQI_TABLE_256QAM}


def numerology_from_scs(scs_hz: float) -> int:
    """mu such that SCS = 15 kHz * 2^mu."""
    mapping = {15e3: 0, 30e3: 1, 60e3: 2, 120e3: 3, 240e3: 4}
    try:
        return mapping[scs_hz]
    except KeyError:
        raise ValueError('SCS must be 15, 30, 60, 120 or 240 kHz') from None


def slot_duration_s(mu: int) -> float:
    if not 0 <= mu <= 4:
        raise ValueError('numerology mu must be 0..4')
    return 1e-3 / 2**mu


def symbol_duration_s(mu: int) -> float:
    """Average OFDM symbol duration T_s (TS 38.306)."""
    return slot_duration_s(mu) / SYMBOLS_PER_SLOT


def max_resource_blocks(bandwidth_hz: float, scs_hz: float) -> int:
    """N_RB for an FR1 channel (TS 38.101-1 Table 5.3.2-1)."""
    scs_khz = int(scs_hz / 1e3)
    bw_mhz = round(bandwidth_hz / 1e6)
    try:
        return FR1_MAX_RB[scs_khz][bw_mhz]
    except KeyError:
        raise ValueError(
            f'no FR1 configuration for {bw_mhz} MHz with {scs_khz} kHz SCS'
        ) from None


def select_cqi(
    sinr_db: float,
    table: str = '64QAM',
    abstraction: AttenuatedShannon | None = None,
) -> CqiEntry | None:
    """Highest CQI supported at ``sinr_db`` (None = out of range)."""
    abstraction = abstraction or AttenuatedShannon(max_efficiency=10.0)
    target = abstraction.efficiency(sinr_db)
    best = None
    for entry in CQI_TABLES[table]:
        if entry.efficiency <= target:
            best = entry
    return best


def data_rate_bps(
    n_rb: int,
    mu: int,
    efficiency: float,
    layers: int = 1,
    frequency_range: str = 'FR1',
    direction: str = 'UL',
) -> float:
    """TS 38.306 approximate data rate for ``n_rb`` resource blocks."""
    if n_rb < 0:
        raise ValueError('n_rb must be >= 0')
    if layers < 1:
        raise ValueError('layers must be >= 1')
    try:
        overhead = OVERHEAD[(frequency_range, direction)]
    except KeyError:
        raise ValueError('frequency_range FR1/FR2, direction DL/UL') from None
    subcarriers_per_s = n_rb * SUBCARRIERS_PER_RB / symbol_duration_s(mu)
    return layers * efficiency * subcarriers_per_s * (1 - overhead)


def peak_data_rate_bps(
    bandwidth_hz: float,
    scs_hz: float,
    layers: int = 1,
    modulation_order: int = 8,
    direction: str = 'DL',
) -> float:
    """Peak rate of TS 38.306 (R_max = 948/1024)."""
    mu = numerology_from_scs(scs_hz)
    n_rb = max_resource_blocks(bandwidth_hz, scs_hz)
    efficiency = modulation_order * 948 / 1024
    return data_rate_bps(n_rb, mu, efficiency, layers, 'FR1', direction)


def bits_per_slot(n_rb: int, efficiency: float, mu: int, direction: str = 'UL') -> float:
    """Payload bits carried by ``n_rb`` RBs during one slot."""
    return data_rate_bps(n_rb, mu, efficiency, direction=direction) * slot_duration_s(mu)
