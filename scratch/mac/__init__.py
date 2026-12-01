"""Medium access control: packets, traffic, channel and MAC protocols.

  * Wi-Fi HaLow  -> ``CsmaCaMac`` (802.11 DCF) over a ``SharedChannel``
  * 5G / NB-IoT / LTE-M -> ``UplinkScheduler`` at the base station,
    one ``CellularUeMac`` per node
"""

from __future__ import annotations

from .channel import LinkTable, SharedChannel, Transmission
from .csma_ca import CsmaCaMac, DcfParameters
from .packet import DROP_REASONS, Packet, PacketFactory
from .scheduler import (
    POLICIES,
    CellularUeMac,
    IoTResourceModel,
    NrResourceModel,
    UplinkScheduler,
)
from .traffic import (
    NoTraffic,
    PeriodicTraffic,
    PoissonTraffic,
    TR45820Traffic,
    TrafficModel,
    available_traffic_models,
    create_traffic,
)

__all__ = [
    'DROP_REASONS',
    'POLICIES',
    'CellularUeMac',
    'CsmaCaMac',
    'DcfParameters',
    'IoTResourceModel',
    'LinkTable',
    'NoTraffic',
    'NrResourceModel',
    'Packet',
    'PacketFactory',
    'PeriodicTraffic',
    'PoissonTraffic',
    'SharedChannel',
    'TR45820Traffic',
    'TrafficModel',
    'Transmission',
    'UplinkScheduler',
    'available_traffic_models',
    'create_traffic',
]
