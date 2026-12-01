"""Radio technologies available to the simulation.

Usage:
    from radio import create_radio

    radio = create_radio('5g', scenario='UMi')
    rssi = radio.rssi_dbm(distance_m=120, rng=rng)

Registered names:
    wifi  - Wi-Fi HaLow (IEEE 802.11ah)
    5g    - 5G NR (3GPP TR 38.901)

To add a new technology: subclass ``RadioProfile`` (see ``base.py``)
and call ``register_radio('name', MyProfile)``.
"""

from __future__ import annotations

from .base import RadioProfile
from .nr5g import NR5GProfile
from .o2i import O2IPenetration
from .wifi_halow import WifiHaLowProfile

_REGISTRY: dict[str, type[RadioProfile]] = {
    'wifi': WifiHaLowProfile,
    '5g': NR5GProfile,
}


def register_radio(name: str, profile_cls: type[RadioProfile]) -> None:
    if not (isinstance(profile_cls, type) and issubclass(profile_cls, RadioProfile)):
        raise TypeError('profile_cls must be a RadioProfile subclass')
    _REGISTRY[name.lower()] = profile_cls


def available_radios() -> list[str]:
    return sorted(_REGISTRY)


def radio_name(radio: RadioProfile) -> str:
    """Registry name of a radio instance (e.g. 'wifi')."""
    for name, cls in _REGISTRY.items():
        if type(radio) is cls:
            return name
    raise ValueError(f'radio {radio!r} is not registered')


def create_radio(name: str, **kwargs) -> RadioProfile:
    """Create a radio by name; kwargs go to the profile."""
    try:
        cls = _REGISTRY[name.lower()]
    except KeyError:
        raise ValueError(
            f'unknown radio {name!r}; available: {available_radios()}'
        ) from None
    return cls(**kwargs)


__all__ = [
    'NR5GProfile',
    'O2IPenetration',
    'RadioProfile',
    'WifiHaLowProfile',
    'available_radios',
    'create_radio',
    'radio_name',
    'register_radio',
]
