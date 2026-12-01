"""Simulation settings: defaults, JSON/YAML loading and validation.

Example ``config.json`` (every section is optional)::

    {
      "simulation": {"area_width": 200, "sim_time": 300},
      "radio": {"name": "5g", "params": {"scenario": "UMi"}},
      "traffic": {"name": "periodic", "params": {"interval_s": 30}},
      "mac": {"retry_limit": 5, "policy": "proportional_fair"},
      "energy": {
        "battery": {"capacity_mah": 2000, "voltage_v": 3.6},
        "power_saving": {"name": "psm", "params": {"active_timer_s": 30}}
      },
      "output": {"directory": "results"}
    }

YAML files are accepted when PyYAML is installed.
Command-line arguments (``--radio``, ``--traffic``, ...) override the file.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path


@dataclass(frozen=True)
class SimulationConfig:
    """Fixed scenario parameters."""

    area_width: float = 100.0  # m
    area_height: float = 100.0  # m
    sensing_radius: float = 10.0  # m
    sim_time: float = 100.0  # s
    time_step: float = 1.0  # s
    grid_resolution: float = 1.0  # m

    def __post_init__(self):
        for name in ('area_width', 'area_height', 'sim_time', 'time_step', 'grid_resolution'):
            if getattr(self, name) <= 0:
                raise ValueError(f'simulation.{name} must be > 0')
        if self.sensing_radius < 0:
            raise ValueError('simulation.sensing_radius must be >= 0')
        if self.time_step > self.sim_time:
            raise ValueError('simulation.time_step must not exceed sim_time')


@dataclass(frozen=True)
class Component:
    """A named, pluggable component and its keyword parameters."""

    name: str
    params: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('component name must be a non-empty string')
        if not isinstance(self.params, dict):
            raise ValueError('component params must be a mapping')


@dataclass(frozen=True)
class MacConfig:
    retry_limit: int = 7
    queue_limit: int = 50
    policy: str = 'round_robin'  # cellular scheduler
    bler: float = 0.1
    max_harq: int = 4
    uplink_tx_power_dbm: float = 23.0  # UE power for 5G uplink
    gnb_noise_figure_db: float = 5.0


@dataclass(frozen=True)
class EnergyConfig:
    battery: dict = field(default_factory=dict)
    power_profile: dict = field(default_factory=dict)  # overrides of the preset
    power_saving: Component = field(default_factory=lambda: Component('none'))


@dataclass(frozen=True)
class OutputConfig:
    directory: str | None = None


@dataclass(frozen=True)
class Settings:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    radio: Component = field(default_factory=lambda: Component('wifi'))
    traffic: Component = field(default_factory=lambda: Component('none'))
    mac: MacConfig = field(default_factory=MacConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def with_overrides(
        self,
        radio: str | None = None,
        traffic: str | None = None,
        output: str | None = None,
    ) -> Settings:
        """Return a copy with command-line overrides applied.

        Changing the component name resets its parameters, since they
        belong to the previous component.
        """
        result = self
        if radio is not None and radio != self.radio.name:
            result = replace(result, radio=Component(radio))
        if traffic is not None and traffic != self.traffic.name:
            result = replace(result, traffic=Component(traffic))
        if output is not None:
            result = replace(result, output=OutputConfig(output))
        return result


def _build(cls, data: dict, section: str):
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise ValueError(f'section {section!r} must be a mapping')
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f'unknown keys in {section!r}: {sorted(unknown)}')
    return cls(**data)


def _component(data, section: str, default: str) -> Component:
    if data is None:
        return Component(default)
    if isinstance(data, str):
        return Component(data)
    return _build(Component, data, section)


def settings_from_dict(data: dict) -> Settings:
    if not isinstance(data, dict):
        raise ValueError('settings must be a mapping')
    known = {f.name for f in fields(Settings)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f'unknown sections: {sorted(unknown)}')

    energy_data = dict(data.get('energy') or {})
    power_saving = _component(energy_data.pop('power_saving', None), 'energy.power_saving', 'none')
    energy = _build(EnergyConfig, energy_data, 'energy')
    energy = replace(energy, power_saving=power_saving)

    return Settings(
        simulation=_build(SimulationConfig, data.get('simulation'), 'simulation'),
        radio=_component(data.get('radio'), 'radio', 'wifi'),
        traffic=_component(data.get('traffic'), 'traffic', 'none'),
        mac=_build(MacConfig, data.get('mac'), 'mac'),
        energy=energy,
        output=_build(OutputConfig, data.get('output'), 'output'),
    )


def load_settings(path: str | Path) -> Settings:
    """Load settings from a .json, .yaml or .yml file."""
    path = Path(path)
    text = path.read_text(encoding='utf-8')
    if path.suffix.lower() in ('.yaml', '.yml'):
        try:
            import yaml  # noqa: PLC0415
        except ImportError:
            raise ValueError('install PyYAML to read YAML settings') from None
        data = yaml.safe_load(text) or {}
    elif path.suffix.lower() == '.json':
        data = json.loads(text)
    else:
        raise ValueError('settings file must be .json, .yaml or .yml')
    return settings_from_dict(data)
