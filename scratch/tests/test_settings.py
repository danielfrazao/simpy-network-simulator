"""Tests of the settings loader."""

import json
from pathlib import Path

import pytest
from settings import Component, Settings, SimulationConfig, load_settings, settings_from_dict


# ---------- settings --------------------------------------------------------
def test_default_settings():
    s = Settings()
    assert s.radio == Component('wifi')
    assert s.traffic.name == 'none'
    assert s.simulation == SimulationConfig()
    assert s.energy.power_saving.name == 'none'


def test_settings_from_dict():
    s = settings_from_dict({
        'simulation': {'area_width': 500, 'sim_time': 20},
        'radio': {'name': '5g', 'params': {'scenario': 'UMi'}},
        'traffic': 'poisson',
        'mac': {'policy': 'proportional_fair'},
        'energy': {'battery': {'capacity_mah': 2000}, 'power_saving': {'name': 'psm'}},
        'output': {'directory': 'out'},
    })
    assert s.simulation.area_width == 500
    assert s.radio.params == {'scenario': 'UMi'}
    assert s.traffic.name == 'poisson'
    assert s.mac.policy == 'proportional_fair'
    assert s.energy.power_saving.name == 'psm'
    assert s.output.directory == 'out'


@pytest.mark.parametrize('bad', [
    {'unknown': {}},
    {'simulation': {'speed': 3}},
    {'simulation': {'sim_time': -1}},
    {'simulation': 'fast'},
    {'radio': {'name': ''}},
])
def test_invalid_settings(bad):
    with pytest.raises(ValueError):
        settings_from_dict(bad)


def test_overrides_reset_component_params():
    s = settings_from_dict({'radio': {'name': '5g', 'params': {'scenario': 'UMi'}}})
    assert s.with_overrides(radio='5g').radio.params == {'scenario': 'UMi'}
    assert s.with_overrides(radio='nbiot').radio == Component('nbiot')
    assert s.with_overrides(output='res').output.directory == 'res'


def test_load_settings_json(tmp_path):
    path = tmp_path / 'cfg.json'
    path.write_text(json.dumps({'radio': 'ltem', 'traffic': {'name': 'periodic'}}))
    s = load_settings(path)
    assert s.radio.name == 'ltem'
    assert s.traffic.name == 'periodic'


def test_load_settings_rejects_unknown_extension(tmp_path):
    path = tmp_path / 'cfg.toml'
    path.write_text('')
    with pytest.raises(ValueError):
        load_settings(path)


def test_example_config_is_valid():
    example = Path(__file__).resolve().parent.parent / 'examples' / 'config.json'
    s = load_settings(example)
    assert s.traffic.name != 'none'
