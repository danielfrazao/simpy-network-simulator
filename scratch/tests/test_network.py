"""End-to-end tests: network assembly and the main entry point."""

import json
import random

import pytest
import simpy
from main_simulation import main, run_iteration
from network import Network
from node import create_static_nodes
from settings import settings_from_dict

RADIOS = ['wifi', '5g', 'nbiot', 'ltem']


def _settings(radio, traffic='periodic', **extra):
    data = {
        'simulation': {'sim_time': 30, 'time_step': 5},
        'radio': radio,
        'traffic': {'name': traffic, 'params': {'interval_s': 5}} if traffic == 'periodic'
        else traffic,
    }
    data.update(extra)
    return settings_from_dict(data)


def _network(radio, n_nodes=10, seed=1, **extra):
    settings = _settings(radio, **extra)
    env = simpy.Environment()
    nodes = create_static_nodes(n_nodes, 100, 100, random.Random(seed))
    net = Network(env, nodes, settings, random.Random(seed + 100))
    env.run(until=settings.simulation.sim_time)
    net.finalize()
    return net


@pytest.mark.parametrize('radio', RADIOS)
def test_light_load_is_delivered(radio):
    net = _network(radio)
    s = net.summary()
    assert s['radio'] == radio
    assert s['reachable_nodes'] == 10
    assert s['generated'] == pytest.approx(60, abs=10)
    assert s['pdr'] >= 0.95
    assert s['delay_mean_s'] > 0


@pytest.mark.parametrize('radio', RADIOS)
def test_energy_is_accounted(radio):
    net = _network(radio)
    for monitor in net.energy.values():
        assert monitor.elapsed_s() == pytest.approx(30)
        assert monitor.energy_j > 0
        assert monitor.time_in_state['tx'] > 0


def test_gateway_is_at_the_center_with_new_id():
    net = _network('wifi', n_nodes=4)
    assert net.gateway.node_id == 4
    assert (net.gateway.x, net.gateway.y) == (50.0, 50.0)


def test_same_seed_same_results():
    a = _network('wifi').summary()
    b = _network('wifi').summary()
    assert a == b


def test_power_saving_reduces_power():
    awake = _network('nbiot').summary()['power_mean_mw']
    psm = _network('nbiot', energy={'power_saving': {'name': 'psm'}}).summary()['power_mean_mw']
    assert psm < awake


def test_depleted_battery_drops_packets():
    net = _network('wifi', energy={'battery': {'capacity_mah': 1e-6}})
    assert net.metrics.drop_reasons['battery'] > 0


def test_twt_service_period_delays_uplink():
    free = _network('wifi').summary()['delay_mean_s']
    twt = _network('wifi', energy={'power_saving': {
        'name': 'twt',
        'params': {'wake_interval_s': 4, 'wake_duration_s': 0.5, 'enforce_service_period': True},
    }}).summary()['delay_mean_s']
    assert twt > free


def test_far_nodes_are_out_of_coverage():
    settings = _settings('wifi', simulation={'area_width': 20000, 'area_height': 20000,
                                              'sim_time': 10, 'time_step': 5,
                                              'grid_resolution': 100})
    env = simpy.Environment()
    nodes = create_static_nodes(10, 20000, 20000, random.Random(3))
    net = Network(env, nodes, settings, random.Random(4))
    assert net.reachable_nodes() < 10


def test_run_iteration_without_traffic_has_no_network():
    result = run_iteration(0, 5, seed=1)
    assert result.network is None
    assert 'pdr' not in result.summary()


def test_traffic_does_not_move_nodes():
    plain = run_iteration(0, 5, seed=1)
    busy = run_iteration(0, 5, seed=1, settings=_settings('5g'))
    assert [n.position for n in plain.nodes] == [n.position for n in busy.nodes]


def test_main_with_traffic_and_export(tmp_path, capsys):
    results = main([
        '--nNodes=8', '--simulIteration=2', '--radio=ltem', '--traffic=poisson',
        f'--output={tmp_path}',
    ])
    assert len(results) == 2
    out = capsys.readouterr().out
    assert 'PDR' in out
    assert 'mean over iterations' in out
    summary = json.loads((tmp_path / 'iteration_0_summary.json').read_text())
    assert summary['radio'] == 'ltem'
    assert (tmp_path / 'iteration_1_nodes.csv').is_file()
    assert (tmp_path / 'aggregate.json').is_file()


def test_main_with_config_file(tmp_path):
    cfg = tmp_path / 'cfg.json'
    cfg.write_text(json.dumps({
        'simulation': {'sim_time': 10},
        'radio': {'name': '5g', 'params': {'scenario': 'UMi'}},
        'traffic': 'periodic',
    }))
    results = main(['--nNodes=5', f'--config={cfg}'])
    assert results[0].radio.scenario == 'UMi'
    assert results[0].network.traffic.name == 'periodic'


def test_cli_rejects_missing_config():
    with pytest.raises(SystemExit):
        main(['--config=does_not_exist.json'])


def test_command_line_overrides_settings():
    from main_simulation import parse_args, resolve_settings

    assert resolve_settings(parse_args([])).radio.name == 'wifi'
    assert resolve_settings(parse_args(['--radio=5G'])).radio.name == '5g'
    assert resolve_settings(parse_args(['--traffic=poisson'])).traffic.name == 'poisson'
