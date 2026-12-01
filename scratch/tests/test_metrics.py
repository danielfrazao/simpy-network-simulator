"""Tests of metrics collection and export."""

import json
import math

import pytest
from mac import PacketFactory
from metrics import (
    MetricsCollector,
    aggregate_summaries,
    confidence_interval_95,
    percentile,
    read_csv,
    series_rows,
    t_critical_95,
    write_csv,
    write_json,
)


# ---------- statistics ------------------------------------------------------
def test_percentile():
    data = [1, 2, 3, 4, 5]
    assert percentile(data, 0) == 1
    assert percentile(data, 50) == 3
    assert percentile(data, 100) == 5
    assert percentile(data, 25) == pytest.approx(2)
    assert math.isnan(percentile([], 50))
    with pytest.raises(ValueError):
        percentile(data, 101)


def test_t_critical_values():
    assert t_critical_95(1) == pytest.approx(12.706)
    assert t_critical_95(12) == pytest.approx(2.228)  # conservative lookup
    assert t_critical_95(100) == pytest.approx(1.96)
    with pytest.raises(ValueError):
        t_critical_95(0)


def test_confidence_interval():
    ci = confidence_interval_95([10, 12, 14])
    assert ci.mean == pytest.approx(12)
    assert ci.std == pytest.approx(2)
    assert ci.half_width == pytest.approx(4.303 * 2 / math.sqrt(3))
    assert ci.low < ci.mean < ci.high
    assert confidence_interval_95([5]).half_width == 0
    assert confidence_interval_95([]).n == 0


# ---------- collector -------------------------------------------------------
def _collector():
    metrics = MetricsCollector()
    factory = PacketFactory()
    for src, delay in ((0, 0.1), (0, 0.3), (1, 0.2)):
        p = factory.create(src, 9, 100, 0.0)
        metrics.on_generated(p)
        p.attempts = 1
        p.mark_delivered(delay)
        metrics.on_delivered(p)
    for reason in ('retry_limit', 'sim_end'):
        p = factory.create(1, 9, 100, 0.0)
        metrics.on_generated(p)
        metrics.on_dropped(p, reason)
    return metrics


def test_collector_counts_and_pdr():
    metrics = _collector()
    assert (metrics.generated, metrics.delivered, metrics.dropped) == (5, 3, 2)
    # 'sim_end' does not count as a failure
    assert metrics.packet_delivery_ratio() == pytest.approx(3 / 4)


def test_collector_summary():
    metrics = _collector()
    metrics.record('coverage', 0, 0.5)
    metrics.record('coverage', 1, 0.7)
    s = metrics.summary(duration_s=10)
    assert s['throughput_bps'] == pytest.approx(3 * 800 / 10)
    assert s['delay_mean_s'] == pytest.approx(0.2)
    assert s['delay_max_s'] == pytest.approx(0.3)
    assert s['dropped_retry_limit'] == 1
    assert s['coverage_mean'] == pytest.approx(0.6)
    with pytest.raises(ValueError):
        metrics.summary(0)


def test_per_node_rows():
    rows = _collector().per_node_rows()
    assert [r['node_id'] for r in rows] == [0, 1]
    assert rows[0]['pdr'] == 1.0
    assert rows[1]['dropped'] == 2


def test_aggregate_summaries():
    agg = aggregate_summaries([{'pdr': 0.9, 'radio': 'wifi'}, {'pdr': 0.7, 'radio': 'wifi'}])
    assert set(agg) == {'pdr'}
    assert agg['pdr'].mean == pytest.approx(0.8)


# ---------- export ----------------------------------------------------------
def test_write_and_read_csv(tmp_path):
    rows = [{'a': 1, 'b': 2.5}, {'a': 3, 'b': 4.0}]
    path = write_csv(rows, tmp_path / 'sub' / 'data.csv')
    back = read_csv(path)
    assert back == [{'a': '1', 'b': '2.5'}, {'a': '3', 'b': '4.0'}]


def test_write_json_handles_nan(tmp_path):
    path = write_json({'x': math.nan, 'y': [1.0, math.inf], 'z': 2}, tmp_path / 'r.json')
    assert json.loads(path.read_text()) == {'x': None, 'y': [1.0, None], 'z': 2}


def test_series_rows():
    rows = series_rows({'coverage': [(0, 0.5), (1, 0.6)]})
    assert rows == [
        {'series': 'coverage', 'time_s': 0, 'value': 0.5},
        {'series': 'coverage', 'time_s': 1, 'value': 0.6},
    ]
