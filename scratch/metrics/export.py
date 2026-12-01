"""Export metrics to CSV and JSON files."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Sequence
from pathlib import Path


def _clean(value):
    """JSON has no NaN/inf: export them as null."""
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def write_json(data, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as fh:
        json.dump(_clean(data), fh, indent=2, sort_keys=True)
    return path


def write_csv(rows: Sequence[dict], path: str | Path, columns: Sequence[str] | None = None) -> Path:
    """Write dict rows; columns default to the keys of the first row."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0].keys()) if rows else []
    with path.open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns), extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    return path


def series_rows(series: dict[str, list[tuple[float, float]]]) -> list[dict]:
    """Long format rows: series, time, value."""
    return [
        {'series': name, 'time_s': t, 'value': v}
        for name in sorted(series)
        for t, v in series[name]
    ]


def read_csv(path: str | Path) -> list[dict]:
    with Path(path).open(newline='', encoding='utf-8') as fh:
        return list(csv.DictReader(fh))
