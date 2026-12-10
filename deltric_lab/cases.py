"""Publish verified case recordings and read both Lab and legacy caches."""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import engine

SOURCE_ROOT = engine.ROOT / 'deltric_minimal' / 'data'
LEGACY = engine.diag.OUT
EXCLUDED = {'holdout', 'source', 'raw'}


def dataset_path(name):
    root = SOURCE_ROOT.resolve()
    path = (root / (str(name) + '.npz')).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Unknown dataset')
    if EXCLUDED.intersection(path.relative_to(root).parts):
        raise ValueError('This runner uses development datasets')
    return path


def case_key(name):
    return name.replace('/', '__')


def read_entry(path):
    row = json.loads(path.read_text())
    artifact = row.get('artifact')
    if artifact is None:
        arrays = path.with_suffix('.npz')
    elif Path(artifact).name == artifact and artifact.endswith('.npz'):
        arrays = path.parent / 'artifacts' / artifact
    else:
        raise ValueError('Invalid case artifact')
    if not arrays.is_file():
        raise FileNotFoundError(arrays)
    return arrays, row


def index(data):
    rows = {}
    for root in (LEGACY, data):
        for path in sorted((root / 'cases').glob('*.json')):
            try:
                entry = read_entry(path)
                rows[entry[1]['dataset']] = entry
            except (ValueError, KeyError, OSError):
                continue
    return rows


def find(data, name):
    for root in (data, LEGACY):
        try:
            arrays, row = read_entry(root / 'cases' / (case_key(name) + '.json'))
        except FileNotFoundError:
            continue
        if row['dataset'] == name:
            return arrays, row
    raise ValueError('Dataset has no recorded case. Record it first.')


@lru_cache(maxsize=256)
def source_fingerprint(path, mtime_ns, size):
    return engine.diag.fingerprint(path)


def current_fingerprint(path):
    stat = path.stat()
    return source_fingerprint(path, stat.st_mtime_ns, stat.st_size)


def write_json(path, row):
    handle = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(row, handle, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def refresh(data, name, timeout, log):
    source = dataset_path(name)
    key = case_key(name)
    case_dir = data / 'cases'
    artifact_dir = case_dir / 'artifacts'
    artifact_dir.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    # A private output directory forces the estimator to run even when a cache
    # matches. Publish only after the subprocess and the evidence replay succeed.
    with tempfile.TemporaryDirectory(prefix='.record-', dir=case_dir) as temporary:
        staging = Path(temporary)
        with log.open('w') as handle:
            try:
                process = subprocess.run(
                    [sys.executable, engine.diag.__file__, '_one', '--dataset', name, '--out', str(staging)],
                    stdout=handle, stderr=subprocess.STDOUT, timeout=timeout,
                )
            except subprocess.TimeoutExpired as error:
                raise ValueError(f'Run exceeded {timeout}s. Log: {log}') from error
        if process.returncode:
            raise ValueError(f'Run failed. {log.read_text()[-1800:]}')
        arrays, row = read_entry(staging / 'cases' / (key + '.json'))
        settings = {**row['settings'], 'stage': row['stage']}
        with np.load(arrays, allow_pickle=False) as bundle:
            base = {field: bundle[field] for field in bundle.files}
        trace = engine.replay(base, settings)
        for field in ('final', 'claims', 'rejected'):
            if not np.array_equal(trace[field], base[field]):
                raise ValueError(f'Recorded {field} differ from the Lab replay. Log: {log}')
        if row['fingerprint'] != current_fingerprint(source):
            raise ValueError('Dataset or pipeline changed during recording. Run it again.')
        artifact = hashlib.sha256(arrays.read_bytes()).hexdigest() + '.npz'
        row.update(artifact=artifact, recorded_at=datetime.now(timezone.utc).isoformat())
        os.replace(arrays, artifact_dir / artifact)
        write_json(case_dir / (key + '.json'), row)
    return row
