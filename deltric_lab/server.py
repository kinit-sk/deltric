#!/usr/bin/env python3
"""Dependency-free HTTP server for DelTriC Lab (loopback by default)."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from tempfile import NamedTemporaryFile
import threading
from urllib.parse import parse_qs, urlparse
import uuid
import webbrowser

import sys

REVIEW_ONLY = __name__ == '__main__' and '--review-only' in sys.argv
if not REVIEW_ONLY:
    import numpy as np
    import cases
    import engine

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
STATIC = ROOT / 'static'
LOCK = threading.RLock()
TRACE_LOCK = threading.Lock()
POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix='lab-job')
CACHE = OrderedDict()
JOBS = {}
PUBLIC_HOST = None
for folder in ('cases', 'experiments', 'snapshots', 'notes', 'workspaces', 'logs', 'exports',
               'label_review/img', 'label_review/annotations'):
    (DATA / folder).mkdir(parents=True, exist_ok=True)
REVIEW = DATA / 'label_review'
VERDICTS = ('follows', 'partly', 'none', 'unsure')


def now():
    return datetime.now(timezone.utc).isoformat()


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    cases.write_json(path, clean(value))


def write_arrays(path, **arrays):
    handle = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            np.savez_compressed(handle, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def identifier(value):
    value = str(value)
    if not value or len(value) > 150 or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in value):
        raise ValueError('Invalid record ID')
    if value in ('.', '..'):
        raise ValueError('Invalid record ID')
    return value


def saved_experiment(run):
    root = DATA / 'experiments'
    path = root / (identifier(run) + '.json')
    if path.exists():
        return path, json.loads(path.read_text())
    # Older data bundles can store the public run ID under a different filename.
    for path in root.glob('*.json'):
        row = json.loads(path.read_text())
        if row.get('run_id') == run:
            return path, row
    raise ValueError('Saved experiment was not found')


def record(name, run='default'):
    source = cases.dataset_path(name)
    arrays, row = cases.find(DATA, name)
    version = row.get('artifact', row['fingerprint'])
    current = cases.current_fingerprint(source)
    key = (name, run, version, current)
    with TRACE_LOCK:
        if key in CACHE:
            CACHE.move_to_end(key)
            return CACHE[key]
        saved = None
        if run != 'default':
            experiment_path, saved = saved_experiment(run)
            if saved['dataset'] != name:
                raise ValueError('Experiment belongs to a different dataset')
            snapshot = DATA / 'snapshots' / identifier(saved.get('snapshot', saved['fingerprint']))
            if snapshot.with_suffix('.json').exists() and snapshot.with_suffix('.npz').exists():
                row = json.loads(snapshot.with_suffix('.json').read_text())
                arrays = snapshot.with_suffix('.npz')
        sidecar = source.with_suffix('.json')
        metadata = json.loads(sidecar.read_text()) if sidecar.exists() else {}
        names = row.get('feature_names', metadata.get('features', []))
        with np.load(arrays, allow_pickle=False) as bundle:
            base = {field: bundle[field] for field in bundle.files}
        for left, right in [('ra', 'dec'), ('pmra', 'pmdec'), ('parallax', 'pmra')]:
            if left in names and right in names:
                base[f'{left} / {right}'] = base['X'][:, [names.index(left), names.index(right)]]
        row = {**row, 'feature_names': names, 'run_id': 'default',
               'name': 'Recorded default',
               'settings': {**row['settings'], 'density_clip': False,
                            'stage': row.get('stage', 'cost_gate')}}
        row['stale'] = row.get('fingerprint') != current
        row['historical'] = run != 'default' and row.get('artifact', row['fingerprint']) != version
        if run == 'default':
            data = engine.replay(base, row['settings'])
            if not np.array_equal(data['final'], base['final']):
                raise ValueError('Saved case no longer replays against current algorithm. Run a fresh case from Datasets.')
        else:
            default_meta = row.copy()
            if saved.get('fingerprint') != row.get('fingerprint'):
                raise ValueError('Experiment uses an older case. Re-run its settings against the current recorded case.')
            row = {**row, **saved, 'stale': row['stale'], 'historical': row['historical']}
            data = engine.replay(base, row['settings'])
            data['_recorded_meta'] = default_meta
            with np.load(experiment_path.with_suffix('.npz'), allow_pickle=False) as a:
                if not np.array_equal(data['final'], a['final']):
                    raise ValueError('Experiment no longer replays. Re-run its settings.')
        result = (data, row, base)
        CACHE[key] = result
        while len(CACHE) > 5:
            CACHE.popitem(last=False)
        return result


def settings_from(body):
    source = body.get('settings', body)
    result = {k: float(source[k]) for k in ('reach', 'penalty', 'density')}
    if not all(np.isfinite(v) and 0 <= v <= 10000 for v in result.values()):
        raise ValueError('Settings must be finite numbers between 0 and 10,000')
    stage = source.get('stage', 'evolved')
    if stage not in ('evolved', 'cost_gate'):
        raise ValueError('Stage must be evolved or cost_gate')
    result['stage'] = stage
    result['density_clip'] = stage == 'cost_gate' and bool(source.get('density_clip', False))
    if 'density_k' in source:
        result['density_k'] = int(source['density_k'])
        if not 1 <= result['density_k'] <= 10000:
            raise ValueError('Density neighbors must be between 1 and 10,000')
    return result


def experiment(name, settings, title, *, rerun_of=None):
    _, default, base = record(name)
    with TRACE_LOCK:
        data = engine.replay(base, settings)
        data['_recorded_meta'] = default
    run = uuid.uuid4().hex
    after = engine.diag.scores(base['y'], data['final'])
    baseline = default.get('artifact', default['fingerprint'])
    snapshot_id = hashlib.sha256(f'{name}\n{baseline}'.encode()).hexdigest()
    meta = {**default, 'dataset': name, 'run_id': run,
        'name': title or f"Reach {settings['reach']:g} · penalty {settings['penalty']:g} · density {settings['density']:g}",
        'created': now(), 'settings': settings, 'stage': settings['stage'],
        'snapshot': snapshot_id, 'rerun_of': rerun_of,
        'after': after, 'claims': len(data['claims']),
        'proposed': len(data['claims']) + len(data.get('rejected', [])),
        'rejected': len(data.get('rejected', [])),
        'swallowed_anomalies': int((data['y'][data['claims'][:, 0].astype(int)] < 0).sum()),
        'recovered_normals': int((data['y'][data['claims'][:, 0].astype(int)] >= 0).sum()),
        'delta': {k: after[k] - default['before'][k] if default['before'][k] is not None else None
                  for k in ('ari_all', 'ari_clean', 'f1', 'recall')}}
    with LOCK:
        snapshot = DATA / 'snapshots' / snapshot_id
        if not (snapshot.with_suffix('.npz').exists() and snapshot.with_suffix('.json').exists()):
            write_arrays(snapshot.with_suffix('.npz'), **{k: v for k, v in base.items() if isinstance(v, np.ndarray)})
            write_json(snapshot.with_suffix('.json'), default)
        write_arrays(DATA / 'experiments' / (run + '.npz'), final=data['final'],
            claims=data['claims'], rejected=data.get('rejected', np.empty((0, 5))))
        write_json(DATA / 'experiments' / (run + '.json'), meta)
    return meta


def refresh_experiment(saved):
    name = saved['dataset']
    _, default, _ = record(name)
    baseline = default.get('artifact', default['fingerprint'])
    for row in experiments(name):
        if row.get('rerun_of') == saved['run_id'] and row.get('artifact', row['fingerprint']) == baseline:
            return row
    settings = settings_from(saved)
    return experiment(name, settings, saved['name'], rerun_of=saved['run_id'])


def job(kind, fn):
    job_id = uuid.uuid4().hex
    JOBS[job_id] = dict(id=job_id, kind=kind, status='running', created=now(), progress='Starting…')
    def execute():
        try:
            result = fn(JOBS[job_id])
            JOBS[job_id].update(status='complete', result=clean(result), finished=now())
        except Exception as error:
            JOBS[job_id].update(status='error', error=str(error), finished=now())
    POOL.submit(execute)
    return JOBS[job_id]


def experiments(name):
    rows = [json.loads(p.read_text()) for p in (DATA / 'experiments').glob('*.json')]
    return sorted([r for r in rows if r['dataset'] == name], key=lambda r: r['created'], reverse=True)


def catalog():
    evaluated = cases.index(DATA)
    rows = []
    source_root = cases.SOURCE_ROOT
    for path in sorted(source_root.rglob('*.npz')):
        relative = path.relative_to(source_root)
        if cases.EXCLUDED.intersection(relative.parts):
            continue
        name = relative.with_suffix('').as_posix()
        row = dict(dataset=name, ready=name in evaluated, bytes=path.stat().st_size)
        if name in evaluated:
            meta = evaluated[name][1]
            row.update(n=meta['n'], d=meta['d'], delta=meta['delta'], after=meta['after'],
                swallowed_anomalies=meta['swallowed_anomalies'], recovered_normals=meta['recovered_normals'],
                stale=meta['fingerprint'] != cases.current_fingerprint(path),
                recorded_at=meta.get('recorded_at'))
        else:
            # Metadata is cheap; opening every compressed X array is not.
            sidecar = path.with_suffix('.json')
            if sidecar.exists():
                try:
                    meta = json.loads(sidecar.read_text())
                    row.update(n=meta.get('n_samples', meta.get('n')), d=meta.get('n_features', meta.get('d')))
                except (ValueError, AttributeError):
                    pass
        rows.append(row)
    return rows


def refresh_cache(timeout, workers, refresh_experiments):
    entries = cases.index(DATA)
    names = sorted(entries, key=lambda name: entries[name][1].get('seconds', 0), reverse=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    succeeded = set()
    errors = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(cases.refresh, DATA, name, timeout,
                            DATA / 'logs' / stamp / (cases.case_key(name) + '.log')): name
                for name in names}
        for task in as_completed(jobs):
            name = jobs[task]
            try:
                row = task.result()
            except Exception as error:
                errors += 1
                print(f'Failed {name}: {error}', flush=True)
            else:
                succeeded.add(name)
                print(f'Recorded {name} ({row["claims"]} claims)', flush=True)
    if refresh_experiments:
        for name in sorted(succeeded):
            for saved in experiments(name):
                if saved.get('rerun_of'):
                    continue
                try:
                    row = refresh_experiment(saved)
                except Exception as error:
                    errors += 1
                    print(f'Failed experiment {saved["run_id"]}: {error}', flush=True)
                else:
                    print(f'Recalculated experiment {saved["run_id"]} → {row["run_id"]}', flush=True)
    print(f'{len(succeeded)}/{len(names)} cases refreshed, {errors} failures', flush=True)
    return int(bool(errors or not names))


def review_annotator(value):
    name = ' '.join(str(value or '').split())
    if not 1 <= len(name) <= 60:
        raise ValueError('Enter your name (1–60 characters)')
    slug = ''.join(c if c.isalnum() else '-' for c in name.lower()).strip('-') or 'annotator'
    return name, REVIEW / 'annotations' / (slug + '.json')


def review_manifest():
    path = REVIEW / 'manifest.json'
    return json.loads(path.read_text()) if path.exists() else dict(sets=[], missing=[])


def review_export():
    sets = {s['id']: s for s in review_manifest()['sets']}
    rows = ['annotator,dataset,split,verdict,comment,updated']
    def cell(v):
        v = str(v if v is not None else '')
        return '"' + v.replace('"', '""') + '"' if any(c in v for c in ',"\n') else v
    for path in sorted((REVIEW / 'annotations').glob('*.json')):
        record = json.loads(path.read_text())
        for set_id, row in sorted(record['verdicts'].items()):
            meta = sets.get(set_id, {})
            rows.append(','.join(cell(v) for v in (record['annotator'], meta.get('dataset', set_id),
                meta.get('split'), row.get('verdict'), row.get('comment'), row.get('updated'))))
    return ('\n'.join(rows) + '\n').encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        if args and str(args[0]).split(' ')[0] not in ('GET', 'POST'):
            super().log_message(format, *args)

    def respond(self, value, code=200):
        payload = json.dumps(value if REVIEW_ONLY else clean(value), ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(payload)

    def valid_host(self):
        host = self.headers.get('Host', '').split(':')[0]
        origin = self.headers.get('Origin')
        allowed = ('127.0.0.1', 'localhost')
        if PUBLIC_HOST:
            allowed += (PUBLIC_HOST,)
        return host in allowed and (not origin or
            urlparse(origin).netloc == self.headers.get('Host'))

    def do_GET(self):
        if not self.valid_host():
            return self.respond({'error': 'Local origin required'}, 403)
        parsed = urlparse(self.path)
        if REVIEW_ONLY:
            if parsed.path == '/':
                parsed = parsed._replace(path='/review')
            if parsed.path not in ('/review', '/review.js', '/style.css', '/api/label-review',
                                   '/api/label-review/export.csv') and not parsed.path.startswith('/label-review/img/'):
                return self.respond({'error': 'Not found'}, 404)
        query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        name, run = query.get('dataset'), query.get('run', 'default')
        try:
            if parsed.path == '/api/catalog':
                return self.respond(catalog())
            if parsed.path == '/api/case':
                data, meta, recorded = record(name, run)
                return self.respond(engine.serialize_case(data, meta, recorded))
            if parsed.path == '/api/point':
                data, meta, _ = record(name, run)
                candidate = int(query['cluster']) if 'cluster' in query else None
                return self.respond(engine.point_evidence(data, meta, int(query['node']), int(query.get('count', len(data['claims']))), candidate))
            if parsed.path == '/api/experiments':
                return self.respond(experiments(name))
            if parsed.path == '/api/notes':
                rows = [json.loads(p.read_text()) for p in (DATA / 'notes').glob('*.json')]
                return self.respond(sorted([r for r in rows if r['dataset'] == name], key=lambda r: r['created'], reverse=True))
            if parsed.path == '/api/workspace':
                path = DATA / 'workspaces' / (name.replace('/', '__') + '.json')
                cases.dataset_path(name)
                return self.respond(json.loads(path.read_text()) if path.exists() else {})
            if parsed.path == '/api/job':
                return self.respond(JOBS[query['id']])
            if parsed.path == '/api/export':
                data, meta, recorded = record(name, run)
                notes = [json.loads(p.read_text()) for p in (DATA / 'notes').glob('*.json')]
                notes = [r for r in notes if r['dataset'] == name]
                payload = dict(meta=meta, notes=notes, claims=data['claims'],
                    timeline=data['timeline'], proposals=data['_events'], rejected=data['rejected'],
                    rejection_checks=data['_checks'], context=data['_context'])
                if 'node' in query:
                    payload['point'] = engine.point_evidence(data, meta, int(query['node']), int(query.get('count', len(data['claims']))))
                with LOCK:
                    write_json(DATA / 'exports' / (name.replace('/', '__') + '_' + identifier(run) + '.json'), payload)
                return self.respond(payload)
            if parsed.path == '/api/label-review':
                manifest = review_manifest()
                verdicts = {}
                if query.get('annotator'):
                    _, path = review_annotator(query['annotator'])
                    verdicts = json.loads(path.read_text())['verdicts'] if path.exists() else {}
                return self.respond(dict(manifest, verdicts=verdicts))
            files = {'/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css',
                     '/review': 'review.html', '/review.js': 'review.js'}
            if parsed.path == '/api/label-review/export.csv':
                path, payload, kind = None, review_export(), 'text/csv; charset=utf-8'
            elif parsed.path.startswith('/label-review/img/'):
                name = identifier(parsed.path.rsplit('/', 1)[1])
                if not name.endswith('.png'):
                    return self.respond({'error': 'Not found'}, 404)
                path = REVIEW / 'img' / name
                payload, kind = path.read_bytes(), 'image/png'
            elif parsed.path in files:
                path = STATIC / files[parsed.path]
                payload = path.read_bytes()
                kind = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
            else:
                return self.respond({'error': 'Not found'}, 404)
            self.send_response(200)
            if parsed.path == '/api/label-review/export.csv':
                self.send_header('Content-Disposition', 'attachment; filename="label-review.csv"')
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(payload)
        except (ValueError, KeyError, FileNotFoundError) as error:
            self.respond({'error': str(error)}, 400)
        except Exception as error:
            self.respond({'error': f'{type(error).__name__}: {error}'}, 500)

    def do_POST(self):
        if not self.valid_host():
            return self.respond({'error': 'Local origin required'}, 403)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length < 1 or length > 200000:
                raise ValueError('Invalid request size')
            body = json.loads(self.rfile.read(length))
            route = urlparse(self.path).path
            if route == '/api/label-review':
                annotator, path = review_annotator(body.get('annotator'))
                set_id = str(body.get('id', ''))
                if set_id not in {s['id'] for s in review_manifest()['sets']}:
                    raise ValueError('Unknown review set')
                verdict = body.get('verdict')
                if verdict is not None and verdict not in VERDICTS:
                    raise ValueError('Unknown verdict')
                comment = str(body.get('comment', '')).strip()[:4000]
                with LOCK:
                    record = json.loads(path.read_text()) if path.exists() else dict(annotator=annotator, verdicts={})
                    if verdict is None and not comment:
                        record['verdicts'].pop(set_id, None)
                    else:
                        record['verdicts'][set_id] = dict(verdict=verdict, comment=comment, updated=now())
                    record['annotator'] = annotator
                    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as tmp:
                        json.dump(record, tmp, ensure_ascii=False, indent=2)
                    Path(tmp.name).replace(path)
                return self.respond(dict(saved=True, verdicts=record['verdicts']))
            if REVIEW_ONLY:
                return self.respond({'error': 'Not found'}, 404)
            name = body.get('dataset')
            cases.dataset_path(name)
            if route == '/api/experiment':
                settings = settings_from(body)
                return self.respond(job('experiment', lambda state: experiment(name, settings, str(body.get('name', ''))[:200])))
            if route == '/api/experiment/refresh':
                previous = identifier(body['run'])
                _, saved = saved_experiment(previous)
                if saved['dataset'] != name:
                    raise ValueError('Experiment belongs to a different dataset')
                return self.respond(job('experiment', lambda state: refresh_experiment(saved)))
            if route == '/api/sweep':
                settings = settings_from(body)
                values = [float(v) for v in body['reaches']]
                if not 1 <= len(values) <= 12 or not all(np.isfinite(v) and 0 <= v <= 10000 for v in values):
                    raise ValueError('Use 1–12 finite reach values between 0 and 10,000')
                def sweep(state):
                    result = []
                    for i, reach in enumerate(values):
                        state['progress'] = f'Run {i + 1} of {len(values)} · reach {reach:g}'
                        result.append(experiment(name, {**settings, 'reach': reach}, f'Sweep · reach {reach:g}'))
                    return result
                return self.respond(job('sweep', sweep))
            if route == '/api/evaluate':
                timeout = max(10, min(900, int(body.get('timeout', 180))))
                def evaluate(state):
                    log = DATA / 'logs' / (state['id'] + '.log')
                    state['progress'] = f'Clustering {name} · time limit {timeout}s'
                    cases.refresh(DATA, name, timeout, log)
                    return dict(dataset=name, log=str(log))
                return self.respond(job('evaluate', evaluate))
            if route == '/api/notes':
                text = str(body.get('text', '')).strip()
                if not text or len(text) > 20000:
                    raise ValueError('Write a note of 1–20,000 characters')
                note_id = identifier(body.get('id', uuid.uuid4().hex))
                path = DATA / 'notes' / (note_id + '.json')
                with LOCK:
                    existing = json.loads(path.read_text()) if path.exists() else {}
                    if existing and existing['dataset'] != name:
                        raise ValueError('Note belongs to another dataset')
                    note = dict(id=note_id, dataset=name, run=identifier(body.get('run', 'default')),
                        node=body.get('node'), frame=body.get('frame'), text=text,
                        created=existing.get('created', now()), updated=now())
                    scope = body.get('scope', existing.get('scope'))
                    if scope in ('reassignment', 'full'):
                        note['scope'] = scope
                    write_json(path, note)
                return self.respond(note)
            if route == '/api/workspace':
                path = DATA / 'workspaces' / (name.replace('/', '__') + '.json')
                with LOCK:
                    write_json(path, body.get('state', {}))
                return self.respond({'saved': True})
            raise ValueError('Unknown action')
        except (ValueError, KeyError, TypeError, FileNotFoundError) as error:
            self.respond({'error': str(error)}, 400)
        except Exception as error:
            self.respond({'error': f'{type(error).__name__}: {error}'}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-only', action='store_true', help='run the label review using only standard Python')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--host', default='127.0.0.1',
        help='bind address; use the VPN interface address for tailnet-only serving')
    parser.add_argument('--public-host', default=None,
        help='hostname or IP teammates use; also accepted in Host/Origin checks')
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--refresh-cache', action='store_true',
        help='recalculate all recorded development cases and exit')
    parser.add_argument('--refresh-experiments', action='store_true',
        help='also run saved experiment settings against refreshed baselines')
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1,
        help='parallel case refresh workers')
    parser.add_argument('--timeout', type=int, default=240, help='estimator timeout per cached case in seconds')
    args = parser.parse_args()
    if args.review_only and (args.refresh_cache or args.host not in ('localhost', '127.0.0.1') or args.public_host):
        parser.error('--review-only runs locally without cache refresh')
    if args.refresh_cache:
        if args.timeout < 10:
            parser.error('--timeout must be at least 10 seconds')
        return refresh_cache(args.timeout, args.workers, args.refresh_experiments)
    if args.refresh_experiments:
        parser.error('--refresh-experiments requires --refresh-cache')
    global PUBLIC_HOST
    PUBLIC_HOST = args.public_host
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    display = args.public_host or args.host
    url = f'http://{display}:{server.server_port}'
    if args.review_only:
        url += '/review'
    print(f'DelTriC Lab → {url}\nSaved work → {DATA}', flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        POOL.shutdown(wait=False, cancel_futures=True)


if __name__ == '__main__':
    raise SystemExit(main())
