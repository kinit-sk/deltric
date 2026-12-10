"""Reassignment evidence from the production queue; no clustering-code edits."""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'deltric_minimal' / 'studies'))
import reassignment_diagnostics as diag
from reassignment_diagnostics_app import alternative_path
from utils_component_growth import _assign_anomalies_cost_gate as gate
from utils_component_growth import _assign_anomalies_evolved as evolved_gate


def replay(data, settings):
    """Record queue pops and over-budget attempts at actual production branches.

    An event's `at` is the number of accepted claims BEFORE this attempt.
    The GUI uses that clock to distinguish future evidence from visible evidence.
    Evolved runs add phase-1 proposals later un-claimed by the member-likeness
    check (`rejected` events, clocked at the end of the proposal phase).
    """
    stage = settings.get('stage', 'evolved')
    fn = evolved_gate if stage == 'evolved' else gate
    source, start = inspect.getsourcelines(fn)
    locations = {}
    if stage == 'evolved':
        needles = [('pop', 'if out[node] != -1 or mh > hop_cap:'),
                   ('accept', 'out[node] = c'),
                   ('seed', 'if r ** exp <= effective_reach and r <= hop_cap:'),
                   ('expand', 'if nc <= effective_reach and nmh <= hop_cap:'),
                   ('reject', 'out[pts[bad]] = -1')]
    else:
        needles = [('pop', 'if owner[node] != -1:'),
                   ('seed', 'if cost <= reach:'),
                   ('expand', 'if candidate <= reach:')]
    for key, needle in needles:
        locations[key] = start + next(i for i, line in enumerate(source) if needle in line)
    events, claims, proposals = [], [], []
    checks = {}
    observed_core = None
    edges = data['edges']

    def parent_of(edge, node):
        u, v = map(int, edges[edge])
        return v if u == node else u

    def trace(frame, event, arg):
        nonlocal observed_core
        if event != 'line':
            return trace
        z = frame.f_locals
        line = frame.f_lineno
        if stage == 'evolved':
            if observed_core is None and 'core' in z:
                observed_core = z['core']
            if line == locations['accept']:
                node, cluster, edge = int(z['node']), int(z['c']), int(z['e'])
                parent = parent_of(edge, node)
                proposals.append((node, cluster, float(z['dist']), edge, parent))
                events.append(dict(node=node, cluster=cluster, parent=parent, edge=edge,
                    cost=float(z['dist']), owner=-1, status='proposed', at=len(proposals) - 1))
            elif line == locations['pop']:
                node, cluster, edge = int(z['node']), int(z['c']), int(z['e'])
                owner = int(z['out'][node])
                if owner != -1:
                    events.append(dict(node=node, cluster=cluster, parent=parent_of(edge, node),
                        edge=edge, cost=float(z['dist']), owner=owner,
                        status='owned', at=len(proposals)))
            elif line in (locations['seed'], locations['expand']):
                seed = line == locations['seed']
                cluster = int(z['c'])
                node = int(z['nb'])
                edge = int(z['e'] if seed else z['ne'])
                parent = parent_of(edge, node)
                cost = float(z['r'] ** z['exp'] if seed else z['nc'])
                if cost > float(z['effective_reach']):
                    events.append(dict(node=node, cluster=cluster, parent=parent, edge=edge,
                        cost=cost, owner=int(z['out'][node]), status='budget', at=len(proposals)))
                elif float(z['r'] if seed else z['nmh']) > float(z['hop_cap']):
                    events.append(dict(node=node, cluster=cluster, parent=parent, edge=edge,
                        cost=cost, owner=int(z['out'][node]), status='hopcap', at=len(proposals)))
            elif line == locations['reject']:
                pts, bad = z['pts'], z['bad']
                by_node = {int(p[0]): p for p in proposals}
                for i in np.flatnonzero(bad):
                    node = int(pts[i])
                    ratio, radius = float(z['ratio'][i]), float(z['dc'][i])
                    reasons = []
                    if not np.isfinite(ratio):
                        reasons.append('Non-finite spacing ratio')
                    if ratio > z['thr'] and not z['rescue'][i]:
                        reasons.append('Spacing above the upper fence')
                    if ratio < z['lo_ratio']:
                        reasons.append('Spacing below the lower fence')
                    if radius > z['rad_hi']:
                        reasons.append('Outside the outer centroid radius')
                    if radius < z['lo_rad']:
                        reasons.append('Inside the inner centroid radius')
                    if z['veto'][z['a'] + i]:
                        reasons.append('Closer rival cluster')
                    if z['weak'][i]:
                        reasons.append('Weak member support')
                    checks[node] = dict(reasons=reasons, ratio=ratio, spacing_min=z['lo_ratio'],
                        spacing_max=z['thr'], radius=radius, radius_min=z['lo_rad'],
                        radius_max=z['rad_hi'], own_votes=int(z['sup_own'][i]),
                        rival_votes=int(z['sup_rival'][i]))
                    p = by_node[node]
                    events.append(dict(node=node, cluster=int(p[1]), parent=int(p[4]),
                        edge=int(p[3]), cost=float(p[2]), owner=-1, status='rejected',
                        at=len(proposals)))
            return trace
        at = int(z.get('diagnostics', {}).get('n_claims', 0))
        if line == locations['pop']:
            node, cluster, edge = int(z['node']), int(z['cluster']), int(z['edge_index'])
            parent = parent_of(edge, node)
            owner = int(z['owner'][node])
            status = 'accepted' if owner == -1 else 'owned'
            events.append(dict(node=node, cluster=cluster, parent=parent, edge=edge,
                               cost=float(z['distance']), owner=owner, status=status, at=at))
            if owner == -1:
                claims.append((node, cluster, float(z['distance']), edge, parent))
        elif line in (locations['seed'], locations['expand']):
            seed = line == locations['seed']
            cost = float(z['cost'] if seed else z['candidate'])
            if cost > settings['reach']:
                node, parent = int(z['neighbour']), int(z['node'])
                events.append(dict(node=node, cluster=int(z['cluster']), parent=parent,
                    edge=int(z['edge_index'] if seed else z['next_edge_index']), cost=cost,
                    owner=int(z['owner'][node]), status='budget', at=at))
        return trace

    previous = sys.gettrace()
    try:
        sys.settrace(lambda f, e, a: trace if f.f_code is fn.__code__ else None)
        if stage == 'evolved':
            final, info = fn(data['base'], edges, data['lengths'], data['X'], data['xy'],
                penalty_power=settings['penalty'], reach=settings['reach'],
                density_power=settings['density'], density_k=settings.get('density_k', 15))
        else:
            final, info = fn(data['base'], edges, data['lengths'], len(data['base']),
                settings['penalty'], settings['reach'], core_distance=data['core'],
                density_power=settings['density'], density_clip=settings.get('density_clip', False))
    finally:
        sys.settrace(previous)
    if stage == 'evolved':
        proposals = np.asarray(proposals, float).reshape(-1, 5)
        assert len(proposals) == info['n_proposed']
        keep = final[proposals[:, 0].astype(int)] >= 0
        claims = proposals[keep]
        rejected = proposals[~keep]
        assert len(claims) == info['n_claims']
        assert sum(e['status'] == 'rejected' for e in events) == len(rejected)
    else:
        claims = np.asarray(claims, float).reshape(-1, 5)
        rejected = np.empty((0, 5))
        assert len(claims) == info['n_claims']
    labels = data['base'].copy()
    for node, cluster, *_ in claims:
        assert labels[int(node)] == -1
        labels[int(node)] = int(cluster)
    assert np.array_equal(labels, final)
    assert np.array_equal(final[data['base'] >= 0], data['base'][data['base'] >= 0])
    context = None
    if stage == 'evolved':
        import utils_component_growth as ucg
        faithful = info['faithful_projection']
        context = dict(effective_reach=info['effective_reach'], seed_relaxation=info['seed_relaxation'],
                       faithful=faithful, hop_cap=float('inf') if faithful else ucg._EVOLVED_MAX_HOP_MULT,
                       checked=bool(len(proposals) and not faithful))
    return {**data, 'final': final, 'claims': claims, 'rejected': rejected,
            'core': data['core'] if observed_core is None else observed_core,
            'timeline': diag.timeline(data['y'], data['base'], claims), '_events': events,
            '_context': context, '_checks': checks}


def references(data):
    base, edges, lengths, core = (data[k] for k in ('base', 'edges', 'lengths', 'core'))
    result = {}
    for c in np.unique(base[base >= 0]):
        internal = (base[edges[:, 0]] == c) & (base[edges[:, 1]] == c)
        mask = base == c
        result[int(c)] = dict(size=int(mask.sum()), anomalies=int((mask & (data['y'] < 0)).sum()),
            mean_edge=max(float(lengths[internal].mean() if internal.any() else
                                np.median(lengths) if len(lengths) else 1), 1e-12),
            core_reference=max(float(np.median(core[mask])), 1e-12))
    return result


def path_to(data, node, *, include_rejected=False):
    claims = data['claims']
    if include_rejected and len(data.get('rejected', [])):
        claims = np.concatenate((claims, data['rejected']))
    parents = {int(c[0]): int(c[4]) for c in claims}
    path, seen = [node], {node}
    while path[-1] in parents:
        parent = parents[path[-1]]
        if parent in seen:
            raise ValueError('Cycle in winning trace')
        path.append(parent)
        seen.add(parent)
    return path[::-1]


def point_evidence(data, meta, node, count, candidate=None):
    if not 0 <= node < len(data['base']):
        raise ValueError('Point ID out of range')
    count = max(0, min(count, len(data['claims'])))
    settings = meta['settings']
    evolved = settings.get('stage', 'evolved') == 'evolved'
    context = data['_context']
    refs = references(data)
    by_node = {int(c[0]): (i + 1, c) for i, c in enumerate(data['claims'])}
    selected = by_node.get(node)
    rejected = {int(r[0]): r for r in data['rejected']}
    path = path_to(data, node, include_rejected=True)
    terminal_visible = count >= len(data['claims'])
    hops = []
    for target in path[1:]:
        number, claim = by_node[target] if target in by_node else (None, rejected[target])
        cluster, edge, parent = int(claim[1]), int(claim[3]), int(claim[4])
        ref = refs[cluster]
        rho = float(data['core'][target]) / ref['core_reference']
        effective_rho = max(1, rho) if not evolved and settings.get('density_clip') else rho
        ratio = float(data['lengths'][edge]) / ref['mean_edge']
        hop_cost = (ratio * effective_rho ** settings['density']) ** (1 + settings['penalty'])
        hops.append(dict(parent=parent, node=target, edge=edge, cluster=cluster, claim=number,
            length=float(data['lengths'][edge]), mean_edge=ref['mean_edge'], edge_ratio=ratio,
            core=float(data['core'][target]), core_reference=ref['core_reference'], density_ratio=rho,
            hop_cost=hop_cost, cumulative=float(claim[2]), rejected=number is None,
            visible=terminal_visible if number is None else number <= count))
    events = []
    for e in data['_events']:
        if e['node'] != node:
            continue
        if evolved:
            visible = count >= len(data['claims'])
        else:
            visible = e['at'] < count if e['status'] == 'accepted' else e['at'] <= count
        events.append({**e, 'visible': visible})
    events.sort(key=lambda e: (e['at'], e['cost'], e['cluster']))
    base, truth, final = int(data['base'][node]), int(data['y'][node]), int(data['final'][node])
    visible = int(selected[1][1]) if selected and selected[0] <= count else base
    if base >= 0:
        explanation = 'Already assigned before reassignment. The reassignment stage cannot change this point.'
    elif selected and selected[0] <= count:
        explanation = f"Claim {selected[0]} assigned this point to cluster {final}. " + (
            'A true anomaly was absorbed.' if truth < 0 else
            'A true normal was assigned; check its destination cluster against ground truth.')
        sources = data['y'][(data['base'] == final) & (data['y'] >= 0)]
        if truth >= 0 and len(sources):
            values, counts = np.unique(sources, return_counts=True)
            majority = int(values[counts.argmax()])
            explanation += (f" Most of cluster {final}'s fixed normal sources have truth {majority}"
                            + (', matching this point.' if majority == truth else f', not {truth}.'))
    elif selected:
        explanation = f"Still unassigned at this frame. It will be claimed at claim {selected[0]} by cluster {final}."
    elif node in rejected:
        r = rejected[node]
        explanation = (f"Proposed for cluster {int(r[1])} at cumulative cost {float(r[2]):.4g}. "
                       "The member-likeness check kept it unassigned.")
    elif any(e['status'] == 'budget' for e in events):
        explanation = 'Remained unassigned. Recorded incoming attempts exceeded the reach budget.'
    elif any(e['status'] == 'hopcap' for e in events):
        explanation = 'Remained unassigned. Incoming attempts exceeded the single-hop cap on this distorting projection.'
    else:
        explanation = 'Remained unassigned. No proposal reached it in the production queue.'
    neighbors = []
    for i in np.flatnonzero((data['edges'] == node).any(axis=1)):
        u, v = map(int, data['edges'][i])
        other = v if u == node else u
        entry = by_node.get(other)
        neighbors.append(dict(node=other, edge=int(i), length=float(data['lengths'][i]),
            base=int(data['base'][other]), final=int(data['final'][other]),
            visible=int(entry[1][1]) if entry and entry[0] <= count else int(data['base'][other])))
    route = None
    if candidate is not None:
        if candidate not in refs:
            raise ValueError('Unknown source cluster')
        if settings.get('density_clip'):
            route = dict(cluster=candidate, path=[], reason='Optimistic route comparison is available with density floor off. Actual proposals above use the active floor setting.')
        elif evolved:
            route = dict(cluster=candidate, path=[], reason='Optimistic route comparison is only available for the plain cost-gate stage. Evolved proposals above use the dimension-adjusted budget, hop cap, and member-likeness check.')
        elif base >= 0:
            route = dict(cluster=candidate, path=[], reason='Already assigned points are fixed sources/barriers; they cannot be reassigned.')
        else:
            cost, nodes, blockers, avg, ref = alternative_path(data, node, candidate, settings)
            route = dict(cluster=candidate, cost=cost, path=nodes, blockers=blockers,
                mean_edge=avg, core_reference=ref, within_budget=bool(cost <= settings['reach']),
                reason='Hypothetical independent route; ignores ownership competition. A cheap route does not prove this cluster should win.')
    names = meta.get('feature_names', [])
    features = [dict(name=names[i] if i < len(names) else f'Feature {i}', value=float(value))
                for i, value in enumerate(data['X'][node])]
    return dict(node=node, truth=truth, base=base, final=final, visible=visible,
        claim=selected[0] if selected else None, core=float(data['core'][node]),
        explanation=explanation, path=path, hops=hops, proposals=events, neighbors=neighbors,
        source=refs.get(final), features=features, route=route,
        rejected=node in rejected, check=data['_checks'].get(node), context=context,
        visible_path=path[:next((i + 1 for i, hop in enumerate(hops) if not hop['visible']), len(path))])


def serialize_case(data, meta, recorded):
    names = meta.get('feature_names', [])
    projections = {'graph': data['xy'], 'pca': data['pca']}
    for label in ('ra / dec', 'pmra / pmdec', 'parallax / pmra'):
        if label in data:
            projections[label] = data[label]
    recorded_meta = {**meta, 'run_id': 'default', 'name': 'Recorded default',
                     'after': diag.scores(data['y'], recorded['final'])}
    # Experiments carry active settings; retain recorded settings explicitly.
    if '_recorded_meta' in data:
        recorded_meta = data['_recorded_meta']
    attempt_flags = np.zeros(len(data['y']), dtype=np.uint8)
    for event in data['_events']:
        if event['status'] == 'budget':
            attempt_flags[event['node']] |= 1
        if event['status'] == 'hopcap':
            attempt_flags[event['node']] |= 2
    return dict(meta=meta, recorded_meta=recorded_meta, projections=projections, y=data['y'], base=data['base'],
        final=data['final'], recorded_final=recorded['final'], recorded_claims=recorded['claims'], core=data['core'],
        edges=data['edges'], lengths=data['lengths'], claims=data['claims'],
        rejected=data['rejected'], timeline=data['timeline'], context=data['_context'],
        attempt_flags=attempt_flags, rejection_checks=data['_checks'],
        stage_labels=data.get('stage_labels', []), stage_names=data.get('stage_names', []),
        stage_scores=[diag.scores(data['y'], labels) for labels in data.get('stage_labels', [])],
        clusters=references(data), feature_names=names,
        event_summary={s: sum(e['status'] == s for e in data['_events'])
                       for s in ('accepted', 'proposed', 'owned', 'budget', 'hopcap', 'rejected')})
