"""Causal frontier tracks for separate continuity metrics, never exact labels."""
from collections import Counter


def _regions(audit, source):
    b = audit['boundary']
    if any(b[k] != source[k] for k in ('episode_id', 'step', 'revision', 'snapshot_id')):
        raise ValueError('frontier source is not bound to this boundary')
    geometry = source.get('map_geometry')
    if not geometry:
        return {}
    patches = {p['patch_id']: p for p in source['frontier_patches']}
    result = {}
    for i, c in enumerate(audit['contexts']):
        if not c['matchable'] or c['skill'] != 'ASSIGN_FRONTIER':
            continue
        p = patches.get(c['target_id'])
        if not p or not p.get('lineage_id') or not p.get('cells_xy'):
            continue
        scope = (tuple(geometry), p['floor'], c['task_id'], c['predicate_id'])
        identity = (p['lineage_id'], p['revision_born'])
        result[i] = (scope, identity, frozenset(map(tuple, p['cells_xy'])))
    return result


def track_links(audits, sources):
    """Link adjacent rows. Never bridge a disappearance, split, merge or generation change.

    Only one-to-one overlaps with the same delivered lineage can extend a
    frontier. Semantic targets always require the original complete key.
    """
    if not audits or len(audits) != len(sources):
        raise ValueError('misaligned tracking inputs')
    regions = [_regions(a,s) for a,s in zip(audits,sources)]
    links = []
    for t, (a,b) in enumerate(zip(audits, audits[1:])):
        if (a['boundary']['episode_id'] != b['boundary']['episode_id']
                or a['boundary']['step'] + 1 != b['boundary']['step']
                or a['robot_ids'] != b['robot_ids']):
            raise ValueError('nonconsecutive tracking inputs')
        dest = {c['key']:j for j,c in enumerate(b['contexts']) if c['matchable']}
        link = {i:dest[c['key']] for i,c in enumerate(a['contexts'])
                if c['matchable'] and c['key'] in dest}
        used = set(link.values())
        left, right = regions[t:t+2]
        edges = [(i,j) for i,(scope,_,cells) in left.items()
                 for j,(other,_,target) in right.items()
                 if scope == other and not cells.isdisjoint(target)]
        outgoing = Counter(i for i,j in edges)
        incoming = Counter(j for i,j in edges)
        for i,j in edges:
            if i in link or j in used or outgoing[i] != 1 or incoming[j] != 1:
                continue
            _, identity, x = left[i]
            _, other, y = right[j]
            if identity == other and 2 * len(x & y) >= max(len(x), len(y)):
                link[i] = j
        links.append(link)
    return links


def tracked_rows(links, t, horizon):
    if t < 0 or horizon < 1 or t + horizon > len(links):
        raise ValueError('invalid tracking window')
    aligned = dict(links[t])
    for step in links[t+1:t+horizon]:
        aligned = {i:step[j] for i,j in aligned.items() if j in step}
    return aligned
