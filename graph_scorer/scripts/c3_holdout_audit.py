"""Shared primitives for the C3 holdout audit."""
from __future__ import annotations

import hashlib
import json
import zipfile
import numpy as np

_STORAGE_FIELDS = frozenset(('stepid', 'teacher_mask', 'consec'))
# Pinned GraphEncoder/Decoder entry_space are empty; RSSM.entry_space declares
# exactly these two learner-updated caches (Dreamer rssm.py:40).
_MUTABLE_CACHE_FIELDS = frozenset(('dyn/deter', 'dyn/stoch'))
REPLAY_FIELD_CONTRACT = 'c3_replay_evidence_fields_v2'


def normalized_trajectory_fingerprint(arrays):
    """Hash logical trajectory arrays independently of NPZ container encoding."""
    normalized = {}
    for name, value in arrays.items():
        name = name.removeprefix('obs__').removeprefix('extra__')
        if name in _STORAGE_FIELDS or name in _MUTABLE_CACHE_FIELDS:
            continue
        if name in normalized:
            raise ValueError(f'duplicate logical field: {name}')
        value = np.asarray(value)
        if value.dtype.hasobject or value.ndim == 0:
            raise ValueError(f'invalid trajectory field: {name}')
        normalized[name] = value
    if not {'plan', 'is_first', 'is_last'}.issubset(normalized):
        raise ValueError('trajectory must contain actions and episode boundaries')
    if not ({'candidates', 'candidatevalid'} <= normalized.keys()
            or {'candidate_semantics', 'candidate_valid'} <= normalized.keys()):
        raise ValueError('physical candidate action identity evidence missing')
    if len({len(value) for value in normalized.values()}) != 1:
        raise ValueError('trajectory field lengths differ')
    first = np.asarray(normalized['is_first'], dtype=bool).reshape(-1)
    last = np.asarray(normalized['is_last'], dtype=bool).reshape(-1)
    if (not len(first) or len(first) != len(normalized['plan']) or len(last) != len(first)
            or not first[0] or first[1:].any() or last[:-1].any()):
        raise ValueError('trajectory must have one complete episode boundary')
    digest = hashlib.sha256(b'c3_trajectory_v3\0')
    for name, value in sorted(normalized.items()):
        header = json.dumps([name, value.dtype.str, list(value.shape)],
                            separators=(',', ':'), ensure_ascii=False).encode()
        digest.update(len(header).to_bytes(8, 'big'))
        digest.update(header)
        if name == 'plan':
            value = value.copy()
            value[-1] = 0
        digest.update(np.ascontiguousarray(value).tobytes())
    return 'c3_trajectory_v3:' + digest.hexdigest()


def _array_shape(archive, name):
    """Read only an NPY header, including for large mutable RSSM caches."""
    with archive.open(name + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError('unsupported Replay NPY version')
    if dtype.hasobject:
        raise ValueError('object Replay arrays are unsupported')
    return shape


def replay_contains_trajectories(root, trajectories, *, terminal_successors=(), inspect_chunk=None):
    """Match a batch using one streaming scan of each linked Replay root.

    Retain only frozen row digests, one chunk's immutable arrays, and one bounded
    row window per schema. Nothing persists across audits. The final action is
    not executed, so its value is excluded only from each needle's last row.
    """
    from collections import deque
    from pathlib import Path

    def row_digest(values, fields, index, *, include_action=True):
        digest = hashlib.sha256()
        for name in fields:
            if name == 'plan' and not include_action:
                continue
            row = np.asarray(values[name][index])
            header = json.dumps([name, row.dtype.str, list(row.shape)],
                                separators=(',', ':')).encode()
            digest.update(len(header).to_bytes(8, 'big'))
            digest.update(header)
            digest.update(row.tobytes())
        return digest.digest()

    groups, matched = {}, []
    for arrays in trajectories:
        expected = {}
        for key in arrays:
            name = key.removeprefix('obs__').removeprefix('extra__')
            if name in _STORAGE_FIELDS or name in _MUTABLE_CACHE_FIELDS:
                continue
            if name in expected:
                raise ValueError('duplicate logical field')
            expected[name] = np.asarray(arrays[key])
        normalized_trajectory_fingerprint(expected)
        fields = tuple(sorted(expected))
        schema = tuple((k, expected[k].dtype.str, expected[k].shape[1:]) for k in fields)
        group = groups.setdefault(schema, dict(fields=fields, last={}, width=0))
        length = len(expected['plan'])
        prefix = tuple(row_digest(expected, fields, i) for i in range(length - 1))
        last = row_digest(expected, fields, length - 1, include_action=False)
        group['last'].setdefault(last, []).append((len(matched), prefix))
        group['width'] = max(group['width'], length)
        matched.append(False)
    # Do not keep the final raw frozen episode alive throughout the Replay scan.
    del trajectories
    if not matched:
        raise ValueError('at least one frozen trajectory is required')
    del arrays, expected

    root = Path(root)
    files = sorted(root.rglob('*.npz')) if root.is_dir() else [root]
    if not files:
        raise ValueError('empty replay root')
    chunks, successors = {}, {}
    for path in files:
        try:
            _, uid, successor, count = path.stem.rsplit('-', 3)
            count = int(count)
        except ValueError as exc:
            raise ValueError(f'invalid replay chunk name: {path}') from exc
        if uid in chunks or count <= 0:
            raise ValueError('duplicate or empty replay chunk')
        chunks[uid] = (path, count)
        successors[uid] = successor
    incoming = set()
    for successor in successors.values():
        if successor in chunks:
            if successor in incoming:
                raise ValueError('multiple replay chunk predecessors')
            incoming.add(successor)
        elif successor.strip('0') and successor not in terminal_successors:
            raise ValueError('missing replay successor')
    visited = set()
    for first in sorted(set(chunks) - incoming):
        windows = {schema: deque(maxlen=group['width']) for schema, group in groups.items()}
        uid = first
        while uid in chunks:
            if uid in visited:
                raise ValueError('cyclic replay chunks')
            visited.add(uid)
            path, count = chunks[uid]
            try:
                with np.load(path, allow_pickle=False) as archive:
                    if len(archive.files) != len(set(archive.files)):
                        raise ValueError('duplicate Replay array')
                    for name in archive.files:
                        shape = _array_shape(archive.zip, name)
                        if not shape or shape[0] != count:
                            raise ValueError('invalid replay array length')
                    # Cache contents are mutable and excluded by the field contract.
                    values = {name: archive[name] for name in archive.files
                              if name not in _MUTABLE_CACHE_FIELDS}
                    if 'nsr_entity_feasibility' in values:
                        from c3_nsr_replay import validate_target_fields
                        validate_target_fields(values)
                    if inspect_chunk is not None:
                        inspect_chunk(path, values)
                    for schema, group in groups.items():
                        fields, window = group['fields'], windows[schema]
                        if not set(fields) <= values.keys():
                            raise ValueError('replay lacks comparable observation fields')
                        for i in range(count):
                            window.append(row_digest(values, fields, i))
                            last = row_digest(values, fields, i, include_action=False)
                            for index, prefix in group['last'].get(last, ()):
                                if len(window) >= len(prefix) + 1:
                                    prior = tuple(window)[:-1]
                                    if (not prefix or prior[-len(prefix):] == prefix):
                                        matched[index] = True
                    del values
            except (OSError, KeyError, TypeError, zipfile.BadZipFile) as exc:
                raise ValueError(f'invalid replay chunk: {path}') from exc
            uid = successors[uid]
    if len(visited) != len(chunks):
        raise ValueError('cyclic replay chunks')
    return matched


def replay_contains_trajectory(root, arrays, *, terminal_successors=()):
    return replay_contains_trajectories(root, [arrays],
                                       terminal_successors=terminal_successors)[0]


def _json(path):
    from pathlib import Path
    path = Path(path)
    try:
        if path.stat().st_size > 16 * 1024 * 1024:
            raise ValueError('JSON evidence exceeds size limit')
        value = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f'invalid JSON evidence: {path}') from exc
    if not isinstance(value, dict):
        raise ValueError(f'JSON evidence must be an object: {path}')
    return value


def _file_hash(path):
    from pathlib import Path
    digest = hashlib.sha256()
    try:
        with Path(path).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
    except OSError as exc:
        raise ValueError(f'missing evidence file: {path}') from exc
    return digest.hexdigest()



def _glb_geometry_hash(path):
    """Identify mesh geometry independently of GLB materials and textures."""
    import struct
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError('invalid GLB scene asset')
    magic, version, length = struct.unpack_from('<4sII', data)
    if magic != b'glTF' or version != 2 or length != len(data):
        raise ValueError('unsupported GLB scene asset')
    offset, document, binary = 12, None, None
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError('truncated GLB chunk')
        size, kind = struct.unpack_from('<II', data, offset)
        offset += 8
        if offset + size > len(data):
            raise ValueError('truncated GLB chunk')
        chunk = data[offset:offset + size]
        offset += size
        if kind == 0x4E4F534A:
            if document is not None:
                raise ValueError('duplicate GLB JSON chunk')
            document = json.loads(chunk)
        elif kind == 0x004E4942:
            if binary is not None:
                raise ValueError('duplicate GLB binary chunk')
            binary = chunk
    if not isinstance(document, dict) or binary is None:
        raise ValueError('missing GLB geometry data')
    buffers = document.get('buffers', [])
    if len(buffers) != 1 or buffers[0].get('uri'):
        raise ValueError('external GLB buffers are unsupported')
    accessors = document.get('accessors', [])
    views = document.get('bufferViews', [])
    widths = {'SCALAR':1, 'VEC2':2, 'VEC3':3, 'VEC4':4,
              'MAT2':4, 'MAT3':9, 'MAT4':16}
    sizes = {5120:1, 5121:1, 5122:2, 5123:2, 5125:4, 5126:4}

    def accessor_hash(index):
        try:
            accessor = accessors[index]
            if 'sparse' in accessor or accessor.get('extensions'):
                raise ValueError('sparse or extended GLB geometry unsupported')
            view = views[accessor['bufferView']]
            if view.get('extensions'):
                raise ValueError('compressed GLB geometry unsupported')
            if view.get('buffer', 0) != 0:
                raise ValueError('external GLB geometry unsupported')
            width = sizes[accessor['componentType']] * widths[accessor['type']]
            count = int(accessor['count'])
            stride = int(view.get('byteStride', width))
            start = int(view.get('byteOffset', 0)) + int(accessor.get('byteOffset', 0))
            end = start + (count - 1) * stride + width
            view_end = int(view.get('byteOffset', 0)) + int(view['byteLength'])
            if count <= 0 or stride < width or start < 0 or end > min(view_end, len(binary)):
                raise ValueError('invalid GLB geometry bounds')
            digest = hashlib.sha256()
            digest.update(json.dumps([accessor['componentType'], accessor['type'], count],
                                     separators=(',', ':')).encode())
            for at in range(start, end, stride):
                digest.update(binary[at:at + width])
            return digest.hexdigest()
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError('invalid GLB accessor') from exc

    primitives = []
    for mesh in document.get('meshes', []):
        for primitive in mesh.get('primitives', []):
            if primitive.get('extensions') or 'POSITION' not in primitive.get('attributes', {}):
                raise ValueError('unsupported GLB mesh geometry')
            position = accessor_hash(primitive['attributes']['POSITION'])
            indices = accessor_hash(primitive['indices']) if 'indices' in primitive else None
            primitives.append((position, indices, primitive.get('mode', 4)))
    if not primitives:
        raise ValueError('GLB contains no auditable mesh geometry')
    return hashlib.sha256(json.dumps(sorted(primitives, key=str),
                        separators=(',', ':')).encode()).hexdigest()


def _geometry_hash(path):
    if path.suffix.lower() == '.glb':
        return _glb_geometry_hash(path)
    if path.suffix.lower() == '.obj':
        digest = hashlib.sha256(b'c3_obj_geometry_v1\0')
        vertices = faces = 0
        try:
            with path.open() as stream:
                for line in stream:
                    fields = line.split()
                    if not fields or fields[0] not in ('v', 'f'):
                        continue
                    if fields[0] == 'v':
                        if len(fields) < 4:
                            raise ValueError('invalid OBJ vertex')
                        values = ['v'] + [float(v).hex() for v in fields[1:4]]
                        vertices += 1
                    else:
                        if len(fields) < 4:
                            raise ValueError('invalid OBJ face')
                        values = ['f'] + [str(int(v.split('/')[0])) for v in fields[1:]]
                        faces += 1
                    digest.update((' '.join(values) + '\n').encode())
        except (OSError, UnicodeError, ValueError) as exc:
            raise ValueError('invalid OBJ geometry') from exc
        if not vertices or not faces:
            raise ValueError('OBJ geometry is empty')
        return digest.hexdigest()
    raise ValueError(f'unsupported geometry asset: {path}')


def _scene_instance_identity(row, scene):
    import glob
    import xml.etree.ElementTree as ET
    from pathlib import Path
    dataset_value = row.get('scene_dataset_config')
    if not dataset_value:
        raise ValueError('scene instance lacks dataset config')
    dataset_path = Path(dataset_value).resolve()
    dataset = _json(dataset_path)
    doc = _json(scene)
    dependencies = {str(scene): _file_hash(scene),
                    str(dataset_path): _file_hash(dataset_path)}

    def resolve_template(section, template, suffix, extension):
        if not isinstance(template, str) or not template:
            raise ValueError('scene template name missing')
        name = Path(template).name
        paths = dataset.get(section, {}).get('paths', {}).get(extension)
        if not isinstance(paths, list) or not paths:
            raise ValueError(f'dataset {section} template paths missing')
        found = set()
        for pattern in paths:
            if not isinstance(pattern, str):
                raise ValueError('invalid dataset template path')
            for candidate in glob.glob(str(dataset_path.parent / pattern)):
                path = Path(candidate).resolve()
                if path.is_dir():
                    found.update(p.resolve() for p in path.glob(name + suffix) if p.is_file())
                elif path.is_file() and path.name == name + suffix:
                    found.add(path)
        if not found:
            raise ValueError(f'unresolved {section} template: {template}')
        hashes = {_file_hash(path) for path in found}
        if len(hashes) != 1:
            raise ValueError(f'ambiguous {section} template: {template}')
        result = sorted(found)[0]
        dependencies[str(result)] = _file_hash(result)
        return result

    def config_assets(path):
        config = _json(path)
        for key in ('render_asset', 'collision_asset'):
            value = config.get(key)
            if value:
                asset = (path.parent / str(value)).resolve()
                if not asset.is_file():
                    raise ValueError(f'missing {key}: {asset}')
                dependencies[str(asset)] = _file_hash(asset)
        return config

    stage = doc.get('stage_instance')
    if not isinstance(stage, dict):
        raise ValueError('scene stage instance missing')
    stage_path = resolve_template('stages', stage.get('template_name'), '.stage_config.json', '.json')
    stage_config = config_assets(stage_path)
    render = stage_config.get('render_asset')
    if not render:
        raise ValueError('stage render geometry missing')
    stage_asset = (stage_path.parent / str(render)).resolve()
    geometry = _geometry_hash(stage_asset)
    for item in doc.get('object_instances', []):
        if not isinstance(item, dict):
            raise ValueError('invalid scene object')
        path = resolve_template('objects', item.get('template_name'), '.object_config.json', '.json')
        config_assets(path)
    for item in doc.get('articulated_object_instances', []):
        if not isinstance(item, dict):
            raise ValueError('invalid articulated scene object')
        path = resolve_template('articulated_objects', item.get('template_name'), '.urdf', '.urdf')
        try:
            xml = ET.parse(path)
        except (ET.ParseError, OSError) as exc:
            raise ValueError('invalid articulated object URDF') from exc
        for mesh in xml.findall('.//mesh'):
            name = mesh.get('filename')
            if not name or '://' in name:
                raise ValueError('unsupported articulated mesh reference')
            asset = (path.parent / name).resolve()
            dependencies[str(asset)] = _file_hash(asset)
    return geometry, dependencies


def _scene_identity(row):
    from pathlib import Path
    if not isinstance(row, dict) or not row.get('scene_id') or not row.get('scene'):
        raise ValueError('scene evidence requires scene_id and scene asset')
    scene = Path(row['scene']).resolve()
    name = str(row['scene_id'])
    if name.endswith('.habitat_geometry_only'):
        name = name[:-len('.habitat_geometry_only')]
    if scene.name.endswith('.scene_instance.json'):
        geometry, dependencies = _scene_instance_identity(row, scene)
    else:
        geometry = _geometry_hash(scene)
        dependencies = {str(scene): _file_hash(scene)}
    return name, str(scene), geometry, dependencies

def _effective_pool(spec):
    if spec.get('qualification') == 'contract_test_only':
        raise ValueError('contract-test fixture cannot establish physical independence')
    from train_c3_dreamerv3_official import _scene_pool
    pool = _scene_pool(spec)
    if not pool:
        raise ValueError('effective scene pool is missing')
    return pool



def _task_identity(row):
    """Normalize using frozen TaskIR schema and production value-object defaults.

    References are represented as typed graph edges, so renaming any subtask
    cannot make its support or precedence relationships appear novel.
    """
    import re
    from pathlib import Path
    from graph_scorer.c3.task_ir.types import MissionSubtask, SemanticGoal

    task = row.get('taskir')
    schema = _json(Path(__file__).resolve().parents[1] / 'config/c3/taskir_v3.schema.json')

    def validate(value, spec):
        kinds = spec.get('type')
        if kinds is not None:
            kinds = kinds if isinstance(kinds, list) else [kinds]
            checks = {'object': lambda x: isinstance(x, dict),
                      'array': lambda x: isinstance(x, list),
                      'string': lambda x: isinstance(x, str),
                      'integer': lambda x: isinstance(x, int) and not isinstance(x, bool),
                      'boolean': lambda x: isinstance(x, bool),
                      'null': lambda x: x is None}
            if any(kind not in checks for kind in kinds):
                raise ValueError('unsupported TaskIR schema type')
            if not any(checks[kind](value) for kind in kinds):
                raise ValueError('invalid TaskIR schema type')
        if 'const' in spec and value != spec['const']:
            raise ValueError('invalid TaskIR schema constant')
        if 'enum' in spec and value not in spec['enum']:
            raise ValueError('invalid TaskIR schema value')
        if isinstance(value, dict):
            props = spec.get('properties', {})
            if any(key not in value for key in spec.get('required', [])):
                raise ValueError('missing TaskIR field')
            if spec.get('additionalProperties') is False and any(key not in props for key in value):
                raise ValueError('unknown TaskIR field')
            for key, item in value.items():
                if key in props:
                    validate(item, props[key])
        elif isinstance(value, list):
            if len(value) < spec.get('minItems', 0) or len(value) > spec.get('maxItems', float('inf')):
                raise ValueError('invalid TaskIR list length')
            if 'items' in spec:
                for item in value:
                    validate(item, spec['items'])
        elif isinstance(value, str):
            if len(value) < spec.get('minLength', 0) or len(value) > spec.get('maxLength', float('inf')):
                raise ValueError('invalid TaskIR string length')
            if 'pattern' in spec and not re.search(spec['pattern'], value):
                raise ValueError('invalid TaskIR string')
        elif isinstance(value, int) and not isinstance(value, bool):
            if value < spec.get('minimum', value) or value > spec.get('maximum', value):
                raise ValueError('invalid TaskIR number')
    validate(task, schema)
    if task.get('risk_attitude', 'mean') != 'mean':
        raise ValueError('unsupported TaskIR risk attitude')
    raw = task['subtasks']
    names = [item['id'] for item in raw]
    if len(set(names)) != len(names):
        raise ValueError('duplicate TaskIR subtask')
    by_id = {item['id']: item for item in raw}
    normalized = {}
    for item in raw:
        name, kind = item['id'], item['type']
        support = item.get('support')
        if support is not None and (kind != 'comm_relay' or support not in by_id
                                    or by_id[support].get('support') is not None):
            raise ValueError('invalid TaskIR support reference')
        coverage = item.get('coverage_target_pct')
        if (kind == 'coverage') != (coverage is not None):
            raise ValueError('invalid TaskIR coverage target')
        goal = item.get('semantic_goal')
        if goal is not None:
            allowed = {'object_instance': {'locate','identify','verify','count','inspect',
                                          'press','pick','place','open','close'},
                       'structure_class': {'locate','verify','inspect','press','open','close'},
                       'room_class': {'enter','locate'}}
            target, op = goal['target_kind'], goal['operation']
            if (op not in allowed[target]
                    or (target == 'object_instance' and kind not in {'semantic_search','manipulate'})
                    or (target == 'room_class' and kind not in {'enter_rooms','semantic_search'})
                    or (target == 'structure_class' and kind not in {
                        'manipulate','semantic_search','stair_traversal','portal_traversal','coverage'})
                    or (op in {'press','pick','place','open','close'} and kind != 'manipulate')):
                raise ValueError('invalid TaskIR semantic goal')
            if (target == 'object_instance' and goal['quantifier'] == 'all'
                    and op in {'count','verify','inspect'} and not item.get('discovery_closure_ref')):
                raise ValueError('TaskIR discovery closure missing')
            goal = SemanticGoal(**goal)
        normalized[name] = MissionSubtask(
            task_id=name, task_type=kind, priority=item.get('priority', 2),
            floor=item.get('floor'), hint=item.get('hint'), target=item.get('target'),
            coalition_required=item.get('coalition_required', False),
            coverage_target_pct=coverage, discovery_closure_ref=item.get('discovery_closure_ref'),
            semantic_goal=goal, supporter_of=support).canonical()
    parents, children = {name: [] for name in names}, {name: [] for name in names}
    for before, after in task.get('precedence', []):
        if (before not in by_id or after not in by_id or before == after
                or by_id[before].get('support') is not None
                or by_id[after].get('support') is not None):
            raise ValueError('invalid TaskIR precedence reference')
        children[before].append(('precedence', after))
        parents[after].append(('precedence', before))
    for name, item in by_id.items():
        target = item.get('support')
        if target is not None:
            children[name].append(('support', target))
            parents[target].append(('support', name))

    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                         ensure_ascii=False).encode()).hexdigest()
    labels = {name: digest({k:v for k,v in item.items() if k not in ('task_id', 'supporter_of')})
              for name, item in normalized.items()}
    for _ in names:
        labels = {name: digest([labels[name],
                                sorted((edge, labels[x]) for edge, x in parents[name]),
                                sorted((edge, labels[x]) for edge, x in children[name])])
                  for name in names}
    common = {'schema_version': task['schema_version'],
              'preference_profile': task.get('preference', {'profile':'balanced'})['profile'],
              'risk_attitude': task.get('risk_attitude', 'mean')}
    return digest([common, sorted(labels.values())])


def _task_variants(row):
    variants = row.get('task_variants')
    if variants:
        return [_task_identity({**row, **variant}) for variant in variants]
    return [_task_identity(row)]

def _semantic_generator(metadata, directory, evidence):
    """Validate the observation-only collector before applying the model-free audit."""
    from pathlib import Path
    from c3_semantic_teacher import validate_semantic_dataset
    generator = metadata.get('generator')
    actors = {'choose_observed_plan': 'evaluate_c3_world_model.py',
              'choose_interaction_plan': 'collect_c3_semantic_teacher.py'}
    if (not isinstance(generator, dict) or set(generator) != {
            'kind', 'actor', 'actor_source_sha256', 'collector_source_sha256', 'seed'}
            or generator['kind'] != 'model_free' or generator['actor'] not in actors
            or type(generator['seed']) is not int):
        raise ValueError('semantic teacher generator provenance missing')
    for relative, field in ((actors[generator['actor']],'actor_source_sha256'),
                            ('collect_c3_semantic_teacher.py','collector_source_sha256'),
                            ('worker_spec.json','worker_spec_sha256'),
                            ('collector_selected_worker.json','selected_worker_sha256')):
        source = field in ('actor_source_sha256','collector_source_sha256')
        path = (Path(__file__).parent if source else directory) / relative
        digest = _file_hash(path)
        if digest != (generator if source else metadata).get(field):
            raise ValueError('semantic teacher provenance changed: ' + relative)
        evidence[str(path)] = digest
    validate_semantic_dataset(metadata, directory, _json(directory/'worker_spec.json'),
                              metadata.get('train_pool') or {})
    return dict(schema='c3_teacher_generator_v1', kind='model_free')


def audit_sources(manifest, *, dataset, training_spec, holdout_spec,
                  training_seed, training_replay, source_runs,
                  teacher_datasets, teacher_specs=None, scope='scene_disjoint'):
    """Audit explicitly named, complete provenance; unknown lineage is rejected."""
    from pathlib import Path
    from prepare_c3_independent_holdout import _episode_rows
    if scope not in ('scene_disjoint', 'task_disjoint'):
        raise ValueError('unknown independence scope')
    dataset = Path(dataset).resolve()
    teacher_specs = {str(Path(k).resolve()): str(Path(v).resolve())
                     for k, v in (teacher_specs or {}).items()}
    training_spec, holdout_spec = Path(training_spec).resolve(), Path(holdout_spec).resolve()
    train = _json(training_spec)
    held = _json(holdout_spec)
    if _file_hash(holdout_spec) != manifest.get('worker_spec_sha256'):
        raise ValueError('holdout worker spec hash mismatch')
    rows, hashes = _episode_rows(dataset, manifest)
    if int(manifest.get('seed', -1)) == int(training_seed):
        raise ValueError('training and holdout seeds must differ')
    held_pool = _effective_pool(held)
    train_pool = _effective_pool(train)
    held_by_id = {str(row['scene_id']): _scene_identity(row) for row in held_pool}
    if len(held_by_id) != len(held_pool):
        raise ValueError('duplicate holdout scene ID')
    try:
        for row in rows:
            held_by_id[str(row['scene_id'])]
    except KeyError as exc:
        raise ValueError('holdout scene not present in worker spec') from exc
    hold_ids = list(held_by_id.values())
    assignments = {str(row['scene_id']): row for row in held_pool}
    from c3_training_provenance import actual_reset
    held_resets = set()
    if scope == 'task_disjoint':
        for row in rows:
            if row.get('worker_seed') is None:
                raise ValueError('holdout reset seed evidence missing')
            reset = actual_reset(row)
            held_resets.add((held_by_id[reset['scene_id']][2], reset['episode_seed'],
                             tuple(reset['spawn_center_xyz'])))
    evidence = {str(training_spec): _file_hash(training_spec),
                str(holdout_spec): _file_hash(holdout_spec)}

    def record_pool_manifest(spec):
        if spec.get('scene_manifest'):
            path = Path(spec['scene_manifest']).resolve()
            _json(path)
            evidence[str(path)] = _file_hash(path)
    record_pool_manifest(train)
    record_pool_manifest(held)
    for row in rows:
        episode = (dataset / row['file']).resolve()
        evidence[str(episode)] = _file_hash(episode)
    seen_runs, seen_datasets = set(), set()
    active_runs, active_datasets = set(), set()
    run_datasets = {}
    dataset_episodes = {}
    ancestor_replays = set()
    all_train_rows = list(train_pool)

    def add_dataset(raw):
        path = Path(raw).resolve()
        if path in active_datasets:
            raise ValueError('cyclic teacher dataset lineage')
        if path in seen_datasets:
            return
        active_datasets.add(path)
        meta_path = path / 'manifest.json'
        metadata = _json(meta_path)
        evidence[str(meta_path)] = _file_hash(meta_path)
        generator = metadata.get('generator')
        semantic = metadata.get('schema') == 'c3_semantic_teacher_replay_v1'
        if semantic:
            generator = _semantic_generator(metadata, path, evidence)
        if generator is None and metadata.get('source_run'):
            generator = {'schema': 'c3_teacher_generator_v1',
                         'kind': 'model', 'source_run': metadata['source_run']}
        if (not isinstance(generator, dict)
                or generator.get('schema') != 'c3_teacher_generator_v1'):
            raise ValueError('teacher generator provenance missing')
        if set(generator) - {'schema', 'kind', 'source_run', 'source_checkpoint'}:
            raise ValueError('unknown teacher generator provenance fields')
        if generator.get('kind') == 'model_free':
            if (generator.get('source_run') is not None
                    or generator.get('source_checkpoint') is not None
                    or metadata.get('source_run') is not None
                    or metadata.get('source_checkpoint_agent_sha256') is not None
                    or metadata.get('source_checkpoint_config_sha256') is not None):
                raise ValueError('model-free teacher has conflicting model provenance')
        elif generator.get('kind') == 'model':
            raw_run = generator.get('source_run')
            if (metadata.get('source_run') is not None
                    and Path(metadata['source_run']).resolve() != Path(raw_run or '').resolve()):
                raise ValueError('conflicting teacher source runs')
            if not raw_run:
                raise ValueError('teacher generator source run missing')
            generator_run = Path(raw_run).resolve()
            # The teacher owns the checkpoint it actually used. Source training
            # may advance latest or evict this save without changing that input.
            from c3_evaluation_contract import verify_checkpoint
            record_path = path / 'checkpoint_snapshot' / 'record.json'
            record = _json(record_path)
            checkpoint = generator.get('source_checkpoint')
            if (not isinstance(checkpoint, str) or not checkpoint
                    or Path(checkpoint).name != checkpoint or checkpoint in ('.', '..')):
                raise ValueError('teacher generator checkpoint identity unsafe')
            snapshot = path / 'checkpoint_snapshot' / checkpoint
            config = path / 'checkpoint_snapshot' / 'config.yaml'
            if any(item.is_symlink() for item in
                   (record_path.parent, record_path, snapshot, config)):
                raise ValueError('teacher checkpoint snapshot must be owned regular files')
            if (record.get('id') != checkpoint
                    or record.get('source_run') != str(generator_run)
                    or record.get('path') != str(snapshot)
                    or record.get('config_path') != str(config)
                    or record.get('source_agent_path') != str(generator_run / 'ckpt' / checkpoint / 'agent.pkl')
                    or record.get('source_config_path') != str(generator_run / 'config.yaml')):
                raise ValueError('teacher checkpoint snapshot/source identity mismatch')
            if (record.get('agent_sha256') != metadata.get('source_checkpoint_agent_sha256')
                    or record.get('config_sha256') != metadata.get('source_checkpoint_config_sha256')):
                raise ValueError('teacher generator checkpoint hash mismatch')
            try:
                verify_checkpoint(record)
            except (KeyError, OSError, ValueError, TypeError) as exc:
                raise ValueError('teacher generator checkpoint hash mismatch') from exc
            evidence[str(record_path)] = _file_hash(record_path)
            evidence[str(config)] = _file_hash(config)
            for file in snapshot.iterdir():
                evidence[str(file)] = _file_hash(file)
            add_run(generator_run)
        else:
            raise ValueError('unknown teacher generator kind')
        dataset_sources = metadata.get('source_datasets')
        if not isinstance(dataset_sources, list):
            raise ValueError('teacher input datasets provenance missing')
        for item in dataset_sources:
            if not isinstance(item, dict) or not item.get('path'):
                raise ValueError('teacher input dataset path missing')
            source_path = Path(item['path']).resolve()
            if _file_hash(source_path / 'manifest.json') != item.get('manifest_sha256'):
                raise ValueError('teacher input dataset hash mismatch')
            add_dataset(source_path)
        spec_path = teacher_specs.get(str(path)) or metadata.get('worker_spec_path')
        if semantic and not spec_path:
            spec_path = path / 'worker_spec.json'
        if not spec_path:
            raise ValueError('teacher dataset worker spec evidence missing')
        spec_path = Path(spec_path).resolve()
        if _file_hash(spec_path) != metadata.get('worker_spec_sha256'):
            raise ValueError('teacher dataset worker spec mismatch')
        evidence[str(spec_path)] = _file_hash(spec_path)
        teacher_spec = _json(spec_path)
        if 'scene_manifest' in teacher_spec:
            raise ValueError('teacher worker assignments are not frozen; mutable scene loader unsupported')
        record_pool_manifest(teacher_spec)
        teacher_pool = _effective_pool(teacher_spec)
        all_train_rows.extend(teacher_pool)
        teacher_assignments = {str(row['scene_id']): row for row in teacher_pool}
        episodes = metadata.get('episodes')
        if not isinstance(episodes, list) or not episodes:
            raise ValueError('teacher dataset has no episodes')
        dataset_episodes[path] = []
        for episode in episodes:
            if not isinstance(episode, dict):
                raise ValueError('invalid teacher episode entry')
            if scope == 'task_disjoint':
                try:
                    scene = str(episode['scene_id'])
                    physical = actual_reset(episode)
                    reset = (_scene_identity(teacher_assignments[scene])[2],
                             physical['episode_seed'], tuple(physical['spawn_center_xyz']))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError('teacher reset identity missing') from exc
                if reset in held_resets:
                    raise ValueError('holdout reset identity overlaps teacher data')
            name = episode.get('file')
            if not isinstance(name, str):
                raise ValueError('teacher dataset episode path missing')
            file = (path / name).resolve()
            if path not in file.parents or _file_hash(file) != episode.get('sha256'):
                raise ValueError('teacher episode path or hash invalid')
            evidence[str(file)] = _file_hash(file)
            dataset_episodes[path].append(file)
            with np.load(file, allow_pickle=False) as source:
                source_arrays = {key.removeprefix('obs__'): source[key]
                                 for key in source.files}
                if semantic:
                    from c3_semantic_teacher import validate_semantic_bindings
                    from prepare_c3_teacher_replay import _validate_teacher_rows
                    logical = {k.removeprefix('extra__'): v for k,v in source_arrays.items()}
                    if len(logical) != len(source.files):
                        raise ValueError('duplicate semantic teacher fields')
                    schema = {k:(v.dtype,v.shape[1:]) for k,v in logical.items()}
                    schema['plan'] = (np.dtype('int32'), ())
                    _validate_teacher_rows(logical, schema, episode)
                    validate_semantic_bindings(logical, episode, path)
                for row in rows:
                    with np.load(dataset / row['file'], allow_pickle=False) as frozen:
                        frozen_arrays = {key.removeprefix('obs__'): frozen[key]
                                         for key in frozen.files
                                         if key.removeprefix('obs__') not in _STORAGE_FIELDS}
                        if not frozen_arrays.keys() <= source_arrays.keys():
                            raise ValueError('teacher data lacks comparable observation fields')
                        normalized_trajectory_fingerprint(frozen_arrays)
                        length = len(frozen_arrays['plan'])
                        if any(value.ndim == 0 for value in source_arrays.values()):
                            raise ValueError('invalid teacher array')
                        source_length = len(source_arrays['plan'])
                        if any(len(source_arrays[key]) != source_length for key in frozen_arrays):
                            raise ValueError('teacher field lengths differ')
                        for offset in range(source_length - length + 1):
                            matches = True
                            for key, value in frozen_arrays.items():
                                compared = length - 1 if key == 'plan' else length
                                left = np.asarray(source_arrays[key][offset:offset + compared])
                                right = np.asarray(value[:compared])
                                if (left.dtype != right.dtype or left.shape != right.shape
                                        or not np.array_equal(left, right, equal_nan=True)):
                                    matches = False
                                    break
                            if matches:
                                raise ValueError('holdout episode occurs in teacher dataset')
        active_datasets.remove(path)
        seen_datasets.add(path)

    def add_run(raw):
        run = Path(raw).resolve()
        if run in active_runs:
            raise ValueError('cyclic source run lineage')
        if run in seen_runs:
            return run_datasets[run]
        active_runs.add(run)
        if (run / 'resume_origin.json').exists():
            raise ValueError('resume checkpoint ancestry is not fully resolved')
        latest = run / 'ckpt' / 'latest'
        try:
            checkpoint = latest.read_text().strip()
        except OSError as exc:
            raise ValueError('source run checkpoint pointer missing') from exc
        if not checkpoint or Path(checkpoint).name != checkpoint:
            raise ValueError('source run checkpoint identity unsafe')
        agent = run / 'ckpt' / checkpoint / 'agent.pkl'
        evidence[str(latest)] = _file_hash(latest)
        evidence[str(agent)] = _file_hash(agent)
        evidence[str(run / 'config.yaml')] = _file_hash(run / 'config.yaml')
        replay = run / 'replay'
        if not replay.is_dir():
            raise ValueError('source run replay evidence missing')
        ancestor_replays.add(replay.resolve())
        integration = run / 'integration.json'
        info = _json(integration)
        evidence[str(integration)] = _file_hash(integration)
        if not isinstance(info.get('worker_spec'), dict):
            raise ValueError('source run worker spec missing')
        if info.get('seed') is None:
            raise ValueError('source run seed evidence missing')
        if int(info['seed']) == int(manifest.get('seed', -1)):
            raise ValueError('source run and holdout seeds overlap')
        if 'scene_manifest' in info['worker_spec']:
            raise ValueError('source run worker assignments are not frozen; mutable scene loader unsupported')
        for filename in ('worker_spec.json', 'worker_spec_inputs.json', 'teacher_imports.json'):
            path = run / filename
            if path.exists():
                evidence[str(path)] = _file_hash(path)
        record_pool_manifest(info['worker_spec'])
        all_train_rows.extend(_effective_pool(info['worker_spec']))
        fork = run / 'fork_origin.json'
        lineage = fork if fork.is_file() else run / 'lineage.json'
        origin = _json(lineage)
        evidence[str(lineage)] = _file_hash(lineage)
        inherited = set()
        if lineage == fork:
            source = origin.get('source_run')
            if not source:
                raise ValueError('fork source lineage is incomplete')
            checkpoint = origin.get('source_checkpoint')
            if not isinstance(checkpoint, str) or not checkpoint or Path(checkpoint).name != checkpoint:
                raise ValueError('fork checkpoint identity missing or unsafe')
            source_path = Path(source).resolve()
            latest = source_path / 'ckpt' / 'latest'
            try:
                if latest.read_text().strip() != checkpoint:
                    raise ValueError('fork source checkpoint changed')
            except OSError as exc:
                raise ValueError('fork checkpoint pointer missing') from exc
            agent = source_path / 'ckpt' / checkpoint / 'agent.pkl'
            evidence[str(latest)] = _file_hash(latest)
            evidence[str(agent)] = _file_hash(agent)
            inherited.update(add_run(source))
        elif (origin.get('schema') != 'c3_training_lineage_v1'
              or origin.get('initialization') != 'scratch'
              or origin.get('source_run', 'missing') is not None):
            raise ValueError('source run lineage is unknown')
        sources = origin.get('source_datasets')
        if not isinstance(sources, list):
            raise ValueError('run teacher dataset provenance missing')
        own_sources = set()
        for item in sources:
            if not isinstance(item, dict) or not item.get('path'):
                raise ValueError('run dataset source missing')
            source_path = Path(item['path']).resolve()
            if source_path in own_sources:
                raise ValueError('duplicate run teacher dataset')
            source_manifest = source_path / 'manifest.json'
            if _file_hash(source_manifest) != item.get('manifest_sha256'):
                raise ValueError('run teacher manifest hash mismatch')
            own_sources.add(source_path)
            add_dataset(source_path)
        inherited.update(own_sources)
        run_datasets[run] = frozenset(inherited)
        active_runs.remove(run)
        seen_runs.add(run)
        return run_datasets[run]
    if not source_runs:
        raise ValueError('explicit source run lineage required')
    for source in source_runs:
        add_run(source)
    for source in teacher_datasets:
        add_dataset(source)
    train_ids = [_scene_identity(row) for row in all_train_rows]
    scene_layouts = {}
    for _, path, _, dependencies in train_ids + hold_ids:
        evidence.update(dependencies)
        if path.endswith('.scene_instance.json'):
            scene_layouts[path] = hashlib.sha256(json.dumps(
                _json(path), sort_keys=True, separators=(',', ':'),
                ensure_ascii=False).encode()).hexdigest()
    reset_views = {}
    if scope == 'scene_disjoint':
        for a in hold_ids:
            for b in train_ids:
                if a[0] == b[0] or a[1] == b[1] or a[2] == b[2]:
                    raise ValueError('holdout scene overlaps training or ancestor')
    else:
        task_schema = Path(__file__).resolve().parents[1] / 'config/c3/taskir_v3.schema.json'
        evidence[str(task_schema)] = _file_hash(task_schema)
        for run in seen_runs:
            reset_file = run / 'reset_identities.json'
            reset_doc = _json(reset_file)
            evidence[str(reset_file)] = _file_hash(reset_file)
            resets = reset_doc.get('resets')
            if (reset_doc.get('schema') != 'c3_reset_identities_v2'
                    or not isinstance(resets, list)):
                raise ValueError('training reset complete history v2 required')
            history = reset_doc.get('history', {})
            history_path = Path(history.get('path', '')).resolve()
            if (history_path != (run / 'reset_history.jsonl').resolve()
                    or _file_hash(history_path) != history.get('sha256')):
                raise ValueError('training reset history hash mismatch')
            evidence[str(history_path)] = _file_hash(history_path)
            try:
                complete = [json.loads(line) for line in history_path.read_text().splitlines() if line.strip()]
                by_step = {item['stepid']: item for item in complete}
                if not complete or len(by_step) != len(complete):
                    raise ValueError('training reset history missing or duplicate stepid')
                for stepid in by_step:
                    if len(stepid) != 40 or bytes.fromhex(stepid).hex() != stepid:
                        raise ValueError('invalid training reset stepid')
                current = {item['stepid']: item for item in resets}
                if len(current) != len(resets) or any(by_step.get(key) != row for key, row in current.items()):
                    raise ValueError('training reset current view missing from history')
            except (KeyError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError('invalid training reset history') from exc
            reset_views[run] = set(current)
            run_spec = _json(run / 'integration.json')['worker_spec']
            run_scenes = {str(row['scene_id']): _scene_identity(row)[2]
                          for row in _effective_pool(run_spec)}
            try:
                train_resets = set()
                for item in complete:
                    reset = actual_reset(item)
                    train_resets.add((run_scenes[reset['scene_id']], reset['episode_seed'],
                                      tuple(reset['spawn_center_xyz'])))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError('invalid training reset identity') from exc
            if held_resets & train_resets:
                raise ValueError('holdout reset identity overlaps training history')
        hold_tasks = {task for row in held_pool for task in _task_variants(row)}
        train_tasks = {task for row in all_train_rows for task in _task_variants(row)}
        if hold_tasks & train_tasks:
            raise ValueError('holdout task structure overlaps training or ancestor')
    if not training_replay:
        raise ValueError('training replay evidence required')
    def validate_teacher_rows(archive, owners):
        mask = np.asarray(archive['teacher_mask'])
        if mask.ndim != 1 or mask.dtype != np.dtype(bool):
            raise ValueError('invalid teacher replay mask')
        remaining = set(np.flatnonzero(mask).tolist())
        allowed_datasets = set().union(*(run_datasets[run] for run in owners))

        def row_hash(arrays, fields, index):
            digest = hashlib.sha256(b'c3_teacher_row_v2\0')
            for name in fields:
                value = np.asarray(arrays[name][index])
                header = json.dumps([name, value.dtype.str, list(value.shape)],
                                    separators=(',', ':')).encode()
                digest.update(len(header).to_bytes(8, 'big'))
                digest.update(header)
                digest.update(value.tobytes())
            return digest.digest()

        for source_path in sorted(allowed_datasets):
            for episode in dataset_episodes[source_path]:
                with np.load(episode, allow_pickle=False) as source:
                    arrays = {}
                    for key in source.files:
                        if key.startswith('obs__'):
                            name = key[5:]
                        elif key.startswith('extra__'):
                            name = key[7:]
                        elif key == 'plan':
                            name = key
                        else:
                            continue
                        if name in _STORAGE_FIELDS or name in _MUTABLE_CACHE_FIELDS:
                            continue
                        if name in arrays:
                            raise ValueError('duplicate teacher logical field')
                        arrays[name] = source[key]
                    fields = sorted(arrays)
                    if (not {'plan', 'is_first', 'is_last'} <= arrays.keys()
                            or not ({'candidates', 'candidatevalid'} <= arrays.keys()
                                    or {'candidate_semantics', 'candidate_valid'} <= arrays.keys())):
                        raise ValueError('teacher physical action evidence missing')
                    replay_fields = set(archive) - _STORAGE_FIELDS - _MUTABLE_CACHE_FIELDS
                    if set(fields) != replay_fields:
                        raise ValueError('teacher replay fields cannot be verified')
                    count = len(arrays['plan'])
                    if any(value.ndim == 0 or len(value) != count for value in arrays.values()):
                        raise ValueError('teacher episode field lengths differ')
                    rows = {row_hash(arrays, fields, i) for i in range(count)}
                    replay_arrays = {name: archive[name] for name in fields}
                    if any(value.ndim == 0 or len(value) != len(mask)
                           for value in replay_arrays.values()):
                        raise ValueError('teacher replay field lengths differ')
                    for index in list(remaining):
                        if row_hash(replay_arrays, fields, index) in rows:
                            remaining.remove(index)
                    if not remaining:
                        return
        if remaining:
            raise ValueError('unexplained teacher replay rows')

    # Resolve owner roots once, just like scanned Replay roots. A replay
    # symlink must retain inventory, teacher ancestry and reset coverage.
    owner_roots = {run: (run / 'replay').resolve() for run in seen_runs}
    replay_files_checked = 0
    checked_replay_roots = {Path(path).resolve() for path in training_replay} | ancestor_replays
    for raw in sorted(checked_replay_roots):
        replay = Path(raw).resolve()
        allowed_tails = set()
        for owner in seen_runs:
            inventory = owner / 'replay_inventory.json'
            if replay == owner_roots[owner] and inventory.exists():
                from c3_training_provenance import verify_replay_inventory
                allowed_tails.update(verify_replay_inventory(owner))
                evidence[str(inventory)] = _file_hash(inventory)
        if replay == dataset or replay in dataset.parents or dataset in replay.parents:
            raise ValueError('holdout and replay must be separate')
        files = sorted(p for p in replay.rglob('*') if p.is_file()) if replay.is_dir() else [replay]
        if not files or not any(file.suffix.lower() == '.npz' for file in files):
            raise ValueError('empty replay evidence')
        for file in files:
            if file.suffix.lower() == '.json':
                _json(file)
            evidence[str(file)] = _file_hash(file)
            replay_files_checked += 1
        owners = [run for run in seen_runs
                  if replay == owner_roots[run] or owner_roots[run] in replay.parents]
        observed_resets = set()
        def inspect_chunk(path, arrays):
            if 'teacher_mask' in arrays and np.asarray(arrays['teacher_mask']).astype(bool).any():
                if not owners or any(not run_datasets[run] for run in owners):
                    raise ValueError('teacher replay rows lack dataset provenance')
                validate_teacher_rows(arrays, owners)
            if scope == 'task_disjoint' and any(replay == owner_roots[run] for run in owners):
                first, ids = arrays['is_first'], arrays['stepid']
                if first.ndim != 1 or ids.shape != (len(first), 20) or ids.dtype != np.uint8:
                    raise ValueError('invalid replay reset flags/stepid')
                for index in np.flatnonzero(first):
                    key = ids[index].tobytes().hex()
                    if key in observed_resets:
                        raise ValueError('duplicate Replay reset stepid')
                    observed_resets.add(key)
        def frozen_episodes():
            for row in rows:
                with np.load(dataset / row['file'], allow_pickle=False) as frozen:
                    yield frozen
        matches = replay_contains_trajectories(replay, frozen_episodes(),
            terminal_successors=allowed_tails, inspect_chunk=inspect_chunk)
        for run in owners:
            if run in reset_views and replay == owner_roots[run]:
                if observed_resets != reset_views[run]:
                    raise ValueError('training reset identity coverage incomplete')
        if any(matches):
            raise ValueError('holdout trajectory occurs in training replay')
    return dict(schema='c3_independence_audit_v2', status='verified', scope=scope,
                replay_field_contract=REPLAY_FIELD_CONTRACT,
                dataset=str(dataset), training_spec=str(training_spec),
                holdout_spec=str(holdout_spec), training_seed=int(training_seed),
                training_replay=[str(Path(p).resolve()) for p in training_replay],
                source_runs=[str(Path(p).resolve()) for p in source_runs],
                teacher_datasets=[str(Path(p).resolve()) for p in teacher_datasets],
                teacher_specs=teacher_specs,
                evidence=evidence, scene_layouts=scene_layouts,
                episodes_checked=len(rows),
                coverage=dict(source_runs=len(seen_runs), teacher_datasets=len(seen_datasets),
                              replay_roots=len(checked_replay_roots),
                              replay_files=replay_files_checked,
                              training_scene_entries=len(train_ids),
                              holdout_scene_entries=len(hold_ids)))


def validate_independence(manifest, *, required_scope='scene_disjoint'):
    if not isinstance(manifest, dict):
        raise ValueError('invalid frozen manifest')
    expected = manifest.get('frozen_sha256')
    if expected:
        payload = dict(manifest)
        payload.pop('frozen_sha256')
        actual = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                            ensure_ascii=False).encode()).hexdigest()
        if expected != actual:
            raise ValueError('frozen holdout manifest hash mismatch')
    record = manifest.get('independence')
    if (not isinstance(record, dict) or record.get('schema') != 'c3_independence_audit_v2'
            or record.get('replay_field_contract') != REPLAY_FIELD_CONTRACT):
        raise ValueError('v2 independence audit required')
    if not expected:
        raise ValueError('frozen holdout manifest hash missing')
    if record.get('scope') != required_scope:
        raise ValueError('independence scope mismatch')
    try:
        audited = audit_sources(manifest, dataset=record['dataset'],
            training_spec=record['training_spec'], holdout_spec=record['holdout_spec'],
            training_seed=record['training_seed'], training_replay=record['training_replay'],
            source_runs=record['source_runs'], teacher_datasets=record['teacher_datasets'],
            teacher_specs=record['teacher_specs'], scope=required_scope)
    except (KeyError, TypeError) as exc:
        raise ValueError('incomplete independence evidence') from exc
    if audited != record:
        raise ValueError('independence evidence changed')
    return audited
