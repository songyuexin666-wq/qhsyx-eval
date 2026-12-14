"""Create an immutable KB-off view of a KB-on semantic teacher collection."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil

import numpy as np

from formal_protocol import file_sha256, verified_file
from study import read, write_once

KB_FIELDS = {'obs__kb_reliability', 'obs__kb_reliability_valid',
             'extra__nsr_execution_label', 'extra__nsr_execution_mask'}


def inside(root, filename):
    path = (root / filename).resolve()
    if root not in path.parents:
        raise ValueError('teacher path outside declared dataset')
    return path


def verify_view(base, full, full_sha):
    """Only the four extension arrays may differ. The same actor and bindings are required."""
    base, full = base.resolve(), full.resolve()
    verified_file(full/'manifest.json', full_sha)
    source, view = read(full/'manifest.json'), read(base/'manifest.json')
    if view.pop('projected_from_sha256', None) != full_sha:
        raise ValueError('teacher view parent mismatch')
    for original, projected in zip(source['episodes'], view['episodes']):
        a = inside(full, original['file'])
        b = inside(base, projected['file'])
        verified_file(a, original['sha256'])
        verified_file(b, projected['sha256'])
        with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
            if set(x.files) - set(y.files) != KB_FIELDS or set(y.files) - set(x.files):
                raise ValueError('teacher view field mismatch')
            for field in y.files:
                left, right = x[field], y[field]
                if left.dtype != right.dtype or left.shape != right.shape or left.tobytes() != right.tobytes():
                    raise ValueError('teacher trajectory changed: '+field)
        bindings = original['bindings_file']
        for root in (full,base):
            verified_file(inside(root,bindings),original['bindings_sha256'])
        for record in read(inside(full,bindings)):
            frame = record['frame_file']
            metadata = Path(frame).with_suffix('.json')
            for root in (full,base):
                verified_file(inside(root,frame),record['frame_sha256'])
            verified_file(inside(base,metadata), file_sha256(inside(full,metadata)))
        projected['sha256'] = original['sha256']
    if source != view:
        raise ValueError('teacher metadata or action bindings differ')


def project(full, base):
    full, base = full.resolve(), base.resolve()
    if full == base or full in base.parents:
        raise ValueError('use an independent output directory')
    source = read(full/'manifest.json')
    if source.get('schema') != 'c3_semantic_teacher_replay_v1':
        raise ValueError('semantic teacher required')
    base.mkdir(parents=True, exist_ok=False)
    view = deepcopy(source)
    view['projected_from_sha256'] = file_sha256(full/'manifest.json')
    for name in ('worker_spec.json','collector_selected_worker.json'):
        shutil.copyfile(inside(full,name), base/name)
    for episode in view['episodes']:
        name = episode['file']
        path = inside(full, name)
        verified_file(path, episode['sha256'])
        dest = inside(base, name)
        with np.load(path, allow_pickle=False) as archive:
            if not KB_FIELDS <= set(archive.files):
                raise ValueError('missing KB observation/execution evidence')
            with dest.open('xb') as f:
                np.savez_compressed(f, **{k: archive[k] for k in archive.files if k not in KB_FIELDS})
        episode['sha256'] = file_sha256(dest)
        bindings = episode['bindings_file']
        file = inside(full, bindings)
        verified_file(file, episode['bindings_sha256'])
        shutil.copyfile(file, inside(base,bindings))
        for record in read(file):
            frame = record['frame_file']
            verified_file(inside(full,frame),record['frame_sha256'])
            output = inside(base, frame)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(inside(full, frame), output)
            metadata = Path(frame).with_suffix('.json')
            shutil.copyfile(inside(full, metadata), inside(base, metadata))
    write_once(base/'manifest.json', view)
    verify_view(base, full, view['projected_from_sha256'])
    return file_sha256(base/'manifest.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(project(args.source, args.output))
