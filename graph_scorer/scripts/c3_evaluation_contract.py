"""Immutable checkpoint and episode accounting shared by C3 evaluators."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

DISCOUNT_GAMMA = 0.997


def observation_sha256(observation, keys):
    digest = hashlib.sha256()
    for key in sorted(keys):
        value = np.ascontiguousarray(observation[key])
        digest.update(key.encode() + b'\0')
        digest.update(value.dtype.str.encode() + b'\0')
        digest.update(json.dumps(value.shape).encode() + b'\0')
        digest.update(value.tobytes())
    return digest.hexdigest()



def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_hashes(path):
    if not (path / 'done').is_file() or not (path / 'agent.pkl').is_file():
        raise ValueError('checkpoint is not complete (done and agent.pkl required)')
    files = sorted(path.iterdir())
    if any(not file.is_file() or file.is_symlink() for file in files):
        raise ValueError('checkpoint must contain regular files')
    return {file.name: file_sha256(file) for file in files}


def pin_checkpoint(run, output, checkpoint_id=None):
    """Copy one completed save and config into an evaluation-owned snapshot."""
    run, output = Path(run).resolve(), Path(output).resolve()
    selected = checkpoint_id if checkpoint_id is not None else (run / 'ckpt/latest').read_text().strip()
    if not selected or Path(selected).name != selected or selected in ('.', '..'):
        raise ValueError('unsafe checkpoint id')
    source = run / 'ckpt' / selected
    hashes = _checkpoint_hashes(source)
    config_hash = file_sha256(run / 'config.yaml')
    snapshot = output / 'checkpoint_snapshot'
    snapshot.mkdir(parents=True, exist_ok=False)
    target = snapshot / selected
    target.mkdir()
    try:
        for name in hashes:
            shutil.copy2(source / name, target / name)
        shutil.copy2(run / 'config.yaml', snapshot / 'config.yaml')
        if (_checkpoint_hashes(source) != hashes
                or file_sha256(run / 'config.yaml') != config_hash):
            raise ValueError('source checkpoint or config changed while copying')
        record = dict(id=selected, path=str(target), source_run=str(run),
            source_agent_path=str(source / 'agent.pkl'),
            source_config_path=str(run / 'config.yaml'),
            agent_sha256=hashes['agent.pkl'], files_sha256=hashes,
            config_path=str(snapshot / 'config.yaml'), config_sha256=config_hash)
        verify_checkpoint(record)
        for file in [*target.iterdir(), snapshot / 'config.yaml']:
            file.chmod(0o444)
        (snapshot / 'record.json').write_text(json.dumps(record, indent=2) + '\n')
        return record
    except Exception:
        shutil.rmtree(snapshot)
        raise


def verify_checkpoint(record):
    if (_checkpoint_hashes(Path(record['path'])) != record['files_sha256']
            or file_sha256(record['config_path']) != record['config_sha256']
            or record['files_sha256'].get('agent.pkl') != record['agent_sha256']):
        raise ValueError('pinned checkpoint or config hash changed')


def load_checkpoint(elements, agent, record):
    verify_checkpoint(record)
    checkpoint = elements.Checkpoint()
    checkpoint.agent = agent
    checkpoint.load(path=elements.Path(record['path']), keys=['agent'])
    verify_checkpoint(record)


def validate_checkpoint_audit(record, audit):
    if record['source_run'] not in audit['source_runs']:
        raise ValueError('evaluated run is not covered by the independence audit')
    for path, digest in ((record['source_agent_path'], record['agent_sha256']),
                         (record['source_config_path'], record['config_sha256'])):
        if audit['evidence'].get(path) != digest:
            raise ValueError('loaded checkpoint/config bytes are not covered by the independence audit')


def code_identity():
    repo = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    files = ('c3_evaluation_contract.py', 'evaluate_c3_policy.py',
             'evaluate_c3_world_model.py', 'c3_dreamerv3_graph_agent.py',
             'c3_holdout_audit.py', 'c3_dreamerv3_habitat_env.py',
             'c3_dreamerv3_worker.py', 'train_c3_dreamerv3_official.py')
    return dict(code_commit=commit, code_sha256={name: file_sha256(repo / 'graph_scorer/scripts' / name)
                                               for name in files})


def episode_metrics_v2(rewards, ledger, **identity):
    rewards = [float(value) for value in rewards]
    if (len(rewards) != len(ledger) or not rewards
            or not np.allclose(rewards, [row['reward'] for row in ledger], rtol=1e-6, atol=1e-6)):
        raise ValueError('reward ledger does not match policy transitions')
    totals = {field: float(sum(row['raw'][field] for row in ledger))
              for field in ('time_s', 'collision_count', 'energy_wh')}
    return dict(identity, schema='episode_metrics_v2', discount_gamma=DISCOUNT_GAMMA,
                discounted_return=sum(DISCOUNT_GAMMA ** step * value
                                      for step, value in enumerate(rewards)),
                undiscounted_return=sum(rewards), return_=sum(rewards), physical_totals=totals)


def horizon_valid_counts(episodes, burnin):
    """Dataset-eligible prefixes; these are not model forecast evaluations."""
    root = burnin - 1
    return {str(h): sum(int(root + h < len(obs['is_last']) and
                           not np.asarray(obs['is_last'][root:root + h]).any())
                       for obs, _ in episodes) for h in (1, 5, 10, 20)}


def aggregate_openloop_metrics(reports):
    keys = sorted(set.intersection(*(set(row) for row in reports)))
    aggregate = {}
    counts = ('valid_count', 'facility_node_count', '/tp', '/fp', '/fn',
              'posterior_select_valid/count')
    for key in keys:
        if key.endswith(counts):
            aggregate[key] = float(sum(row[key] for row in reports))
            continue
        horizon = '/'.join(key.split('/')[:2])
        weight_name = (f'{horizon}/facility_node_count' if '/facility_' in key
                       else f'{horizon}/valid_count')
        weights = [row.get(weight_name, 0.) for row in reports]
        total = sum(weights)
        # Posterior diagnostics have no forecast window denominator.
        if not key.startswith('openloop/'):
            aggregate[key] = float(np.mean([row[key] for row in reports]))
        else:
            aggregate[key] = (float(sum(row[key] * weight for row, weight in zip(reports, weights))
                                     / total) if total else None)
    for horizon in (1, 5, 10, 20):
        for field in ('graphmask', 'candidatevalid'):
            prefix = f'openloop/h{horizon}/{field}'
            if f'{prefix}/tp' not in aggregate:
                continue
            tp, fp, fn = (aggregate[f'{prefix}/{name}'] for name in ('tp', 'fp', 'fn'))
            aggregate[f'{prefix}/f1'] = (float(2 * tp / max(2 * tp + fp + fn, 1.))
                if aggregate.get(f'openloop/h{horizon}/valid_count', 0) else None)
    return aggregate
