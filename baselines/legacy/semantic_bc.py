"""Teacher supervision and per-robot policies on the shared legal joint menu."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


def load_teacher(directory, pool_path, spec, spaces):
    from c3_semantic_set import SET_KEYS, semantic_descriptor_numpy
    from c3_semantic_teacher import validate_semantic_dataset, validate_semantic_bindings
    from c3_training_provenance import actual_reset, sha256
    from prepare_c3_teacher_replay import _validate_teacher_rows

    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'manifest.json').read_text())
    pool = json.loads(pool_path.read_text())
    validate_semantic_dataset(manifest, directory, spec, pool)
    for path, key in ((pool_path, 'train_pool_sha256'), (directory / 'worker_spec.json', 'worker_spec_sha256'),
                      (directory / 'collector_selected_worker.json', 'selected_worker_sha256')):
        if sha256(path) != manifest[key]:
            raise ValueError('teacher source mismatch')
    batches = []
    seen = set()
    for episode in manifest['episodes']:
        actual_reset(episode)
        path = (directory / episode['file']).resolve()
        if directory not in path.parents or path in seen or sha256(path) != episode['sha256']:
            raise ValueError('invalid or repeated teacher trajectory')
        seen.add(path)
        with np.load(path, allow_pickle=False) as archive:
            rows = {k.split('__', 1)[1]: archive[k] for k in archive.files
                    if k.startswith(('obs__', 'extra__'))}
            rows['plan'] = archive['plan']
        schema = {k: (v.dtype, v.shape[1:]) for k, v in rows.items()}
        for k in SET_KEYS:
            schema[k] = (spaces[k].dtype, spaces[k].shape)
        schema['plan'] = (np.dtype('int32'), ())
        _validate_teacher_rows(rows, schema, episode)
        validate_semantic_bindings(rows, episode, directory)
        # No terminal padding, future labels, or privileged fields enter the actor.
        batches.append((semantic_descriptor_numpy(rows)[:-1], rows['candidate_valid'][:-1],
                        rows['plan'][:-1]))
    if not batches:
        raise ValueError('empty semantic teacher')
    return tuple(np.concatenate(group) for group in zip(*batches))


def local_views(context):
    """Recover each robot's own semantics, path and state from the shared descriptor."""
    from graph_scorer.c3.planning.candidate_semantics import SEMANTIC_FIELDS, ROUTE_FIELDS, STATE_FIELDS
    parts = []
    offset = 0
    for fields in (SEMANTIC_FIELDS, ROUTE_FIELDS, STATE_FIELDS):
        for _ in range(3):  # value, known, applicable
            end = offset + 3 * len(fields)
            parts.append(context[..., offset:end].reshape((*context.shape[:-1], 3, len(fields))))
            offset = end
    return jnp.concatenate(parts, -1)


def robot_policy(actors, context, valid):
    """Conditional MAPPO for a constrained menu, in the producer's fixed robot order.

    Each robot chooses among distinct local controls compatible with the previous
    choices. Duplicate completions must not bias a robot's softmax. Remaining
    physically indistinguishable joint rows share probability uniformly.
    """
    local = local_views(context)
    legal = valid > .5
    compatible = legal[:, :, None] & legal[:, None, :]
    factors = []
    for i, policy in enumerate(actors):
        x = local[:, :, i]
        h = jax.nn.relu(x @ policy['layer1']['w'] + policy['layer1']['b'])
        h = jax.nn.relu(h @ policy['layer2']['w'] + policy['layer2']['b'])
        score = (h @ policy['logits']['w'] + policy['logits']['b'])[..., 0]
        same = compatible & (x[:, :, None, :] == x[:, None, :, :]).all(-1)
        mult = jnp.log(jnp.maximum(1, same.sum(-1)))
        denom = jax.scipy.special.logsumexp(
            jnp.where(compatible, (score - mult)[:, None, :], -1e30), axis=-1)
        factors.append(jnp.where(legal, score - denom, 0.))
        compatible = same
    logp = jnp.stack(factors, -1)
    joint = jnp.where(legal, logp.sum(-1) - mult, -1e30)
    return joint, logp
