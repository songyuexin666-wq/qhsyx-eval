"""Shared JAX/Ninjax set actor. No menu position or referential ID features."""
import jax
import jax.numpy as jnp
import ninjax as nj
import embodied.jax.nets as nn
import numpy as np


VALUE_GROUPS = (
    ('candidate_semantics', 'candidate_semantic_known', 'candidate_semantic_applicable'),
    ('candidate_route_summary', 'candidate_route_known', 'candidate_route_applicable'),
    ('candidate_known_state', 'candidate_state_known', 'candidate_state_applicable'),
    ('candidate_resource_mask', 'candidate_resource_known', None),
)
SET_KEYS = tuple(dict.fromkeys(
    [key for group in VALUE_GROUPS for key in group if key] +
    ['candidate_valid', 'candidate_unknown']))


def semantic_descriptor(obs):
    """Uncompressed physical descriptor + masks; prefix axes precede K.

    r1 masks only. Unknown values are erased before any nonlinear transform.
    Future r2 must explicitly add applicability_known and change schema.
    """
    present = jnp.asarray(obs['candidate_valid'], bool)
    pieces = []
    for value_key, known_key, applicable_key in VALUE_GROUPS:
        value = jnp.asarray(obs[value_key], jnp.float32)
        known = jnp.asarray(obs[known_key], bool)
        applicable = (jnp.asarray(obs[applicable_key], bool) if applicable_key
                      else jnp.ones_like(known))
        shape = (*present.shape, -1)
        active = present.reshape((*present.shape, *((1,) * (value.ndim - present.ndim))))
        known, applicable = known & active, applicable & active
        clean = jnp.where(known & applicable, value, 0.)
        pieces.extend((clean.reshape(shape), known.reshape(shape).astype(jnp.float32),
                       applicable.reshape(shape).astype(jnp.float32)))
    pieces.append(jnp.where(present, obs['candidate_unknown'], False)[..., None].astype(jnp.float32))
    return jnp.concatenate(pieces, -1)


def fixed_action_context(obs, width=64):
    """C2 bridge to the existing identity+descriptor RSSM, not semantic C3."""
    values = semantic_descriptor(obs)
    values = jnp.sign(values) * jnp.log1p(jnp.abs(values))
    source = jnp.arange(values.shape[-1], dtype=jnp.uint32)
    bucket = (source * jnp.uint32(2654435761) + jnp.uint32(2246822519)) % width
    signs = jnp.where(((source * jnp.uint32(3266489917)) >> 31) & 1, -1., 1.)
    matrix = jax.nn.one_hot(bucket, width) * signs[:, None]
    matrix /= jnp.sqrt(jnp.maximum(jnp.sum(jnp.abs(matrix), 0), 1.))[None]
    return (values @ matrix) * jnp.asarray(obs['candidate_valid'])[..., None]


def semantic_descriptor_numpy(obs):
    """Full uncompressed joint action and masks for host prefill binding."""
    present = np.asarray(obs['candidate_valid'], bool)
    pieces = []
    for value_key, known_key, applicable_key in VALUE_GROUPS:
        value, known = np.asarray(obs[value_key], np.float32), np.asarray(obs[known_key], bool)
        applicable = np.asarray(obs[applicable_key], bool) if applicable_key else np.ones_like(known)
        active = present.reshape((*present.shape, *((1,) * (value.ndim - present.ndim))))
        known, applicable = known & active, applicable & active
        shape = (*present.shape, -1)
        pieces.extend((np.where(known & applicable, value, 0.).reshape(shape),
                       known.reshape(shape).astype(np.float32), applicable.reshape(shape).astype(np.float32)))
    pieces.append(np.where(present, obs['candidate_unknown'], False)[..., None].astype(np.float32))
    return np.concatenate(pieces, -1)


def fixed_action_context_numpy(obs, width=64):
    """Host-side prefill override, matching the C2 dynamics bridge."""
    present = np.asarray(obs['candidate_valid'], bool)
    values = semantic_descriptor_numpy(obs)
    values = np.sign(values) * np.log1p(np.abs(values))
    source = np.arange(values.shape[-1], dtype=np.uint32)
    bucket = (source * np.uint32(2654435761) + np.uint32(2246822519)) % width
    signs = np.where(((source * np.uint32(3266489917)) >> 31) & 1, -1., 1.).astype(np.float32)
    matrix = np.eye(width, dtype=np.float32)[bucket] * signs[:, None]
    matrix /= np.sqrt(np.maximum(np.abs(matrix).sum(0), 1.))[None]
    return (values @ matrix) * present[..., None]


def descriptor_tiebreak(obs):
    """Compute the physical keys once for repeated masked selection."""
    values = semantic_descriptor(obs)
    bits = jax.lax.bitcast_convert_type(values, jnp.uint32)
    columns = jnp.arange(values.shape[-1], dtype=jnp.uint32) + 1
    first = jnp.sum((bits ^ (bits >> 16)) * (columns * jnp.uint32(2654435761)), -1)
    second = jnp.sum((bits ^ (bits >> 13)) * (columns * jnp.uint32(2246822519)), -1)
    return first, second


def semantic_argmax(logits, obs, keys=None):
    """Resolve exact score ties by physical descriptor hashes, never IDs/slots.

    Hash collisions or truly indistinguishable descriptors remain explicit
    unresolved ties. The host must reject those before submitting an action.
    """
    valid = jnp.asarray(obs['candidate_valid'], bool)
    scores = jnp.where(valid, logits, -jnp.inf)
    tied = valid & (scores == jnp.max(scores, -1, keepdims=True))
    first, second = descriptor_tiebreak(obs) if keys is None else keys
    largest = jnp.uint32(4294967295)
    first_min = jnp.min(jnp.where(tied, first, largest), -1, keepdims=True)
    tied = tied & (first == first_min)
    second_min = jnp.min(jnp.where(tied, second, largest), -1, keepdims=True)
    tied = tied & (second == second_min)
    return (jnp.argmax(tied, -1).astype(jnp.int32),
            jnp.sum(tied, -1) != 1)


class SemanticCandidateEncoder(nj.Module):
    units: int = 128

    def __call__(self, obs):
        present = jnp.asarray(obs['candidate_valid'], bool)
        values = semantic_descriptor(obs)
        x = jnp.sign(values) * jnp.log1p(jnp.abs(values))
        for index in range(2):
            x = jax.nn.silu(self.sub(f'layer{index}', nn.Linear, self.units)(nn.cast(x)))
        return jnp.where(present[..., None], x, 0.)


class SetCandidateScorer(nj.Module):
    units: int = 128

    def __call__(self, belief, candidates, valid):
        belief = jnp.asarray(belief, jnp.float32)
        state = jnp.broadcast_to(belief[..., None, :],
                                  (*candidates.shape[:-1], belief.shape[-1]))
        x = jnp.concatenate((state, candidates), -1)
        for index in range(2):
            x = jax.nn.silu(self.sub(f'layer{index}', nn.Linear, self.units)(nn.cast(x)))
        heads = self.sub('heads', nn.Linear, 3)(nn.cast(x)).astype(jnp.float32)
        return dict(logits=jnp.where(valid, heads[..., 0], -1e30),
                    value=jnp.where(valid, heads[..., 1], 0.),
                    uncertainty=jnp.where(valid, jax.nn.softplus(heads[..., 2]) + 1e-3, 0.),
                    has_valid=jnp.any(valid, -1))


class SemanticSetPolicy(nj.Module):
    units: int = 128
    direct_score: bool = False

    def encode_candidates(self, obs):
        return self.sub('candidates', SemanticCandidateEncoder, units=self.units)(obs)

    def __call__(self, belief, obs):
        candidates = obs.get('_d1_encoded')
        if candidates is None:
            candidates = self.encode_candidates(obs)
        valid = jnp.asarray(obs['candidate_valid'], bool)
        result = self.sub('scorer', SetCandidateScorer, units=self.units)(belief, candidates, valid)
        if self.direct_score:
            # A zero-start linear readout lets sparse BC gradients distinguish
            # plans directly. Share it across robots, slots and imagined menus.
            x = candidates.astype(jnp.float32)
            x *= jax.lax.rsqrt(jnp.mean(x*x, -1, keepdims=True) + 1e-5)
            delta = self.sub('semantic_score', nn.Linear, 1, bias=False, outscale=0.)(
                nn.cast(x))[...,0].astype(jnp.float32)
            result['logits'] += jnp.where(valid, delta, 0.)
        return result
