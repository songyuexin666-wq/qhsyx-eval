"""Ninjax condition-effect head over the [E,R,10,3] feasibility tensor.

The main branch predicts c_{t+1} from z_{t+1}.  The delta branch predicts the
0->1 unlock indicator from [z_t, phi(a_t), z_{t+1}].  Entity embeddings are
indexed by portable semantic query IDs; separate episode-scoped IDs
pair transitions. No row or menu position enters these embeddings.
"""
import jax.numpy as jnp
import ninjax as nj
import embodied.jax.nets as nn

from .condition_effect_targets import CONDITION_SHAPE, E_TABLE


E_MAX, R_MAX, SKILLS, CHANNELS = CONDITION_SHAPE


class ConditionEffectHead(nj.Module):
    units: int = 64
    embed: int = 16
    layers: int = 2
    norm: str = 'rms'
    act: str = 'silu'
    gamma: float = 2.0
    transition_weight: float = 4.0

    def _latent(self, feat):
        deter = nn.cast(feat['deter'])
        stoch = nn.cast(feat['stoch']).reshape((*deter.shape[:-1], -1))
        return jnp.concatenate([deter, stoch], -1)

    def _cell(self, entity_ids):
        if entity_ids is None:
            raise ValueError("semantic query IDs are required; row-position fallback is forbidden")
        entity = self.sub('emb_entity', nn.Embed, E_TABLE, self.embed)(
            jnp.asarray(entity_ids) % E_TABLE)
        # Full identity bits prevent deterministic aliasing of embedding buckets.
        bits = ((jnp.asarray(entity_ids, jnp.uint32)[..., None]
                 >> jnp.arange(31, dtype=jnp.uint32)) & 1).astype(jnp.float32)
        entity = entity + self.sub('semantic_identity', nn.Linear, self.embed)(nn.cast(2 * bits - 1))
        robot = self.sub('emb_robot', nn.Embed, R_MAX, self.embed)(
            jnp.arange(R_MAX))
        skill = self.sub('emb_skill', nn.Embed, SKILLS, self.embed)(
            jnp.arange(SKILLS))
        channel = self.sub('emb_channel', nn.Embed, CHANNELS, self.embed)(
            jnp.arange(CHANNELS))
        parts = jnp.broadcast_arrays(
            entity[..., :, None, None, None, :],
            robot[None, :, None, None, :],
            skill[None, None, :, None, :],
            channel[None, None, None, :, :])
        return jnp.concatenate(parts, -1)

    def _joint(self, state, cells, name):
        # This is a joint MLP over latent and separate entity/robot/skill/channel
        # embeddings, not an unscaled low-rank dot product of summed embeddings.
        prefix = jnp.broadcast_shapes(state.shape[:-1], cells.shape[:-5])
        shape = (*prefix, *cells.shape[-5:-1])
        state = jnp.broadcast_to(state[..., None, None, None, None, :], (*shape, state.shape[-1]))
        cells = jnp.broadcast_to(cells, (*shape, cells.shape[-1]))
        value = jnp.concatenate([state, cells], -1)
        value = self.sub(name + '_joint', nn.MLP, self.layers, self.units,
                         **dict(act=self.act, norm=self.norm))(value)
        return self.sub(name + '_out', nn.Linear, 1, outscale=0.1)(value)[..., 0]

    def __call__(self, feat, entity_ids=None):
        base = self.sub('base', nn.Linear, self.units)(self._latent(feat))
        return self._joint(base, self._cell(entity_ids), 'condition')

    def delta(self, prev_feat, action, next_feat, entity_ids=None):
        value = jnp.concatenate([self._latent(prev_feat), nn.cast(action),
                                 self._latent(next_feat)], -1)
        base = self.sub('delta_base', nn.Linear, self.units)(value)
        return self._joint(base, self._cell(entity_ids), 'delta')

    def _masked_focal(self, logits, target, mask, weight, channel):
        positive = target > 0.5
        weights = mask.astype(jnp.float32)
        pos = jnp.sum(weights * positive, axis=(0, 1, 2, 3, 4))
        neg = jnp.sum(weights * (~positive), axis=(0, 1, 2, 3, 4))
        both = (pos > 0) & (neg > 0)
        alpha_pos = jnp.where(both, neg / jnp.maximum(pos + neg, 1.0), 0.5)
        alpha_neg = 1.0 - alpha_pos
        alpha = jnp.where(
            positive,
            alpha_pos[None, None, None, None, None, :],
            alpha_neg[None, None, None, None, None, :])
        probability = jax_sigmoid(logits)
        pt = jnp.where(positive, probability, 1.0 - probability)
        bce = jnp.where(positive, jnp.logaddexp(0.0, -logits),
                        jnp.logaddexp(0.0, logits))
        cell = alpha * jnp.power(1.0 - pt, self.gamma) * bce
        denom = jnp.sum(
            mask.astype(jnp.float32), axis=(2, 3, 4, 5))
        numer = jnp.sum(
            jnp.where(mask, weight * cell, 0.0), axis=(2, 3, 4, 5))
        return numer / jnp.maximum(denom, 1.0)

    def loss(self, feat, obs, action=None):
        target = jnp.asarray(obs['condition_target'], jnp.float32)
        mask = jnp.asarray(obs['condition_mask'], bool)
        entities = obs.get('condition_entity_id') if hasattr(obs, 'get') else None
        if entities is None:
            raise ValueError('episode-scoped entity IDs are required for transition pairing')
        batch, length = target.shape[:2]
        main = jnp.zeros((batch, length), jnp.float32)
        delta = jnp.zeros((batch, length), jnp.float32)
        if length < 2:
            return main, delta, {
                'condition/loss': main.mean(),
                'condition/delta_loss': delta.mean(),
            }
        semantic_ids = obs.get('condition_query_id', entities)
        next_ids = None if semantic_ids is None else semantic_ids[:, 1:]
        main_logits = self(feat, semantic_ids)[:, 1:]
        # Compare the same entity, never adjacent row positions. Zero is padding.
        match = ((entities[:, 1:, :, None] == entities[:, :-1, None, :])
                 & (entities[:, 1:, :, None] != 0))
        index = jnp.argmax(match, axis=-1)
        gather = index[..., None, None, None]
        previous_target = jnp.take_along_axis(target[:, :-1], gather, axis=2)
        previous_mask = jnp.take_along_axis(mask[:, :-1], gather, axis=2)
        previous_mask &= jnp.any(match, -1)[..., None, None, None]
        pair_mask = previous_mask & mask[:, 1:]
        if 'is_first' in obs:
            pair_mask &= (~jnp.asarray(obs['is_first'][:, 1:], bool))[..., None, None, None, None]
        unlock = (previous_target < 0.5) & (target[:, 1:] > 0.5) & pair_mask
        event_step = jnp.any(unlock, axis=(2, 3, 4, 5), keepdims=True)
        transition = jnp.where(event_step, self.transition_weight, 1.0)
        main_step = self._masked_focal(
            main_logits, target[:, 1:], mask[:, 1:], transition,
            jnp.arange(CHANNELS))
        main = jnp.concatenate([jnp.zeros((batch, 1)), main_step], 1)
        if action is None:
            action = jnp.zeros((batch, length, 0), jnp.float32)
        prev_feat = {key: value[:, :-1] for key, value in feat.items()}
        next_feat = {key: value[:, 1:] for key, value in feat.items()}
        delta_logits = self.delta(
            prev_feat, action[:, 1:], next_feat, next_ids)
        delta_step = self._masked_focal(
            delta_logits, unlock.astype(jnp.float32),
            pair_mask, transition, jnp.zeros_like(unlock, jnp.int32))
        delta = jnp.concatenate([jnp.zeros((batch, 1)), delta_step], 1)
        metrics = {
            'condition/loss': main.mean(),
            'condition/delta_loss': delta.mean(),
            'condition/known_cells': jnp.sum(mask),
            'condition/transition_cells': jnp.sum(unlock),
        }
        return main, delta, metrics


def jax_sigmoid(value):
    import jax
    return jax.nn.sigmoid(value)
