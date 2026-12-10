"""Ninjax condition-effect head over the [E,R,10,3] feasibility tensor.

The main branch predicts c_{t+1} from z_{t+1}.  The delta branch predicts the
0/1 condition change from [z_t, phi(a_t), z_{t+1}].  Entity embeddings are
indexed by stable entity ids carried in the replay, never by tensor row
position.
"""
import jax.numpy as jnp
import ninjax as nj
import embodied.jax.nets as nn

from .condition_effect_targets import CONDITION_SHAPE, E_TABLE


E_MAX, R_MAX, SKILLS, CHANNELS = CONDITION_SHAPE


class ConditionEffectHead(nj.Module):
    units: int = 256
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
            entity_ids = jnp.arange(E_MAX)
        entity = self.sub('emb_entity', nn.Embed, E_TABLE, self.embed)(
            jnp.asarray(entity_ids))
        robot = self.sub('emb_robot', nn.Embed, R_MAX, self.embed)(
            jnp.arange(R_MAX))
        skill = self.sub('emb_skill', nn.Embed, SKILLS, self.embed)(
            jnp.arange(SKILLS))
        channel = self.sub('emb_channel', nn.Embed, CHANNELS, self.embed)(
            jnp.arange(CHANNELS))
        cell = (entity[..., :, None, None, None, :] +
                robot[None, :, None, None, :] +
                skill[None, None, :, None, :] +
                channel[None, None, None, :, :])
        return self.sub('cell', nn.Linear, self.units)(cell)

    def __call__(self, feat, entity_ids=None):
        base = self.sub('base', nn.MLP, self.layers, self.units,
                        **dict(act=self.act, norm=self.norm))(self._latent(feat))
        cell = self._cell(entity_ids)
        # Support both [B,T,...] replay states and flattened imagination steps.
        return jnp.einsum('...d,...erksd->...erks', base, cell)

    def delta(self, prev_feat, action, next_feat, entity_ids=None):
        x = jnp.concatenate(
            [self._latent(prev_feat), jnp.asarray(action),
             self._latent(next_feat)], -1)
        base = self.sub('delta_base', nn.MLP, self.layers, self.units,
                        **dict(act=self.act, norm=self.norm))(x)
        cell = self.sub('delta_cell', nn.Linear, self.units)(
            self._cell(entity_ids))
        return jnp.einsum('btd,bterksd->bterks', base, cell)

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
            jnp.where(mask, weight, 0.0), axis=(2, 3, 4, 5))
        numer = jnp.sum(
            jnp.where(mask, weight * cell, 0.0), axis=(2, 3, 4, 5))
        return numer / jnp.maximum(denom, 1.0)

    def loss(self, feat, obs, action=None):
        target = jnp.asarray(obs['condition_target'], jnp.float32)
        mask = jnp.asarray(obs['condition_mask'], bool)
        entities = obs.get('condition_entity_id') if hasattr(obs, 'get') else None
        batch, length = target.shape[:2]
        main = jnp.zeros((batch, length), jnp.float32)
        delta = jnp.zeros((batch, length), jnp.float32)
        if length < 2:
            return main, delta, {
                'condition/loss': main.mean(),
                'condition/delta_loss': delta.mean(),
            }
        next_ids = None if entities is None else entities[:, 1:]
        main_logits = self(feat, entities)[:, 1:]
        changed = target[:, 1:] != target[:, :-1]
        transition = jnp.where(changed, self.transition_weight, 1.0)
        main_step = self._masked_focal(
            main_logits, target[:, 1:], mask[:, 1:], transition,
            jnp.arange(CHANNELS))
        main = jnp.concatenate([jnp.zeros((batch, 1)), main_step], 1)
        if action is None:
            action = jnp.zeros((batch, length - 1, 0), jnp.float32)
        prev_feat = {key: value[:, :-1] for key, value in feat.items()}
        next_feat = {key: value[:, 1:] for key, value in feat.items()}
        delta_logits = self.delta(
            prev_feat, action[:, :-1], next_feat, next_ids)
        delta_step = self._masked_focal(
            delta_logits, changed.astype(jnp.float32),
            mask[:, 1:] & mask[:, :-1], jnp.ones_like(changed, jnp.float32),
            jnp.zeros_like(changed, jnp.int32))
        delta = jnp.concatenate([jnp.zeros((batch, 1)), delta_step], 1)
        metrics = {
            'condition/loss': main.mean(),
            'condition/delta_loss': delta.mean(),
            'condition/known_cells': jnp.sum(mask),
            'condition/transition_cells': jnp.sum(mask[:, 1:] & changed),
        }
        return main, delta, metrics


def jax_sigmoid(value):
    import jax
    return jax.nn.sigmoid(value)
