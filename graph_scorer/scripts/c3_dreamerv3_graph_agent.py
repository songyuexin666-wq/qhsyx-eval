"""C3 heterograph world model on the pinned DreamerV3 learner.

Joint plans remain the only environment action. The RSSM transition also gets
the selected plan's observed physical descriptor, so slot reuse across states
cannot silently change the action meaning seen by the dynamics model.
"""
import math
import numpy as np

import elements
import jax
import jax.numpy as jnp
import ninjax as nj
import embodied.jax
import embodied.jax.nets as nn
from dreamerv3.agent import (
    Agent as UpstreamAgent, concat, f32, imag_loss, isimage, prefix,
    repl_loss, sample, sg)
from dreamerv3.rssm import Decoder, RSSM as UpstreamRSSM
from c3_semantic_set import (
    SET_KEYS, VALUE_GROUPS, SemanticCandidateEncoder, SetCandidateScorer, SemanticSetPolicy,
    fixed_action_context, semantic_descriptor, semantic_argmax, descriptor_tiebreak)
from graph_scorer.c3.world_model.condition_effect_ninjax import (
    ConditionEffectHead as ConditionEffectNinjaxHead)

# Must match the numeric suffix emitted by world_model.raw_graph. Keep this
# module importable in the JAX-only learner environment.
from c3_condition_effect import (
    NSR_MODEL_SCHEMA, NSR_BASE_KEYS, NEXT_KEYS, ConditionEffectHead,
    condition_effect_loss, graph_condition_inputs,
    imagined_template_pool)
from c3_feasibility_reasoner import DifferentiableFeasibilityReasoner
from c3_empirical import decision_reliability
from c3_nsr_policy import (risk_adjusted_return, condition_summary, legal_shortlist,
                           COOPERATION_SCHEMA)
from c3_d1_scoring import calibrated_scores, ready_controls, fast_shortlist
from c3_nsr_baselines import BlackBoxFeasibilityHead, covered_future_target
from c3_empirical import (KB_MODEL_SCHEMA,KB_KEYS,EXEC_KEYS,ExecutionResidualHead,
    candidate_kb,execution_success_loss,empirical_training_mask)

SKILL_STATE_WIDTH = 26
GRAPH_NODE_WIDTH = 70
PLAN_ROBOTS = 3
PLAN_SKILLS = 8
PLAN_SKILL_OFFSET = 4
GOTO_SKILL_INDEX = 1
INTERACTION_SKILL_BEGIN = 2


def teacher_plan_distribution(candidates, observed_valid, target_plan):
    """Turn one demonstrated plan into a graded distribution over legal plans.

    Plans are equivalent when their robot-specific interaction skills and
    interaction targets match and they use the same number of robots for GOTO.
    This intentionally ignores which frontier a supporting robot explores.
    Plans that preserve the demonstrated interaction but use less exploration
    remain acceptable with lower weight; every other legal plan gets a small
    floor instead of being treated as categorically wrong.
    """
    observed_valid = jnp.asarray(observed_valid, bool)
    target_plan = jnp.asarray(target_plan, jnp.int32)
    candidates = jnp.asarray(candidates, jnp.float32)
    plans = observed_valid.shape[-1]
    prefix_shape = observed_valid.shape[:-1]
    if target_plan.shape != prefix_shape or candidates.shape[:-1] != prefix_shape:
        raise ValueError(dict(
            candidates=candidates.shape, observed_valid=observed_valid.shape,
            target_plan=target_plan.shape))
    packed = plans * PLAN_ROBOTS
    if candidates.shape[-1] % packed:
        raise ValueError(
            f'candidate width {candidates.shape[-1]} is not divisible by {packed}')
    control_width = candidates.shape[-1] // packed
    if control_width < PLAN_SKILL_OFFSET + PLAN_SKILLS:
        raise ValueError(f'candidate control width is too small: {control_width}')
    controls = candidates.reshape(
        (*prefix_shape, plans, PLAN_ROBOTS, control_width))
    safe_target = jnp.clip(target_plan, 0, plans - 1)
    selected = jnp.take_along_axis(
        controls, safe_target[..., None, None, None], axis=-3).squeeze(-3)

    skill_begin = PLAN_SKILL_OFFSET
    interaction_begin = skill_begin + INTERACTION_SKILL_BEGIN
    interaction_end = skill_begin + PLAN_SKILLS
    interaction = controls[..., interaction_begin:interaction_end] > .5
    selected_interaction = selected[..., interaction_begin:interaction_end] > .5
    same_skills = jnp.all(
        interaction == selected_interaction[..., None, :, :], axis=(-1, -2))
    interaction_active = jnp.any(interaction, axis=-1)
    selected_active = jnp.any(selected_interaction, axis=-1)
    target_valid = controls[..., 1] > .5
    selected_target_valid = selected[..., 1] > .5
    target_index = controls[..., 0].astype(jnp.int32)
    selected_target_index = selected[..., 0].astype(jnp.int32)
    same_targets = jnp.all(
        ~interaction_active | (
            target_valid & selected_target_valid[..., None, :]
            & (target_index == selected_target_index[..., None, :])), axis=-1)
    same_interaction = same_skills & same_targets

    goto_column = skill_begin + GOTO_SKILL_INDEX
    goto_count = (controls[..., goto_column] > .5).sum(-1)
    selected_goto_count = (selected[..., goto_column] > .5).sum(-1)
    same_support = goto_count == selected_goto_count[..., None]
    exact = jax.nn.one_hot(safe_target, plans, dtype=bool)
    weights = jnp.where(
        same_interaction & same_support, 1.0,
        jnp.where(same_interaction, 0.35, 0.02))
    weights = jnp.where(exact, 1.0, weights)
    weights = jnp.where(observed_valid, weights, 0.0)
    return weights / jnp.maximum(weights.sum(-1, keepdims=True), 1e-8)


def teacher_behavior_cloning(
        logits, observed_valid, target_plan, teacher_mask, is_last,
        candidates=None, target_distribution=None, *, row_weight=None, row_weights=None,
        semantic_group=None):
    """Masked teacher cross entropy, normalized over usable teacher rows.

    The inputs are all aligned to the same observation time step. Invalid or
    terminal teacher rows never contribute a gradient, but remain visible via
    ``bc/valid_teacher_fraction`` so corrupt Replay cannot silently look healthy.
    """
    logits = jnp.asarray(logits, jnp.float32)
    observed_valid = jnp.asarray(observed_valid, bool)
    target_plan = jnp.asarray(target_plan, jnp.int32)
    teacher_mask = jnp.asarray(teacher_mask, bool)
    is_last = jnp.asarray(is_last, bool)
    if (observed_valid.shape != logits.shape
            or target_plan.shape != logits.shape[:-1]
            or teacher_mask.shape != target_plan.shape
            or is_last.shape != target_plan.shape):
        raise ValueError(dict(
            logits=logits.shape, observed_valid=observed_valid.shape,
            target_plan=target_plan.shape, teacher_mask=teacher_mask.shape,
            is_last=is_last.shape))

    plans = logits.shape[-1]
    requested = teacher_mask & ~is_last
    in_range = (target_plan >= 0) & (target_plan < plans)
    safe_target = jnp.clip(target_plan, 0, plans - 1)
    target_valid = jnp.take_along_axis(
        observed_valid, safe_target[..., None], axis=-1)[..., 0]
    usable = requested & in_range & target_valid

    masked_logits = jnp.where(observed_valid, logits, -1e30)
    log_probability = jax.nn.log_softmax(masked_logits, axis=-1)
    if target_distribution is not None:
        target_distribution=jnp.asarray(target_distribution,jnp.float32)
        if target_distribution.shape!=logits.shape:
            raise ValueError('teacher target distribution shape mismatch')
    elif candidates is None:
        target_distribution = jax.nn.one_hot(
            safe_target, plans, dtype=jnp.float32)
    else:
        target_distribution = teacher_plan_distribution(
            candidates, observed_valid, target_plan)
    nll = -(target_distribution * log_probability).sum(-1)
    group_metrics = {}
    if semantic_group is not None:
        # Train the probability of the whole matching set, leaving a quarter
        # of the original CE for demonstrated teammate coordination.
        group = semantic_group & observed_valid
        supervised = usable & jnp.take_along_axis(group, safe_target[..., None], -1)[...,0]
        logmass = jax.scipy.special.logsumexp(jnp.where(group, log_probability, -1e30), -1)
        nll = jnp.where(supervised, .25*nll - .75*logmass, nll)
        best = jnp.max(jnp.where(group, masked_logits, -1e30), -1)
        other = jnp.max(jnp.where(observed_valid & ~group, masked_logits, -1e30), -1)
        # BC optimizes group mass, but greedy execution compares individual
        # candidates. Focus the extra gradient on the strongest competitor.
        # A tied max distributes its gradient without choosing by slot number.
        ranked = supervised & (observed_valid & ~group).any(-1)
        gap = jnp.where(ranked, best - other, 0.)
        margin_loss = jnp.where(ranked, jax.nn.relu(.2 - gap), 0.)
        nll += .5 * margin_loss
        group_metrics = {'bc/group_hits': (supervised & (best > other)).sum().astype(jnp.float32),
                         'bc/group_count': supervised.sum().astype(jnp.float32),
                         'bc/rank_rows': ranked.sum().astype(jnp.float32),
                         'bc/rank_hits': (ranked & (gap > 0)).sum().astype(jnp.float32),
                         'bc/rank_gap_sum': gap.sum(),
                         'bc/rank_loss_sum': margin_loss.sum()}
    teacher_count = requested.astype(jnp.float32).sum()
    usable_count = usable.astype(jnp.float32).sum()
    denominator = jnp.maximum(usable_count, 1.)
    if row_weights is not None:
        if row_weight is not None:
            raise ValueError('duplicate BC weight arguments')
        row_weight = jnp.asarray(row_weights, jnp.float32)
    # GraphAgent.loss reduces every per-row loss with mean(). Rescale here so
    # the resulting scalar is a teacher-row mean, independent of batch mix.
    weights = usable.astype(jnp.float32)
    if row_weight is not None:
        if row_weight.shape != usable.shape:
            raise ValueError('BC weight shape differs from teacher rows')
        weights = jnp.where(usable, jnp.maximum(row_weight, 0.), 0.)
    loss = nll * weights * (target_plan.size / jnp.maximum(weights.sum(), 1.))
    prediction = jnp.argmax(masked_logits, axis=-1).astype(jnp.int32)
    accuracy = (
        ((prediction == target_plan) & usable).astype(jnp.float32).sum()
        / denominator)
    prediction_score = jnp.take_along_axis(
        target_distribution, prediction[..., None], axis=-1)[..., 0]
    best_score = target_distribution.max(-1)
    class_accuracy = (
        ((prediction_score >= best_score - 1e-6) & usable)
        .astype(jnp.float32).sum() / denominator)
    target_entropy = (-(target_distribution * jnp.log(jnp.maximum(
        target_distribution, 1e-8))).sum(-1) * usable).sum() / denominator
    exact_prob = jnp.take_along_axis(jnp.exp(log_probability), safe_target[..., None], -1)[..., 0]
    metrics = {
        'bc/teacher_probability': (exact_prob * usable).sum() / denominator,
        'bc/loss': loss.mean(),
        'bc/teacher_count': teacher_count,
        'bc/usable_count': usable_count,
        'bc/accuracy': accuracy,
        'bc/class_accuracy': class_accuracy,
        'bc/target_entropy': target_entropy,
        'bc/valid_teacher_fraction': (
            usable_count / jnp.maximum(teacher_count, 1.)),
    }
    metrics.update(group_metrics)
    return loss, metrics

class GraphEncoder(nj.Module):
    units: int = 64
    layers: int = 3
    state_only: bool = False

    def __init__(self, obs_space):
        self.spaces = obs_space
        self.nodes = obs_space['graphmask'].shape[0]
        self.edges = obs_space['edgemask'].shape[0]
        self.plans = 0 if self.state_only else obs_space['candidatevalid'].shape[0]
        self.node_width = obs_space['graphnodes'].shape[0] // self.nodes
        if (obs_space['graphnodes'].shape[0] != self.nodes * GRAPH_NODE_WIDTH
                or self.node_width != GRAPH_NODE_WIDTH):
            raise ValueError(
                f'C3 graph-node ABI requires width {GRAPH_NODE_WIDTH}; '
                f'got {self.node_width}. Old replay and checkpoints need '
                'their original release.')
        self.edge_width = obs_space['graphedges'].shape[0] // self.edges
        self.action_width = (0 if self.state_only else
            obs_space['candidates'].shape[0] // (self.plans * 3))

    @property
    def entry_space(self): return {}

    def initial(self, batch_size): return {}

    def truncate(self, entries, carry=None): return {}

    def __call__(self, carry, obs, reset, training, single=False):
        shape = reset.shape
        batch = math.prod(shape)
        cast = lambda x: jnp.asarray(x, jnp.float32)
        nodes = cast(obs['graphnodes']).reshape(batch, self.nodes, self.node_width)
        mask = cast(obs['graphmask']).reshape(batch, self.nodes)
        types = obs['graphtypes'].reshape(batch, self.nodes).astype(jnp.int32)
        edges = cast(obs['graphedges']).reshape(batch, self.edges, self.edge_width)
        edge_mask = cast(obs['edgemask']).reshape(batch, self.edges)
        source = edges[:, :, 0].astype(jnp.int32)
        target = edges[:, :, 1].astype(jnp.int32)
        relation = edges[:, :, 2].astype(jnp.int32)
        symlog = lambda x: jnp.sign(x) * jnp.log1p(jnp.abs(x))
        linear = lambda name, value, width=self.units: self.sub(
            name, nn.Linear, width)(nn.cast(value))
        x = linear('node', jnp.concatenate([
            symlog(nodes), jax.nn.one_hot(types, 9)], -1))
        x = jax.nn.silu(x) * mask[:, :, None]
        edge_input = jnp.concatenate([
            symlog(edges[:, :, 3:]), jax.nn.one_hot(relation, 64)], -1)
        gather = lambda data, index: jax.vmap(lambda a, i: a[i])(data, index)
        segment_sum = jax.vmap(lambda a, i: jax.ops.segment_sum(a, i, self.nodes))
        segment_max = jax.vmap(lambda a, i: jax.ops.segment_max(a, i, self.nodes))
        for layer in range(self.layers):
            q = linear(f'q{layer}', x)
            k = linear(f'k{layer}', x)
            v = linear(f'v{layer}', x)
            edge_value = linear(f'e{layer}', edge_input)
            score = (gather(q, target) * (gather(k, source) + edge_value)).sum(-1)
            score = score / math.sqrt(self.units)
            score = jnp.where(edge_mask > 0, score, -1e30)
            maximum = gather(segment_max(score, target), target)
            weight = jnp.exp(score - maximum) * edge_mask
            weight = weight / (gather(segment_sum(weight, target), target) + 1e-8)
            message = segment_sum(
                (gather(v, source) + edge_value) * weight[:, :, None], target)
            delta = linear(f'out{layer}', jax.nn.silu(message))
            x = self.sub(f'norm{layer}', nn.Norm, 'rms')(
                nn.cast(x + delta)) * mask[:, :, None]
        pooled = []
        for kind in range(9):
            active = mask * (types == kind)
            pooled.append((x * active[:, :, None]).sum(1) /
                          (active.sum(1)[:, None] + 1e-8))
        if self.state_only:
            token = jnp.concatenate([
                x[:, :3].reshape(batch, -1), *pooled,
                cast(obs['frameage']).reshape(batch, -1)], -1)
            token = jax.nn.silu(linear('output', token, self.units * 4))
            return carry, {}, token.reshape((*shape, -1))
        plans = cast(obs['candidates']).reshape(
            batch, self.plans, 3, self.action_width)
        target_index = plans[:, :, :, 0].reshape(batch, -1).astype(jnp.int32)
        task_index = plans[:, :, :, 2].reshape(batch, -1).astype(jnp.int32)
        target_tokens = gather(x, target_index).reshape(
            batch, self.plans, 3, self.units) * plans[:, :, :, 1:2]
        task_tokens = gather(x, task_index).reshape(
            batch, self.plans, 3, self.units) * plans[:, :, :, 3:4]
        robot_tokens = jnp.broadcast_to(x[:, None, :3, :], target_tokens.shape)
        controls = jnp.concatenate([
            robot_tokens, target_tokens, task_tokens, symlog(plans[:, :, :, 4:])], -1)
        controls = jax.nn.silu(linear('control', controls))
        joint = linear('joint', controls.reshape(batch, self.plans, -1))
        valid = cast(obs['candidatevalid']).reshape(batch, self.plans)
        joint = joint * valid[:, :, None]
        token = jnp.concatenate([
            x[:, :3].reshape(batch, -1), *pooled, joint.reshape(batch, -1),
            valid, cast(obs['frameage']).reshape(batch, -1)], -1)
        token = jax.nn.silu(linear('output', token, self.units * 4))
        return carry, {}, token.reshape((*shape, -1))


class GraphDecoder(Decoder):
    """Bernoulli masks and active-node weighted continuous reconstruction."""
    units: int = 1024
    norm: str = 'rms'
    act: str = 'gelu'
    outscale: float = 1.0
    depth: int = 64
    mults: tuple = (2, 3, 4, 4)
    layers: int = 3
    kernel: int = 5
    symlog: bool = True
    bspace: int = 8
    outer: bool = False
    strided: bool = False
    candidate_head: bool = True
    graph_rank: int = 0

    def _hidden(self, feat, bshape):
        inp = [nn.cast(feat[k]) for k in ('stoch', 'deter')]
        inp = [x.reshape((math.prod(bshape), -1)) for x in inp]
        inp = jnp.concatenate(inp, -1)
        kw = dict(**self.kw, act=self.act, norm=self.norm)
        x = self.sub('mlp', nn.MLP, self.layers, self.units, **kw)(inp)
        return x.reshape((*bshape, *x.shape[1:]))

    def candidate_logits(self, feat, bdims):
        if not self.candidate_head:
            raise ValueError('semantic_action_v2 has no slot-validity prediction head')
        x = self._hidden(feat, feat['deter'].shape[:bdims])
        shape = self.obs_space['candidatevalid'].shape
        return self.sub('candidatevalid_logit', nn.Linear, shape,
                        **dict(**self.kw, outscale=self.outscale))(x)

    def __call__(self, carry, feat, reset, training, single=False):
        x = self._hidden(feat, reset.shape)
        heads = {}
        for key in ('graphnodes', 'frameage'):
            shape = self.obs_space[key].shape
            hidden = x
            if key == 'graphnodes' and self.graph_rank:
                # Ninjax Tree strips underscores when sorting optimizer keys.
                # Keep the ordering identical before and after normalization.
                hidden = self.sub('nodeprojection', nn.Linear, self.graph_rank)(x)
            pred = self.sub(f'{key}_pred', nn.Linear, shape,
                            **dict(**self.kw, outscale=self.outscale))(hidden)
            output = embodied.jax.outs.MSE(
                pred, nn.symlog if self.symlog else None)
            heads[key] = embodied.jax.outs.Agg(output, len(shape), jnp.mean)
        graph_shape = self.obs_space['graphmask'].shape
        graph_logit = self.sub('graphmask_logit', nn.Linear, graph_shape,
                               **dict(**self.kw, outscale=self.outscale))(x)
        heads['graphmask'] = embodied.jax.outs.Agg(
            embodied.jax.outs.Binary(graph_logit), len(graph_shape), jnp.mean)
        if self.candidate_head:
            candidate_shape = self.obs_space['candidatevalid'].shape
            candidate_logit = self.sub(
                'candidatevalid_logit', nn.Linear, candidate_shape,
                **dict(**self.kw, outscale=self.outscale))(x)
            heads['candidatevalid'] = embodied.jax.outs.Agg(
                embodied.jax.outs.Binary(candidate_logit), len(candidate_shape), jnp.mean)
        return carry, {}, heads


class SemanticActionRSSM(UpstreamRSSM):
    """RSSM transition conditioned on plan identity and physical semantics."""

    # Ninjax fields are not inherited by its metaclass. Repeat the upstream
    # RSSM field contract so the subclass receives the same configured state.
    deter: int = 4096
    hidden: int = 2048
    stoch: int = 32
    classes: int = 32
    norm: str = 'rms'
    act: str = 'gelu'
    unroll: bool = False
    unimix: float = 0.01
    outscale: float = 1.0
    imglayers: int = 2
    obslayers: int = 1
    dynlayers: int = 1
    absolute: bool = False
    blocks: int = 8
    free_nats: float = 1.0

    def __init__(self, act_space, plans, context_width, **kw):
        super().__init__(act_space, **kw)
        self.plans = int(plans)
        self.context_width = int(context_width)

    def predict_action_contexts(self, feat):
        stoch = feat['stoch'].reshape((*feat['stoch'].shape[:-2], -1))
        x = jnp.concatenate([nn.cast(feat['deter']), nn.cast(stoch)], -1)
        for index in range(2):
            x = self.sub(f'action_context{index}', nn.Linear, self.hidden,
                         **self.kw)(x)
            x = nn.act(self.act)(self.sub(
                f'action_context{index}norm', nn.Norm, self.norm)(x))
        x = self.sub('action_context_out', nn.Linear,
                     self.plans * self.context_width,
                     **dict(**self.kw, outscale=self.outscale))(x)
        return x.reshape((*x.shape[:-1], self.plans, self.context_width))

    def _action_embedding(self, carry, action):
        identity = nn.DictConcat(self.act_space, 1)(action)
        if '_semantic' in action:
            semantic = nn.cast(action['_semantic'])
        else:
            menu = self.predict_action_contexts(carry)
            onehot = jax.nn.one_hot(
                action['plan'].astype(jnp.int32), self.plans, dtype=menu.dtype)
            semantic = (menu * onehot[..., None]).sum(-2)
        return jnp.concatenate([identity, semantic], -1)

    def _observe(self, carry, tokens, action, reset, training):
        deter, stoch, action = nn.mask(
            (carry['deter'], carry['stoch'], action), ~reset)
        previous = dict(deter=deter, stoch=stoch)
        action = nn.mask(self._action_embedding(previous, action), ~reset)
        deter = self._core(deter, stoch, action)
        tokens = tokens.reshape((*deter.shape[:-1], -1))
        x = tokens if self.absolute else jnp.concatenate([deter, tokens], -1)
        for index in range(self.obslayers):
            x = self.sub(f'obs{index}', nn.Linear, self.hidden, **self.kw)(x)
            x = nn.act(self.act)(self.sub(
                f'obs{index}norm', nn.Norm, self.norm)(x))
        logit = self._logit('obslogit', x)
        stoch = nn.cast(self._dist(logit).sample(seed=nj.seed()))
        carry = dict(deter=deter, stoch=stoch)
        feat = dict(deter=deter, stoch=stoch, logit=logit)
        entry = dict(deter=deter, stoch=stoch)
        return carry, (entry, feat)

    def imagine(self, carry, policy, length, training, single=False):
        if single:
            action = policy(jax.lax.stop_gradient(carry)) if callable(policy) else policy
            actemb = self._action_embedding(carry, action)
            deter = self._core(carry['deter'], carry['stoch'], actemb)
            logit = self._prior(deter)
            stoch = nn.cast(self._dist(logit).sample(seed=nj.seed()))
            carry = nn.cast(dict(deter=deter, stoch=stoch))
            feat = nn.cast(dict(deter=deter, stoch=stoch, logit=logit))
            return carry, (feat, action)
        unroll = length if self.unroll else 1
        if callable(policy):
            carry, (feat, action) = nj.scan(
                lambda state, _: self.imagine(
                    state, policy, 1, training, single=True),
                nn.cast(carry), (), length, unroll=unroll, axis=1)
        else:
            carry, (feat, action) = nj.scan(
                lambda state, act: self.imagine(
                    state, act, 1, training, single=True),
                nn.cast(carry), nn.cast(policy), length,
                unroll=unroll, axis=1)
        return carry, feat, action


class SemanticActionV2RSSM(SemanticActionRSSM):
    """Learn a joint-action embedding without reading menu identity by default."""
    # Ninjax does not inherit declared module options.
    deter: int = 4096
    hidden: int = 2048
    stoch: int = 32
    classes: int = 32
    norm: str = 'rms'
    act: str = 'gelu'
    unroll: bool = False
    unimix: float = 0.01
    outscale: float = 1.0
    imglayers: int = 2
    obslayers: int = 1
    dynlayers: int = 1
    absolute: bool = False
    blocks: int = 8
    free_nats: float = 1.0
    semantic_units: int = 128
    slot_id_ablation: bool = False

    def _action_embedding(self, carry, action):
        if '_semantic' not in action:
            raise ValueError('semantic_action_v2 requires the selected physical descriptor; '
                             'predicting a slot menu is not a fallback')
        values = jnp.asarray(action['_semantic'], jnp.float32)
        if values.shape[-1] != self.context_width:
            raise ValueError(f'semantic action width {values.shape[-1]} != {self.context_width}')
        x = jnp.sign(values) * jnp.log1p(jnp.abs(values))
        for index in range(2):
            x = self.sub(f'semantic_action{index}', nn.Linear, self.semantic_units,
                         **self.kw)(nn.cast(x))
            x = jax.nn.silu(x)
        if self.slot_id_ablation:
            if 'plan' not in action:
                raise ValueError('slot_id_ablation requires an explicit menu index')
            identity = jax.nn.one_hot(action['plan'].astype(jnp.int32), self.plans, dtype=x.dtype)
            x = jnp.concatenate((x, identity), -1)
        return nn.cast(x)

    def predict_action_contexts(self, feat):
        raise ValueError('semantic_action_v2 never predicts an action pool by slot')


class GraphAgent(UpstreamAgent):
    eval_action_selection = 'argmax_observed_valid'
    def __init__(self, obs_space, act_space, config):
        if 'candidate_semantics' in obs_space:
            raise ValueError('semantic_v2 requires actor_type=semantic_set via '
                             'create_graph_agent; legacy GraphAgent cannot consume this ABI')
        self.teacher_bc_scale = float(getattr(
            config, 'teacher_bc_scale', 0.0))
        if (not math.isfinite(self.teacher_bc_scale)
                or self.teacher_bc_scale < 0):
            raise ValueError(
                'agent.teacher_bc_scale must be a finite non-negative float')
        self.condition_effect_probe = bool(getattr(
            config, 'condition_effect_probe', False))
        self.condition_effect_scale = float(getattr(
            config, 'condition_effect_scale', 0.0))
        self.condition_delta_scale = float(getattr(
            config, 'condition_delta_scale', 0.0))
        if (not math.isfinite(self.condition_effect_scale)
                or self.condition_effect_scale < 0
                or not math.isfinite(self.condition_delta_scale)
                or self.condition_delta_scale < 0):
            raise ValueError(
                'condition scales must be finite non-negative floats')
        self.condition_head_enabled = (
            self.condition_effect_probe and
            (self.condition_effect_scale > 0 or self.condition_delta_scale > 0))
        self.condition_candidate_mask = bool(getattr(
            config, 'condition_candidate_mask', False))
        if self.condition_candidate_mask:
            raise ValueError(
                'condition candidate masking requires actor_type=semantic_set')
        super().__init__(obs_space, act_space, config)
        if set(act_space) != {'plan'}:
            raise ValueError('C3 long-term learner expects one joint-plan action')
        self.plans = obs_space['candidatevalid'].shape[0]
        self.context_width = obs_space['candidatecontext'].shape[0] // self.plans
        self.dyn = SemanticActionRSSM(
            act_space, self.plans, self.context_width,
            **config.dyn[config.dyn.typ], name='dyn')
        exclude = {'reward', 'is_first', 'is_last', 'is_terminal'}
        enc_space = {k: v for k, v in obs_space.items() if k not in exclude}
        self.enc = GraphEncoder(
            enc_space, units=min(config.enc.simple.units, 256),
            layers=3, name='enc')
        decode_keys = {'graphnodes', 'graphmask', 'candidatevalid', 'frameage'}
        dec_space = {k: v for k, v in obs_space.items() if k in decode_keys}
        self.dec = GraphDecoder(dec_space, **config.dec.simple, name='dec')
        modules = [
            self.dyn, self.enc, self.dec, self.rew, self.con, self.pol, self.val]
        if self.condition_head_enabled:
            self.cond = ConditionEffectNinjaxHead(name='cond')
            modules.append(self.cond)
        self.modules = modules
        self.opt = embodied.jax.Optimizer(
            self.modules, self._make_opt(**config.opt), summary_depth=1, name='opt')
        scales = self.config.loss_scales.copy()
        rec = scales.pop('rec')
        scales.update(graphnodes=rec, graphmask=rec, candidatevalid=rec,
                      nodestate=rec, frameage=.1 * rec, actsem=.25 * rec)
        # BC reuses the existing policy head, so enabling it creates no new
        # trainable parameters and old checkpoints remain shape-compatible.
        # Keep the disabled loss graph identical to the pre-BC learner.
        if self.teacher_bc_scale > 0:
            scales['bc'] = self.teacher_bc_scale
        if self.condition_head_enabled:
            scales['condition'] = self.condition_effect_scale
            scales['condition_delta'] = self.condition_delta_scale
        self.scales = scales

    @property
    def ext_space(self):
        spaces = dict(super().ext_space)
        if self.teacher_bc_scale > 0:
            # Replay-only provenance. It is deliberately absent from obs_space
            # and therefore can never enter GraphEncoder or Habitat policy obs.
            spaces['teacher_mask'] = elements.Space(bool)
        if self.condition_effect_probe:
            # Replay-only condition targets.  Target-mode envs deliver them as
            # observations; probe mode adds dummies only when absent.
            from graph_scorer.c3.world_model.condition_effect_probe import probe_spaces
            probe = probe_spaces(
                candidate_capacity=(self.plans
                                    if self.condition_candidate_mask else None))
            # Target-mode envs already deliver these keys as observations.
            # Only add them as model extras when the env did not emit them.
            existing = getattr(self, 'obs_space', {})
            spaces.update({key: value for key, value in probe.items()
                           if key not in existing})
        return spaces

    def init_policy(self, batch_size):
        carry = super().init_policy(batch_size)
        previous = dict(carry[-1])
        previous['_semantic'] = jnp.zeros(
            (batch_size, self.context_width), jnp.float32)
        return (*carry[:-1], previous)

    def init_train(self, batch_size):
        return super().init_policy(batch_size)

    def init_report(self, batch_size):
        return super().init_policy(batch_size)

    def _select_context(self, context, plan):
        context = jnp.asarray(context, jnp.float32).reshape(
            (*plan.shape, self.plans, self.context_width))
        onehot = jax.nn.one_hot(
            jnp.asarray(plan, jnp.int32), self.plans, dtype=context.dtype)
        return (context * onehot[..., None]).sum(-2)

    def _masked_policy(self, feat, bdims, observed_valid=None,
                       return_valid=False):
        policy = self.pol(self.feat2tensor(feat), bdims)
        if observed_valid is None:
            validity_logit = self.dec.candidate_logits(feat, bdims)
            valid = validity_logit >= 0
            best = jax.nn.one_hot(
                jnp.argmax(validity_logit, -1), self.plans, dtype=bool)
            valid = valid | best
        else:
            valid = jnp.asarray(observed_valid, bool)
        logits = jnp.where(valid, policy['plan'].logits, -1e30)
        result = {'plan': embodied.jax.outs.Categorical(logits)}
        return (result, valid) if return_valid else result

    def policy(self, carry, obs, mode='train'):
        enc_carry, dyn_carry, dec_carry, prevact = carry
        reset = obs['is_first']
        enc_carry, enc_entry, tokens = self.enc(
            enc_carry, obs, reset, training=False, single=True)
        dyn_carry, dyn_entry, feat = self.dyn.observe(
            dyn_carry, tokens, prevact, reset, training=False, single=True)
        dec_entry = {}
        if dec_carry:
            dec_carry, dec_entry, _ = self.dec(
                dec_carry, feat, reset, training=False, single=True)
        policy = self._masked_policy(feat, 1, obs['candidatevalid'])
        if mode == 'eval':
            # The upstream policy samples in every mode. For checkpoint
            # comparison, evaluate the highest-scoring observed-valid plan.
            act = {'plan': jnp.argmax(policy['plan'].logits, axis=-1).astype(jnp.int32)}
        else:
            act = sample(policy)
        fullact = dict(act)
        fullact['_semantic'] = self._select_context(
            obs['candidatecontext'], act['plan'])
        out = {'finite': elements.tree.flatdict(jax.tree.map(
            lambda x: jnp.isfinite(x).all(range(1, x.ndim)),
            dict(obs=obs, carry=carry, tokens=tokens, feat=feat, act=fullact)))}
        if mode == 'eval':
            # Diagnostics use the exact masked logits that produced argmax.
            # The train policy output and replay schema remain unchanged.
            out['log/policy_logits'] = policy['plan'].logits
            out['log/predicted_candidatevalid_logits'] = (
                self.dec.candidate_logits(feat, 1))
        if self.teacher_bc_scale > 0:
            # Online rows are not demonstrations. Teacher Replay construction
            # replaces this field with True only for verified teacher actions.
            out['teacher_mask'] = jnp.zeros_like(reset, dtype=bool)
        carry = (enc_carry, dyn_carry, dec_carry, fullact)
        if self.config.replay_context:
            out.update(elements.tree.flatdict(dict(
                enc=enc_entry, dyn=dyn_entry, dec=dec_entry)))
        return carry, act, out

    def _teacher_supervision(self, data, obs):
        """Align current-observation teacher actions after replay burn-in."""
        offset = int(self.config.replay_context)
        target_plan = jnp.asarray(data['plan'][:, offset:], jnp.int32)
        expected = obs['is_first'].shape
        if target_plan.shape != expected:
            raise ValueError(
                f'teacher plan alignment {target_plan.shape} != {expected}')
        if self.teacher_bc_scale > 0:
            # Deliberately fail closed when a BC run uses an unmarked Replay.
            teacher_mask = jnp.asarray(
                data['teacher_mask'][:, offset:], bool)
            if teacher_mask.shape != expected:
                raise ValueError(
                    f'teacher mask alignment {teacher_mask.shape} != {expected}')
        else:
            teacher_mask = jnp.zeros(expected, bool)
        return target_plan, teacher_mask

    def train(self, carry, data):
        if self.teacher_bc_scale <= 0:
            return super().train(carry, data)
        carry, obs, prevact, stepid = self._apply_replay_context(carry, data)
        teacher_plan, teacher_mask = self._teacher_supervision(data, obs)
        metrics, (carry, entries, outs, mets) = self.opt(
            self.loss, carry, obs, prevact, training=True,
            teacher_plan=teacher_plan, teacher_mask=teacher_mask,
            has_aux=True)
        metrics.update(mets)
        self.slowval.update()
        outs = {}
        if self.config.replay_context:
            updates = elements.tree.flatdict(dict(
                stepid=stepid, enc=entries[0], dyn=entries[1], dec=entries[2]))
            batch, length = obs['is_first'].shape
            assert all(value.shape[:2] == (batch, length)
                       for value in updates.values()), (
                (batch, length),
                {key: value.shape for key, value in updates.items()})
            outs['replay'] = updates
        carry = (*carry, {key: data[key][:, -1] for key in self.act_space})
        return carry, outs, metrics

    @staticmethod
    def _weighted_mean(value, weight):
        value = jnp.asarray(value, jnp.float32)
        weight = jnp.asarray(weight, jnp.float32)
        while weight.ndim < value.ndim:
            weight = weight[..., None]
        weight = jnp.broadcast_to(weight, value.shape)
        return (value * weight).sum() / jnp.maximum(weight.sum(), 1.)

    def _binary_audit(self, logit, target, weight, prefix_name):
        target = jnp.asarray(target, jnp.float32)
        probability = jax.nn.sigmoid(logit)
        predicted = probability >= .5
        actual = target >= .5
        expanded_weight = jnp.asarray(weight, jnp.float32)
        while expanded_weight.ndim < target.ndim:
            expanded_weight = expanded_weight[..., None]
        expanded_weight = jnp.broadcast_to(expanded_weight, target.shape)
        true_positive = (expanded_weight * (predicted & actual)).sum()
        false_positive = (expanded_weight * (predicted & ~actual)).sum()
        false_negative = (expanded_weight * (~predicted & actual)).sum()
        return {
            f'{prefix_name}/bce': self._weighted_mean(
                jax.nn.softplus(logit) - target * logit, weight),
            f'{prefix_name}/accuracy': self._weighted_mean(
                predicted == actual, weight),
            f'{prefix_name}/tp': true_positive,
            f'{prefix_name}/fp': false_positive,
            f'{prefix_name}/fn': false_negative,
            f'{prefix_name}/f1': (
                2 * true_positive /
                jnp.maximum(2 * true_positive + false_positive + false_negative, 1.)),
        }

    def report(self, carry, data):
        """Frozen open-loop audit from an observed prefix and recorded actions.

        Future observations are used only as metric targets. The RSSM receives
        the recorded joint action and its descriptor at each transition, which
        is the command available to the environment at that decision boundary.
        """
        carry, obs, prevact, _ = self._apply_replay_context(carry, data)
        enc_carry, dyn_carry, dec_carry = carry
        reset = obs['is_first']
        batch, length = reset.shape
        burnin = min(8, length - 1)
        enc_carry, _, tokens = self.enc(
            enc_carry, obs, reset, training=False)
        dyn_carry, _, _ = self.dyn.observe(
            dyn_carry,
            jax.tree.map(lambda value: value[:, :burnin], tokens),
            jax.tree.map(lambda value: value[:, :burnin], prevact),
            reset[:, :burnin], training=False)
        future_actions = jax.tree.map(
            lambda value: value[:, burnin:], prevact)
        _, imagined, _ = self.dyn.imagine(
            dyn_carry, future_actions, length=length - burnin, training=False)
        audit_select = bool(getattr(self.config, 'audit_select_recall', False))
        if audit_select:
            # Compare the imagined-policy legality source with actual observed
            # SELECT candidates at posterior states. This is a diagnostic
            # proxy, not a free-running imagination measurement.
            _, _, posterior = self.dyn.observe(
                dyn_carry, tokens, prevact, reset, training=False)
            posterior_valid = self.dec.candidate_logits(posterior, 2) >= 0
            if self.enc.node_width < SKILL_STATE_WIDTH or self.enc.action_width < 12:
                raise ValueError('SELECT audit requires the fixed facility/skill ABI')
            all_nodes = jnp.asarray(obs['graphnodes'], jnp.float32).reshape(
                batch, length, self.enc.nodes, self.enc.node_width)
            all_controls = jnp.asarray(obs['candidates'], jnp.float32).reshape(
                batch, length, self.plans, 3, self.enc.action_width)
            target_index = all_controls[..., 0].astype(jnp.int32)
            select_target = jnp.take_along_axis(
                all_nodes[:, :, None, None, :, self.enc.node_width - SKILL_STATE_WIDTH + 14],
                target_index[..., None], axis=-1).squeeze(-1)
            select_slot = jnp.any(
                (select_target > .5) & (all_controls[..., 1] > .5)
                & (all_controls[..., 8] > .5), axis=-1)  # PRESS_BUTTON, index 4.
            actual_valid_select = (select_slot
                                   & (jnp.asarray(obs['candidatevalid']) > .5)
                                   & (~reset)[:, :, None]
                                   & (~obs['is_last'])[:, :, None])
        dec_carry, _, predictions = self.dec(
            dec_carry, imagined, jnp.zeros_like(reset[:, burnin:]),
            training=False)
        reward = self.rew(self.feat2tensor(imagined), 2).pred()
        continuation = self.con(self.feat2tensor(imagined), 2).prob(1)
        predicted_context = self.dyn.predict_action_contexts(imagined)
        target_context = jnp.asarray(
            obs['candidatecontext'][:, burnin:], jnp.float32).reshape(
                batch, length - burnin, self.plans, self.context_width)
        candidate_target = jnp.asarray(
            obs['candidatevalid'][:, burnin:], jnp.float32)

        nodes = self.enc.nodes
        width = self.enc.node_width
        # Facility state occupies the final 26 values of every raw node. Keep
        # this JAX module independent of the PyTorch graph builder import tree.
        suffix = width - SKILL_STATE_WIDTH
        if suffix < 0:
            raise ValueError('graph node width cannot contain facility state')
        target_nodes = jnp.asarray(obs['graphnodes'], jnp.float32).reshape(
            batch, length, nodes, width)[:, burnin:]
        target_mask = jnp.asarray(obs['graphmask'][:, burnin:], jnp.float32)
        target_types = jnp.asarray(obs['graphtypes'][:, burnin:], jnp.int32)
        node_prediction = predictions['graphnodes'].pred().reshape(
            batch, length - burnin, nodes, width)
        graph_logit = predictions['graphmask'].output.logit
        candidate_logit = predictions['candidatevalid'].output.logit
        symlog_target = nn.symlog(target_nodes)
        raw_prediction = jnp.sign(node_prediction) * jnp.expm1(
            jnp.abs(node_prediction))

        metrics = {}
        if audit_select:
            metrics.update({
                'audit/posterior_select_valid/tp': jnp.sum(
                    actual_valid_select & posterior_valid),
                'audit/posterior_select_valid/fn': jnp.sum(
                    actual_valid_select & ~posterior_valid),
                'audit/posterior_select_valid/count': jnp.sum(actual_valid_select),
            })
        root = burnin - 1
        for horizon in (1, 5, 10, 20):
            index = horizon - 1
            if index >= length - burnin:
                continue
            # A transition into a terminal boundary is valid; transitions
            # starting after an is_last boundary are padding and are excluded.
            valid = jnp.all(~obs['is_last'][:, root:root + horizon], axis=1)
            count = valid.astype(jnp.float32).sum()
            name = f'openloop/h{horizon}'
            active = valid[:, None] * target_mask[:, index]
            node_mse = self._weighted_mean(
                jnp.square(node_prediction[:, index, :, :suffix]
                           - symlog_target[:, index, :, :suffix]),
                active)
            metrics[f'{name}/valid_count'] = count
            metrics[f'{name}/active_base_symlog_rmse'] = jnp.sqrt(node_mse)
            metrics.update(self._binary_audit(
                graph_logit[:, index], target_mask[:, index], valid, f'{name}/graphmask'))
            metrics.update(self._binary_audit(
                candidate_logit[:, index], candidate_target[:, index], valid,
                f'{name}/candidatevalid'))
            context_weight = valid[:, None] * candidate_target[:, index]
            metrics[f'{name}/candidatecontext_rmse'] = jnp.sqrt(
                self._weighted_mean(jnp.square(
                    predicted_context[:, index] - target_context[:, index]),
                    context_weight))
            metrics[f'{name}/reward_mae'] = self._weighted_mean(
                jnp.abs(reward[:, index] - obs['reward'][:, burnin + index]), valid)
            actual_continue = ~obs['is_terminal'][:, burnin + index]
            metrics[f'{name}/continue_accuracy'] = self._weighted_mean(
                (continuation[:, index] >= .5) == actual_continue, valid)

            facility = (valid[:, None] * target_mask[:, index]
                        * (target_types[:, index] == 6)
                        * (target_nodes[:, index, :, suffix + 5] > .5))
            metrics[f'{name}/facility_node_count'] = facility.sum()
            target_state = jnp.argmax(
                target_nodes[:, index, :, suffix + 6:suffix + 12], -1)
            predicted_state = jnp.argmax(
                node_prediction[:, index, :, suffix + 6:suffix + 12], -1)
            metrics[f'{name}/facility_state_accuracy'] = self._weighted_mean(
                predicted_state == target_state, facility)
            metrics[f'{name}/facility_floor_mae'] = self._weighted_mean(
                jnp.abs(raw_prediction[:, index, :, suffix + 15]
                        - target_nodes[:, index, :, suffix + 15]), facility)
            select_target = facility * (target_nodes[:, index, :, suffix + 14] > .5)
            metrics[f'{name}/select_direction_count'] = select_target.sum()
            metrics[f'{name}/select_direction_accuracy'] = self._weighted_mean(
                jnp.all(
                    (node_prediction[:, index, :, suffix + 24:suffix + 26] >= 0.)
                    == (target_nodes[:, index, :, suffix + 24:suffix + 26] >= .5),
                    axis=-1), select_target)
            metrics[f'{name}/facility_occupant_accuracy'] = self._weighted_mean(
                (node_prediction[:, index, :, suffix + 19:suffix + 22] >= 0.)
                == (target_nodes[:, index, :, suffix + 19:suffix + 22] >= .5),
                facility)
            metrics[f'{name}/facility_route_accuracy'] = self._weighted_mean(
                (node_prediction[:, index, :, suffix + 23] >= 0.)
                == (target_nodes[:, index, :, suffix + 23] >= .5), facility)

        new_carry = (enc_carry, dyn_carry, dec_carry,
                     {key: data[key][:, -1] for key in self.act_space})
        return new_carry, metrics

    def _apply_replay_context(self, carry, data):
        carry, obs, prevact, stepid = super()._apply_replay_context(carry, data)
        context = jnp.asarray(data['candidatecontext'], jnp.float32).reshape(
            (*data['candidatecontext'].shape[:2], self.plans,
             self.context_width))
        offset = int(self.config.replay_context)
        if offset:
            previous_context = context[:, offset - 1:-1]
        else:
            previous_context = jnp.concatenate([
                jnp.zeros_like(context[:, :1]), context[:, :-1]], 1)
        prevact = dict(prevact)
        prevact['_semantic'] = self._select_context(
            previous_context.reshape((*previous_context.shape[:2], -1)),
            prevact['plan'])
        return carry, obs, prevact, stepid

    def loss(self, carry, obs, prevact, training,
             teacher_plan=None, teacher_mask=None):
        enc_carry, dyn_carry, dec_carry = carry
        reset = obs['is_first']
        batch, length = reset.shape
        losses, metrics = {}, {}
        enc_carry, enc_entries, tokens = self.enc(
            enc_carry, obs, reset, training)
        dyn_carry, dyn_entries, dyn_losses, repfeat, dyn_metrics = self.dyn.loss(
            dyn_carry, tokens, prevact, reset, training)
        losses.update(dyn_losses)
        metrics.update(dyn_metrics)
        if self.condition_head_enabled:
            condition_action = (
                prevact.get('_semantic') if isinstance(prevact, dict) else None)
            (losses['condition'], losses['condition_delta'],
             condition_metrics) = self.cond.loss(
                repfeat, obs, condition_action)
            metrics.update(condition_metrics)
        dec_carry, dec_entries, recons = self.dec(
            dec_carry, repfeat, reset, training)
        reward_input = sg(
            self.feat2tensor(repfeat), skip=self.config.reward_grad)
        losses['rew'] = self.rew(reward_input, 2).loss(obs['reward'])
        continuation = f32(~obs['is_terminal'])
        if self.config.contdisc:
            continuation *= 1 - 1 / self.config.horizon
        losses['con'] = self.con(self.feat2tensor(repfeat), 2).loss(continuation)
        for key, recon in recons.items():
            space, value = self.obs_space[key], obs[key]
            assert value.dtype == space.dtype, (key, space, value.dtype)
            target = f32(value) / 255 if isimage(space) else value
            if key != 'graphnodes':
                losses[key] = recon.loss(sg(target))
                continue
            nodes = obs['graphmask'].shape[-1]
            width = target.shape[-1] // nodes
            if width * nodes != target.shape[-1]:
                raise ValueError(
                    'graphnodes width is not divisible by graphmask width')
            suffix = width - SKILL_STATE_WIDTH
            if suffix < 0:
                raise ValueError('graph node width cannot contain facility state')
            node_target = jnp.asarray(target, jnp.float32).reshape(
                batch, length, nodes, width)
            node_prediction = recon.output.pred().reshape(
                batch, length, nodes, width)
            mask = jnp.asarray(obs['graphmask'], jnp.float32)
            types = jnp.asarray(obs['graphtypes'], jnp.int32)
            def reduce_features(value, node_mask):
                weight = node_mask[..., None]
                return ((value * weight).sum((-2, -1)) /
                        jnp.maximum(jnp.broadcast_to(
                            weight, value.shape).sum((-2, -1)), 1.))
            base_error = jnp.square(
                node_prediction[..., :suffix]
                - nn.symlog(node_target[..., :suffix]))
            losses[key] = reduce_features(base_error, mask)
            robot_mask = mask * (types == 0)
            semantic_mask = mask * (types == 6)
            robot_continuous = jnp.square(
                node_prediction[..., suffix + 1:suffix + 2]
                - nn.symlog(node_target[..., suffix + 1:suffix + 2]))
            semantic_continuous_fields = jnp.asarray((15, 16, 17, 22)) + suffix
            semantic_continuous = jnp.square(
                node_prediction[..., semantic_continuous_fields]
                - nn.symlog(node_target[..., semantic_continuous_fields]))
            robot_binary_fields = jnp.asarray((0, 2)) + suffix
            semantic_binary_fields = jnp.asarray(
                (0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 23, 24, 25)) + suffix
            def binary_loss(fields, node_mask):
                logits = node_prediction[..., fields]
                truth = node_target[..., fields]
                return reduce_features(
                    jax.nn.softplus(logits) - truth * logits, node_mask)
            state_target = node_target[..., suffix + 6:suffix + 12]
            action_target = node_target[..., suffix + 12:suffix + 15]
            state_loss = -(state_target * jax.nn.log_softmax(
                node_prediction[..., suffix + 6:suffix + 12], -1)).sum(-1)
            action_loss = -(action_target * jax.nn.log_softmax(
                node_prediction[..., suffix + 12:suffix + 15], -1)).sum(-1)
            state_loss = ((state_loss * semantic_mask).sum(-1) /
                          jnp.maximum(semantic_mask.sum(-1), 1.))
            action_loss = ((action_loss * semantic_mask).sum(-1) /
                           jnp.maximum(semantic_mask.sum(-1), 1.))
            state_terms = (
                reduce_features(robot_continuous, robot_mask),
                binary_loss(robot_binary_fields, robot_mask),
                reduce_features(semantic_continuous, semantic_mask),
                binary_loss(semantic_binary_fields, semantic_mask),
                state_loss, action_loss)
            losses['nodestate'] = sum(state_terms) / len(state_terms)
            metrics['recon/active_node_fraction'] = mask.mean()
            metrics['recon/node_state_loss'] = losses['nodestate'].mean()
        predicted_context = self.dyn.predict_action_contexts(repfeat)
        target_context = jnp.asarray(
            obs['candidatecontext'], jnp.float32).reshape(
                batch, length, self.plans, self.context_width)
        context_error = jnp.square(predicted_context - sg(target_context)).mean(-1)
        context_mask = jnp.asarray(obs['candidatevalid'], jnp.float32)
        losses['actsem'] = ((context_error * context_mask).sum(-1) /
                            jnp.maximum(context_mask.sum(-1), 1.))
        if self.teacher_bc_scale > 0:
            if teacher_plan is None:
                teacher_plan = jnp.zeros((batch, length), jnp.int32)
            if teacher_mask is None:
                teacher_mask = jnp.zeros((batch, length), bool)
            # Stop the posterior at the Actor boundary: the BC term may update
            # pol/* only, never GraphEncoder, RSSM, Decoder, or reward/value heads.
            posterior_input = sg(self.feat2tensor(repfeat))
            posterior_policy = self.pol(posterior_input, 2)
            losses['bc'], bc_metrics = teacher_behavior_cloning(
                posterior_policy['plan'].logits,
                obs['candidatevalid'], teacher_plan, teacher_mask, obs['is_last'],
                obs['candidates'])
            metrics.update(bc_metrics)
        world_shapes = {key: value.shape for key, value in losses.items()}
        assert all(shape == (batch, length)
                   for shape in world_shapes.values()), (
            (batch, length), world_shapes)

        keep = min(self.config.imag_last or length, length)
        horizon = self.config.imag_length
        starts = self.dyn.starts(dyn_entries, dyn_carry, keep)
        def policyfn(feat):
            policy, valid = self._masked_policy(
                feat, 1, return_valid=True)
            action = sample(policy)
            # The hard predicted legality set can be numerically different
            # when the same states are evaluated with another batch rank.
            # Carry the exact sampling mask through imagination so actor
            # log-probabilities use the support that produced each action.
            action['_candidatevalid'] = valid
            return action
        _, imgfeat, imgprevact = self.dyn.imagine(
            starts, policyfn, horizon, training)
        first = jax.tree.map(
            lambda x: x[:, -keep:].reshape(
                (batch * keep, 1, *x.shape[2:])), repfeat)
        imgfeat = concat([
            sg(first, skip=self.config.ac_grads), sg(imgfeat)], 1)
        lastact = policyfn(jax.tree.map(lambda x: x[:, -1], imgfeat))
        lastact = jax.tree.map(lambda x: x[:, None], lastact)
        imgact = concat([imgprevact, lastact], 1)
        imagined_valid = imgact['_candidatevalid']
        actor_action = {'plan': imgact['plan']}
        selected_valid = jnp.take_along_axis(
            imagined_valid, actor_action['plan'][..., None], axis=-1)[..., 0]
        actor_input = self.feat2tensor(imgfeat)
        imagined_losses, imagined_out, imagined_metrics = imag_loss(
            actor_action,
            self.rew(actor_input, 2).pred(),
            self.con(actor_input, 2).prob(1),
            self._masked_policy(imgfeat, 2, imagined_valid),
            self.val(actor_input, 2), self.slowval(actor_input, 2),
            self.retnorm, self.valnorm, self.advnorm,
            update=training, contdisc=self.config.contdisc,
            horizon=self.config.horizon, **self.config.imag_loss)
        imagined_metrics['imag/invalid_action_rate'] = (
            1.0 - selected_valid.astype(jnp.float32).mean())
        losses.update({
            key: value.mean(1).reshape((batch, keep))
            for key, value in imagined_losses.items()})
        metrics.update(imagined_metrics)

        if self.config.repval_loss:
            feat = sg(repfeat, skip=self.config.repval_grad)
            last, terminal, reward = [
                obs[key] for key in ('is_last', 'is_terminal', 'reward')]
            boot = imagined_out['ret'][:, 0].reshape(batch, keep)
            feat, last, terminal, reward, boot = jax.tree.map(
                lambda x: x[:, -keep:],
                (feat, last, terminal, reward, boot))
            value_input = self.feat2tensor(feat)
            replay_losses, _, replay_metrics = repl_loss(
                last, terminal, reward, boot,
                self.val(value_input, 2), self.slowval(value_input, 2),
                self.valnorm, update=training, horizon=self.config.horizon,
                **self.config.repl_loss)
            losses.update(replay_losses)
            metrics.update(prefix(replay_metrics, 'reploss'))

        assert set(losses) == set(self.scales), (
            sorted(losses), sorted(self.scales))
        metrics.update({f'loss/{key}': value.mean()
                        for key, value in losses.items()})
        loss = sum(value.mean() * self.scales[key]
                   for key, value in losses.items())
        new_carry = (enc_carry, dyn_carry, dec_carry)
        entries = (enc_entries, dyn_entries, dec_entries)
        outputs = {'tokens': tokens, 'repfeat': repfeat, 'losses': losses}
        return loss, (new_carry, entries, outputs, metrics)


def semantic_graph_reconstruction(target, prediction, mask, types):
    """Preserve legacy active-node/state reconstruction on the C2 path."""
    nodes = mask.shape[-1]
    width = target.shape[-1] // nodes
    suffix = width - SKILL_STATE_WIDTH
    shape = (*mask.shape, width)
    truth, pred = target.reshape(shape), prediction.reshape(shape)
    def reduce(value, node_mask):
        weight = node_mask[..., None]
        return (value * weight).sum((-2, -1)) / jnp.maximum(
            jnp.broadcast_to(weight, value.shape).sum((-2, -1)), 1.)
    base = reduce(jnp.square(pred[..., :suffix] - nn.symlog(truth[..., :suffix])), mask)
    robot, semantic = mask * (types == 0), mask * (types == 6)
    def binary(fields, active):
        logit, value = pred[..., fields], truth[..., fields]
        return reduce(jax.nn.softplus(logit) - value * logit, active)
    continuous = jnp.asarray((15, 16, 17, 22)) + suffix
    semantic_binary = jnp.asarray((0, 1, 2, 3, 4, 5, 18, 19, 20, 21, 23, 24, 25)) + suffix
    state = -(truth[..., suffix + 6:suffix + 12] *
              jax.nn.log_softmax(pred[..., suffix + 6:suffix + 12], -1)).sum(-1)
    action = -(truth[..., suffix + 12:suffix + 15] *
               jax.nn.log_softmax(pred[..., suffix + 12:suffix + 15], -1)).sum(-1)
    terms = (
        reduce(jnp.square(pred[..., suffix + 1:suffix + 2] - nn.symlog(truth[..., suffix + 1:suffix + 2])), robot),
        binary(jnp.asarray((0, 2)) + suffix, robot),
        reduce(jnp.square(pred[..., continuous] - nn.symlog(truth[..., continuous])), semantic),
        binary(semantic_binary, semantic),
        (state * semantic).sum(-1) / jnp.maximum(semantic.sum(-1), 1.),
        (action * semantic).sum(-1) / jnp.maximum(semantic.sum(-1), 1.))
    return base, sum(terms) / len(terms)


def align_imagined_support(pool, action, structural):
    """Use the exact sampling support for the loss. Recomputed masks are diagnostics."""
    sampled = action['_candidatevalid']
    recomputed = pool['candidate_valid']
    plan = action['plan']
    if sampled.shape != recomputed.shape or sampled.shape != structural.shape or (
            plan.shape != sampled.shape[:-1]):
        raise ValueError('imagined actions, sampling masks and templates must align')
    in_range = (plan >= 0) & (plan < sampled.shape[-1])
    index = jnp.clip(plan, 0, sampled.shape[-1] - 1)[..., None]
    def selected(mask):
        return in_range & jnp.take_along_axis(mask, index, -1)[..., 0]
    def rate(rows):
        return rows.astype(jnp.float32).mean()
    # Never enlarge support to admit a sampled action. Empty rows, invalid
    # indices and actions outside the source vocabulary are genuine failures.
    metrics = {
        'imag/invalid_action_rate': rate(~selected(sampled & structural)),
        'imag/empty_sampling_mask_rate': rate(~sampled.any(-1)),
        'imag/mask_disagreement_rate': rate((sampled != recomputed).any(-1)),
        'imag/recomputed_rejection_rate': rate(selected(sampled) & ~selected(recomputed)),
    }
    return dict(pool, candidate_valid=sampled), metrics


def kb_failure_evidence(weakest):
    # The KB prior is Beta(2,.5). A product of neutral teammates is not evidence.
    from graph_scorer.c3.world_model.dynamic_semantic_kb import DynamicSemanticKB
    prior = DynamicSemanticKB.alpha0 / (DynamicSemanticKB.alpha0 + DynamicSemanticKB.beta0)
    return jnp.clip((prior - weakest) / prior, 0., 1.)


def actor_risk_penalty(risk, weight, mode):
    # Positive probabilities express uncertainty. Preserve the conservative
    # zero-probability penalty regardless of the soft penalty coefficient.
    if mode not in ('log','bounded'):
        raise ValueError('invalid actor risk mode')
    log_prob = jnp.log(jnp.maximum(risk, 1e-8))
    soft = risk - 1. if mode == 'bounded' else log_prob
    return jnp.where(risk > 0, weight * soft, log_prob)


class SemanticSetAgent(GraphAgent):
    """Set actor with versioned C2 legacy or C3 semantic action dynamics.

    Missing action_input preserves historical C2 configs. New training CLI
    runs explicitly select semantic_action_v2 by default. Legacy imagination
    freezes the current pool; versioned NSR uses current delivered templates
    and predicted conditions, without reading a future true menu.
    """
    eval_action_selection = 'semantic_argmax_observed_valid'

    @property
    def policy_keys(self):
        base=super().policy_keys
        extra=[]
        if self.kb_enabled: extra.append('execution_residual')
        if self.rerank_enabled: extra.extend(('condition','rew','con','val','slowval','valnorm'))
        return base+('|^('+ '|'.join(extra) +')/' if extra else '')

    def __init__(self, obs_space, act_space, config):
        if 'candidate_semantics' not in obs_space or 'candidatevalid' in obs_space:
            raise ValueError('semantic_set requires semantic_v2 observations')
        if set(act_space) != {'plan'}:
            raise ValueError('semantic_set requires one joint plan action')
        # The semantic-set path builds its modules directly, so it needs the
        # same condition-effect configuration as the legacy GraphAgent.
        self.condition_effect_probe = bool(getattr(
            config, 'condition_effect_probe', False))
        self.condition_effect_scale = float(getattr(
            config, 'condition_effect_scale', 0.0))
        self.condition_delta_scale = float(getattr(
            config, 'condition_delta_scale', 0.0))
        if (not math.isfinite(self.condition_effect_scale)
                or self.condition_effect_scale < 0
                or not math.isfinite(self.condition_delta_scale)
                or self.condition_delta_scale < 0):
            raise ValueError(
                'condition scales must be finite non-negative floats')
        self.condition_head_enabled = (
            self.condition_effect_probe and
            (self.condition_effect_scale > 0 or self.condition_delta_scale > 0))
        self.condition_candidate_mask = bool(getattr(
            config, 'condition_candidate_mask', False))
        if self.condition_candidate_mask and not self.condition_head_enabled:
            raise ValueError(
                'condition candidate masking requires an enabled condition head')
        state_keys = ('graphnodes', 'graphmask', 'graphtypes', 'graphedges', 'edgemask', 'frameage')
        expected = set(SET_KEYS) | set(state_keys) | {'reward', 'is_first', 'is_last', 'is_terminal'}
        self.kb_schema=getattr(config,'kb_schema','')
        self.kb_enabled=bool(self.kb_schema)
        if self.kb_enabled:
            if self.kb_schema!=KB_MODEL_SCHEMA: raise ValueError('unsupported KB model schema')
            expected.update(KB_KEYS)
        self.lambda_res=float(getattr(config,'lambda_res',1.))
        if not math.isfinite(self.lambda_res) or self.lambda_res<0: raise ValueError('invalid lambda_res')
        self.nsr_schema = getattr(config, 'nsr_schema', '')
        self.nsr_enabled = bool(self.nsr_schema)
        self.feasibility_mode=getattr(config,'feasibility_mode','nsr')
        if self.feasibility_mode not in ('nsr','blackbox','no_feas'):
            raise ValueError('unknown feasibility ablation')
        if self.feasibility_mode!='nsr' and (not self.nsr_enabled or self.kb_enabled
                or getattr(config,'cooperation_schema','') or getattr(config,'rerank_enabled',False)):
            raise ValueError('shared-backbone ablations require NSR ABI, KB/critic-summary/rerank off')
        if self.kb_enabled and not self.nsr_enabled: raise ValueError('KB requires NSR')
        if self.nsr_enabled and self.condition_candidate_mask:
            raise ValueError('nsr_schema and condition_candidate_mask are mutually exclusive')
        if self.nsr_enabled:
            if self.nsr_schema != NSR_MODEL_SCHEMA:
                raise ValueError('unsupported NSR model schema')
            if getattr(config, 'action_input', '') != 'semantic_action_v2' or getattr(config, 'slot_id_ablation', False):
                raise ValueError('NSR requires semantic_action_v2 without slot IDs')
            expected.update('nsr_'+key for key in NSR_BASE_KEYS)
            expected.update('nsr_template_'+key for key in SET_KEYS)
            expected.update('nsr_template_'+key for key in ('entity','skill','mapped','hold'))
        optional = set()
        if self.condition_effect_probe:
            from graph_scorer.c3.world_model.condition_effect_probe import (
                CANDIDATE_KEYS, PROBE_KEYS)
            optional.update(PROBE_KEYS)
            # The target-mode env always emits the candidate sidecar; keep it
            # optional so probe-only runs keep the original observation ABI.
            optional.update(CANDIDATE_KEYS)
        actual = set(obs_space)
        if not expected <= actual or actual - expected - optional:
            raise ValueError(f'semantic_set r1 observation schema mismatch: '
                             f'missing={sorted(expected - actual)}, '
                             f'extra={sorted(actual - expected - optional)}')
        if config.repval_loss and config.imag_last == 1:
            raise ValueError('semantic_set replay value loss requires imag_last >= 2 (or 0 for all states)')
        self.cooperation_schema=getattr(config,'cooperation_schema','')
        if self.cooperation_schema and (self.cooperation_schema != COOPERATION_SCHEMA or not self.nsr_enabled):
            raise ValueError('cooperation Critic requires versioned NSR summary')
        self.recover_uncertain = bool(getattr(config, 'nsr_recover_uncertain', False))
        if self.recover_uncertain and (not self.nsr_enabled or self.feasibility_mode != 'nsr'):
            raise ValueError('uncertainty recovery requires NSR')
        self.plan_tau=float(getattr(config,'plan_tau',.5))
        self.plan_score_mode=str(getattr(config,'plan_score_mode','conjunction'))
        self.imag_fallback_topk=int(getattr(config,'imag_fallback_topk',0))
        self.plan_risk_weight=float(getattr(config,'plan_risk_weight',1.))
        self.final_risk_mode=str(getattr(config,'final_risk_mode','log'))
        self.d1_calibrated = bool(getattr(config, 'd1_calibrated', False))
        if self.d1_calibrated and not (getattr(config, 'd1_repair', False) and self.kb_enabled):
            raise ValueError('calibrated D1 requires repair and KB')
        self.actor_risk_weight=float(getattr(config,'actor_risk_weight',self.plan_risk_weight))
        self.actor_risk_mode=str(getattr(config,'actor_risk_mode','log'))
        if (self.actor_risk_mode not in ('log','bounded') or self.final_risk_mode not in ('log','bounded')
                or not math.isfinite(self.actor_risk_weight) or self.actor_risk_weight < 0):
            raise ValueError('invalid actor or final risk configuration')
        self.failure_gain=float(getattr(config,'failure_gain',0.))
        if (self.plan_score_mode not in ('geo','conjunction') or self.imag_fallback_topk < 0
                or not 0 < self.plan_tau <= 1 or not all(math.isfinite(x) and x>=0 for x in
                (self.plan_risk_weight,self.failure_gain)) or (self.failure_gain and not self.kb_enabled)):
            raise ValueError('invalid NSR planning settings or failure gain without KB')
        self.plan_horizon=int(getattr(config,'plan_horizon',0))
        self.rerank_enabled=bool(getattr(config,'rerank_enabled',False))
        if self.plan_horizon not in (0,1,3,5) or (self.rerank_enabled and not self.nsr_enabled):
            raise ValueError('NSR rerank requires H_plan 0/1/3/5')
        self.lightweight_decoder_units=int(getattr(config,'lightweight_decoder_units',0))
        if self.lightweight_decoder_units<0:
            raise ValueError('invalid lightweight decoder units')
        self.teacher_bc_scale = float(getattr(config, 'teacher_bc_scale', 0.))
        if not math.isfinite(self.teacher_bc_scale) or self.teacher_bc_scale < 0:
            raise ValueError('invalid teacher BC scale')
        self.teacher_bc_anneal_updates=int(getattr(config,'teacher_bc_anneal_updates',0))
        self.teacher_bc_final_scale=float(getattr(config,'teacher_bc_final_scale',0.))
        self.teacher_bc_soft_targets=bool(getattr(config,'teacher_bc_soft_targets',False))
        self.teacher_bc_receipts = bool(getattr(config, 'teacher_bc_receipts', False))
        self.teacher_bc_partial = bool(getattr(config, 'teacher_bc_partial', False))
        self.teacher_bc_guarded = bool(getattr(config,'teacher_bc_guarded',False))
        if self.teacher_bc_guarded and (self.teacher_bc_receipts
                                        or not self.kb_enabled or not self.teacher_bc_scale):
            raise ValueError('guarded BC needs KB labels, positive BC and no legacy receipt gate')
        if self.d1_calibrated and not (self.teacher_bc_guarded and self.teacher_bc_partial):
            raise ValueError('calibrated D1 requires verified joint and local supervision')
        if self.teacher_bc_partial and not (self.teacher_bc_receipts or self.teacher_bc_guarded):
            raise ValueError('partial BC requires verified receipts')
        if self.teacher_bc_receipts and not self.kb_enabled:
            raise ValueError('receipt-aware BC requires KB training labels')
        self.teacher_bc_filter_enabled=bool(getattr(config,'teacher_bc_filter_enabled',False))
        self.teacher_bc_filter_margin=float(getattr(config,'teacher_bc_filter_margin',0.))
        self.teacher_bc_filter_warmup_updates=int(getattr(config,'teacher_bc_filter_warmup_updates',0))
        self.teacher_bc_interaction_weight=float(getattr(config,'teacher_bc_interaction_weight',1.))
        if (self.teacher_bc_anneal_updates<0 or not math.isfinite(self.teacher_bc_final_scale)
                or not 0<=self.teacher_bc_final_scale<=self.teacher_bc_scale
                or not math.isfinite(self.teacher_bc_filter_margin) or self.teacher_bc_filter_margin<0
                or self.teacher_bc_filter_warmup_updates<0
                or not math.isfinite(self.teacher_bc_interaction_weight) or self.teacher_bc_interaction_weight<1.):
            raise ValueError('invalid semantic BC anneal/filter configuration')

        # Upstream's generic image encoder rejects rank-4 resource tensors.
        # Initialize common heads with state spaces, then install explicit
        # state/set encoders and restore the full Replay observation contract.
        UpstreamAgent.__init__(self, {key: obs_space[key] for key in state_keys}, act_space, config)
        self.obs_space = obs_space
        self.plans = obs_space['candidate_valid'].shape[0]
        self.action_input = getattr(config, 'action_input', 'legacy_identity_semantic')
        if self.action_input not in ('legacy_identity_semantic', 'semantic_action_v2'):
            raise ValueError(f'unknown action_input: {self.action_input}')
        self.slot_id_ablation = getattr(config, 'slot_id_ablation', False)
        if not isinstance(self.slot_id_ablation, bool):
            raise ValueError('slot_id_ablation must be a boolean')
        if self.slot_id_ablation and self.action_input != 'semantic_action_v2':
            raise ValueError('slot_id_ablation is only defined for semantic_action_v2')
        self.context_width = (sum(3 * math.prod(obs_space[value].shape[1:])
                                 for value, _, _ in VALUE_GROUPS) + 1
                              if self.action_input == 'semantic_action_v2' else 64)
        if self.action_input == 'semantic_action_v2':
            if int(getattr(config, 'semantic_action_units', 128)) < 1:
                raise ValueError('semantic_action_units must be positive')
            self.dyn = SemanticActionV2RSSM(act_space, self.plans, self.context_width,
                semantic_units=int(getattr(config, 'semantic_action_units', 128)),
                slot_id_ablation=self.slot_id_ablation,
                **config.dyn[config.dyn.typ], name='dyn')
        else:
            self.dyn = SemanticActionRSSM(act_space, self.plans, self.context_width,
                                         **config.dyn[config.dyn.typ], name='dyn')
        self.enc = GraphEncoder({key: obs_space[key] for key in state_keys},
            state_only=True, units=min(config.enc.simple.units, 256), layers=3, name='enc')
        dec_space = {key: obs_space[key] for key in ('graphnodes', 'graphmask', 'frameage')}
        legacy_heads = self.action_input == 'legacy_identity_semantic'
        if legacy_heads:
            dec_space['candidatevalid'] = obs_space['candidate_valid']
        decoder_config=dict(config.dec.simple)
        if self.lightweight_decoder_units:
            decoder_config.update(units=self.lightweight_decoder_units,layers=1)
        rank=int(getattr(config,'graph_decoder_rank',0))
        if rank:
            width=self.lightweight_decoder_units or decoder_config.get('units',1024)
            size=math.prod(dec_space['graphnodes'].shape)
            if rank<1 or rank*(width+size+1)>=width*size:
                raise ValueError('graph decoder rank must reduce the output parameter count')
            decoder_config.update(graph_rank=rank)
        self.dec = GraphDecoder(dec_space, candidate_head=legacy_heads, **decoder_config, name='dec')
        direct_score = bool(getattr(config, 'd1_direct_score', False))
        if direct_score and not self.d1_calibrated:
            raise ValueError('direct semantic score requires the calibrated D1 profile')
        self.pol = SemanticSetPolicy(units=int(getattr(config, 'set_units', 128)),
                                     direct_score=direct_score, name='pol')
        self.modules = [self.dyn, self.enc, self.dec, self.rew, self.con, self.pol, self.val]
        if self.nsr_enabled:
            e = obs_space['nsr_entity_present'].shape[0]
            if e != 128 or obs_space['nsr_entity_feasibility'].shape != (128,3,10,3):
                raise ValueError('NSR requires versioned E128/R3/10/3 capacities')
            for key in NSR_BASE_KEYS:
                name='nsr_'+key
                shape=((self.plans,3) if key.startswith('candidate_') else
                       (3,10) if key.startswith('skill_avail') else
                       (3,) if key in ('robot_present','robot_node') else
                       (128,) if key.startswith('context_') or key=='entity_present' else
                       (128,3,10,3))
                dtype=(np.int32 if key in ('candidate_entity','candidate_skill','context_node',
                    'context_task_node','context_skill','robot_node') else
                    np.float32 if key in ('entity_feasibility','skill_avail') else bool)
                if obs_space[name].shape!=shape or obs_space[name].dtype!=np.dtype(dtype):
                    raise ValueError('NSR field shape/dtype mismatch: '+name)
            for key in SET_KEYS:
                field=obs_space['nsr_template_'+key]
                if field.shape != (e*3+1,*obs_space[key].shape[1:]) or field.dtype!=obs_space[key].dtype:
                    raise ValueError('NSR template shape/dtype mismatch: '+key)
            for key in ('entity','skill','mapped','hold'):
                field=obs_space['nsr_template_'+key]
                shape=(e*3+1,) if key=='hold' else (e*3+1,3)
                dtype=bool if key in ('hold','mapped') else np.int32
                if field.shape!=shape or field.dtype!=np.dtype(dtype):
                    raise ValueError('NSR template mapping shape/dtype mismatch: '+key)
            if self.feasibility_mode=='nsr':
                self.condition = ConditionEffectHead(units=int(getattr(config,'set_units',128)), name='condition')
                self.modules.append(self.condition)
            elif self.feasibility_mode=='blackbox':
                self.blackbox=BlackBoxFeasibilityHead(units=int(getattr(config,'set_units',128)),name='blackbox')
                self.modules.append(self.blackbox)
        if self.kb_enabled:
            for key,shape,dtype in (('kb_reliability',(128,3,10,7),np.float32),
                                    ('kb_reliability_valid',(128,3,10),bool)):
                if obs_space[key].shape!=shape or obs_space[key].dtype!=np.dtype(dtype):
                    raise ValueError('KB schema shape/dtype mismatch: '+key)
            self.execution_residual=ExecutionResidualHead(units=int(getattr(config,'set_units',128)),name='execution_residual')
            self.modules.append(self.execution_residual)
        if self.condition_head_enabled:
            self.cond = ConditionEffectNinjaxHead(name='cond')
            self.modules.append(self.cond)
        self.opt = embodied.jax.Optimizer(self.modules, self._make_opt(**config.opt),
                                         summary_depth=1, name='opt')
        scales = config.loss_scales.copy()
        rec = scales.pop('rec')
        scales.update(graphnodes=rec, graphmask=rec,
                      nodestate=rec, frameage=.1 * rec,
                      candidate_td=float(getattr(config, 'candidate_td_scale', .1)))
        if legacy_heads:
            scales.update(candidatevalid=rec, actsem=.25 * rec)
        if self.nsr_enabled and self.feasibility_mode=='nsr':
            scales.update(nsr_condition=1.,nsr_unlock=1.,nsr_block=1.)
        if self.nsr_enabled and self.feasibility_mode=='blackbox': scales['blackbox']=1.
        if self.kb_enabled: scales['nsr_execution']=1.
        if not math.isfinite(scales['candidate_td']) or scales['candidate_td'] < 0:
            raise ValueError('candidate_td_scale must be finite and nonnegative')
        if self.teacher_bc_scale:
            scales['bc'] = self.teacher_bc_scale
        if self.condition_head_enabled:
            scales['condition'] = self.condition_effect_scale
            scales['condition_delta'] = self.condition_delta_scale
        self.scales = scales

    @property
    def ext_space(self):
        spaces = dict(super().ext_space)
        if self.teacher_bc_partial:
            spaces['bc_local_success'] = elements.Space(bool,(3,))
        if self.nsr_enabled:
            for key in NEXT_KEYS:
                shape = ((128,) if key == 'nsr_next_matched' else
                         (3,10) if 'skill' in key else (128,3,10,3))
                dtype = np.int8 if key.endswith('labels') else bool
                spaces[key] = elements.Space(dtype,shape)
        if self.kb_enabled:
            spaces.update(nsr_execution_label=elements.Space(np.float32,()),
                          nsr_execution_mask=elements.Space(bool,()))
        return spaces

    def _condition_logits(self, feat, obs, plan=None, template=False, previous=None):
        entities, robots = graph_condition_inputs(obs)
        logits = self.condition(self.feat2tensor(feat), entities, robots)
        if getattr(self.config, 'nsr_transition', False):
            from c3_condition_effect import transition_logits
            return transition_logits(logits, obs, previous)
        return logits

    def _causal_condition_logits(self, feat, obs, training):
        batch,length=obs['is_first'].shape
        flatten=lambda x:x.reshape((batch*length,*x.shape[2:]))
        origin={key:flatten(feat[key]) for key in ('deter','stoch')}
        action=dict(plan=flatten(obs['_action_plan']),
            _semantic=flatten(self._select_context(self._action_context(obs),obs['_action_plan'])))
        _,(prior,_) = self.dyn.imagine(origin,action,1,training,single=True)
        physical={key:flatten(value) for key,value in obs.items() if key in self.obs_space}
        predicted=self._condition_logits(prior,physical,action['plan'])
        return {key:value.reshape((batch,length,*value.shape[1:])) for key,value in predicted.items()}

    def _value_input(self, feat, obs, probability=None):
        belief=self.feat2tensor(feat)
        if self.cooperation_schema:
            summary=condition_summary(obs,probability)
            if probability is not None:
                summary=sg(summary,skip=self.config.ac_grads)
            belief=jnp.concatenate((belief,summary),-1)
        return belief

    def forecast_conditions(self, origin_feat, origin_obs, first_plan, horizon,
                            origin_template_actions=None, action_valid=None, *,
                            failed_open=None):
        """Open-loop PRIOR from origin only; masks identify unmatched interventions.

        Subsequent explicit actions are origin-template slots [B,H-1], never
        future-menu slots. Joint sequences use [B,H-1,R] origin slots.
        Without interventions continuation uses the predicted pool.
        rollout_mode: 0=prior_policy, 1=single, 2=joint.
        """
        if not self.nsr_enabled or self.feasibility_mode!='nsr' or type(horizon) is not int or horizon<1:
            raise ValueError('positive NSR forecast horizon required')
        if (origin_template_actions is None) != (action_valid is None):
            raise ValueError('explicit action sequence and validity mask required together')
        first_plan=jnp.asarray(first_plan,jnp.int32)
        if first_plan.shape!=origin_obs['candidate_valid'].shape[:-1]:
            raise ValueError('first action shape mismatch')
        joint = False
        if origin_template_actions is not None:
            expected=(*first_plan.shape,horizon-1)
            joint = origin_template_actions.shape == (*expected, origin_obs['nsr_robot_present'].shape[-1])
            if (not joint and origin_template_actions.shape!=expected) or action_valid.shape!=expected:
                raise ValueError('origin action sequence shape mismatch')
        state={key:origin_feat[key] for key in ('deter','stoch')}
        matched=jnp.ones_like(first_plan,bool)
        reward=jnp.zeros_like(first_plan,jnp.float32)
        discount=jnp.ones_like(reward)
        template={key:origin_obs['nsr_template_'+key] for key in SET_KEYS}
        tags = origin_obs
        incomplete = jnp.zeros_like(matched)
        if joint and horizon > 1:
            from c3_joint_actions import compose_joint
            template, tags, partial = compose_joint(origin_obs, jnp.asarray(origin_template_actions, jnp.int32))
        transition = getattr(self.config, 'nsr_transition', False)
        spatial = getattr(self.config, 'nsr_spatial_carry', 'off')
        if spatial not in ('off', 'all_hold') or (spatial != 'off' and not transition):
            raise ValueError('spatial carry requires transition mode')
        carry = getattr(self.config, 'nsr_task_carry', 'off')
        if carry not in ('off', 'hold', 'hold_move') or (carry != 'off' and not transition):
            raise ValueError('nsr_task_carry requires transition mode and off/hold/hold_move')
        route_counts = getattr(self.config, 'nsr_route_counts', None)
        if route_counts is not None and not transition:
            raise ValueError('route calibration requires transition mode')
        policy_transition = getattr(self.config, 'nsr_policy_transition', False)
        if (transition and not policy_transition) and horizon > 1 and origin_template_actions is None:
            raise ValueError('Experimental condition rollout requires an explicit action sequence')
        if route_counts is not None:
            shape = origin_obs['nsr_entity_feasibility_known'].shape[:-2]
            attempted = jnp.zeros(shape, bool) if failed_open is None else failed_open
            if attempted.shape != shape or attempted.dtype != jnp.bool_:
                raise ValueError('expected boolean failed OPEN mask [batch, entity, robot]')
            retry_scale = getattr(self.config, 'nsr_open_retry_scale', 1.)
        elif failed_open is not None:
            raise ValueError('failed OPEN history requires route calibration')
        previous = None
        trajectory = []
        for step in range(horizon):
            if step==0:
                pool=origin_obs;plan=first_plan
            elif origin_template_actions is not None:
                pool = template
                if joint:
                    plan = jnp.full_like(first_plan, step-1)
                    incomplete |= partial[..., step-1]
                else:
                    plan = jnp.asarray(origin_template_actions[...,step-1],jnp.int32)
                matched=matched & jnp.asarray(action_valid[...,step-1],bool)
            else:
                pool=self._future_pool(state,origin_obs,condition=previous)
                _,scores=self._set_policy(state,pool)
                keys = ((origin_obs['_d1_key1'], origin_obs['_d1_key2'])
                        if '_d1_key1' in origin_obs else None)
                plan,unresolved=semantic_argmax(scores['logits'],pool,keys)
                matched=matched & ~unresolved
                if getattr(self.config,'dev_trace_future',False):
                    # The same eligible templates, before and after the execution prior.
                    hold = origin_obs['nsr_template_hold']
                    valid = pool['candidate_valid']
                    active = valid & ~hold
                    raw = scores['before_prior']
                    raw_prefers_active = (jnp.max(jnp.where(active,raw,-jnp.inf),-1) >
                                          jnp.max(jnp.where(valid & hold,raw,-jnp.inf),-1))
                    chosen_hold = jnp.take_along_axis(hold,plan[...,None],-1)[...,0]
                    trajectory.append(jnp.stack((chosen_hold,active.any(-1),raw_prefers_active),-1))
            valid=jnp.asarray(pool['candidate_valid'],bool)
            safe=jnp.clip(plan,0,valid.shape[-1]-1)
            matched=matched & (plan>=0) & (plan<valid.shape[-1]) & jnp.take_along_axis(
                valid,safe[...,None],-1)[...,0]
            context = (origin_obs['_d1_context'] if step and '_d1_context' in origin_obs
                       else self._action_context(pool))
            action=dict(plan=safe,_semantic=self._select_context(context,safe))
            _,(state,_) = self.dyn.imagine(state,action,1,False,single=True)
            if transition or step == horizon - 1:
                logits = self._condition_logits(state, origin_obs, safe, step > 0, previous)
                if transition:
                    from c3_condition_effect import forecast_events
                    events = forecast_events(logits, origin_obs, previous)
                    if route_counts is not None:
                        from c3_route_calibration import calibrate_reach, open_attempts
                        attempted, retry = open_attempts(tags, safe, step > 0, attempted)
                        logits, events = calibrate_reach(
                            logits, tags, safe, step > 0, previous, route_counts,
                            retry, retry_scale, events=events)
                    if step > 0 and (carry != 'off' or spatial != 'off'):
                        from c3_condition_carry import retain_conditions
                        condition, kept = retain_conditions(
                            logits['condition'], previous_logits, tags,
                            safe, matched, carry, spatial, return_mask=True)
                        logits = dict(logits, condition=condition)
                        events = {k: jnp.where(kept, 0., v) for k, v in events.items()}
                    previous_logits = logits['condition']
                    previous = jax.nn.sigmoid(logits['condition'])
            inp=self.feat2tensor(state)
            reward=reward+discount*self.rew(inp,1).pred()
            discount=discount*(1 if self.config.contdisc else 1-1/self.config.horizon)*self.con(inp,1).prob(1)
        probabilities={key:jax.nn.sigmoid(value) for key,value in logits.items()}
        if transition:
            probabilities.update(events)
        # Safe dummy transitions preserve JIT shapes; unavailable rows are never
        # exposed as forecasts or silently reinterpreted as HOLD interventions.
        probabilities={key:jnp.where(matched[...,None,None,None,None],value,jnp.nan)
                       for key,value in probabilities.items()}
        if trajectory:
            probabilities['future_trace'] = jnp.stack(trajectory,-2)
        return dict(probabilities,state=state,matched=matched,reward=reward,discount=discount,
                    skill_only=incomplete,
                    rollout_mode=jnp.asarray(2 if joint else int(origin_template_actions is not None),jnp.int32))

    def _project_rollout_templates(self, obs):
        # Future gates only remove rows from this structural vocabulary.
        # Encode once per decision, never cache a state-dependent probability.
        pool = {key:obs['nsr_template_'+key] for key in SET_KEYS}
        kappa,features,weakest = candidate_kb(obs,obs['nsr_template_entity'],
            obs['nsr_template_skill'],obs['nsr_template_mapped'],with_weakest=True)
        action, empirical = self.execution_residual.project_templates(pool,features)
        first,second = descriptor_tiebreak(pool)
        return dict(_d1_encoded=self.pol.encode_candidates(pool), _d1_context=self._action_context(pool),
                    _d1_key1=first, _d1_key2=second, _d1_action=action, _d1_empirical=empirical,
                    _d1_kappa=kappa, _d1_weakest=weakest)

    def _rerank_policy(self, feat, obs, scores):
        calibrated = getattr(self, 'd1_calibrated', False)
        if calibrated:
            slots,mask,ambiguous = fast_shortlist(scores['logits'],obs,
                scores['ready'] & (scores['execution_probability'] > 0))
        else:
            slots,mask,ambiguous = legal_shortlist(scores['logits'],obs)
        if self.plan_horizon:
            batch=slots.shape[0]
            shared = obs
            if calibrated and self.plan_horizon > 1 and 'nsr_template_candidate_valid' in obs:
                shared = dict(obs, **self._project_rollout_templates(obs))
            repeated={key:jnp.repeat(value,8,axis=0) for key,value in shared.items()}
            origin={key:jnp.repeat(feat[key],8,axis=0) for key in ('deter','stoch')}
            predicted=self.forecast_conditions(origin,repeated,slots.reshape(-1),self.plan_horizon)
            offset,scale=self.valnorm.stats()
            values=(predicted['reward']+predicted['discount']*(
                self.slowval(self._value_input(predicted['state'],repeated,predicted['condition']),1).pred()*scale+offset)).reshape(batch,8)
            conditions=predicted['condition'].reshape((batch,8,*predicted['condition'].shape[1:]))
            matched=predicted['matched'].reshape(batch,8)
        else:
            values=jnp.take_along_axis(scores['logits'],slots,-1)
            conditions=jnp.full((slots.shape[0],8,*obs['nsr_entity_feasibility'].shape[1:]),jnp.nan)
            matched=jnp.ones_like(mask)
        shortlist, forecast = mask, values
        extra = {}
        if self.plan_horizon and calibrated:
            gather = lambda key: jnp.take_along_axis(scores[key],slots,-1)
            # Preserve the forecast mask before scores acquire a finite padding sentinel.
            mask = mask & matched & jnp.isfinite(values)
            values,extra = calibrated_scores(values, mask, gather('execution_probability'),
                                       gather('failure_evidence'), self.plan_risk_weight,
                                       ready=gather('ready'), return_parts=True)
        elif self.plan_horizon:
            values=risk_adjusted_return(values,slots,scores,self.plan_risk_weight,
                                        getattr(self,'final_risk_mode','log'))
        mask=mask & matched & jnp.isfinite(values)
        # No new action can enter: scatter only into originally legal slots.
        selected=jnp.arange(obs['candidate_valid'].shape[-1])==slots[...,None]
        ranked=jnp.max(jnp.where(selected & mask[...,None],values[...,None],-1e30),-2)
        eligible=obs['candidate_valid'] & jnp.any(selected & mask[...,None],-2)
        empty=~jnp.any(eligible,-1) | ambiguous
        ranked=jnp.where(empty[...,None],scores['logits'],ranked)
        if self.plan_horizon and 'future_trace' in predicted:
            extra['future_trace'] = predicted['future_trace'].reshape(batch,8,self.plan_horizon-1,3)
        return ranked,dict(slots=slots,shortlist=shortlist,forecast=forecast,valid=mask,value=values,**extra,
            condition=conditions,fallback=empty,shortlist_ambiguous=ambiguous)

    def _future_pool(self, feat, obs, sampled_valid=None, condition=None):
        if self.feasibility_mode!='nsr':
            pool={key:obs['nsr_template_'+key] for key in SET_KEYS}
            structural=pool['candidate_valid']
            probability=(jax.nn.sigmoid(self.blackbox(self.feat2tensor(feat),pool))
                if self.feasibility_mode=='blackbox' else jnp.ones_like(structural,jnp.float32))
            valid=structural & (probability>=.5)
            hold=obs['nsr_template_hold'] & structural
            empty=~jnp.any(valid & ~hold,-1)
            if self.feasibility_mode=='blackbox': valid=jnp.where(empty[...,None],hold,valid)
            return dict(pool,candidate_valid=valid,_nsr_rule_prob=probability,
                _nsr_success_prob=probability,_nsr_condition=jnp.full_like(obs['nsr_entity_feasibility'],.5),
                _nsr_empty_mask=empty,_nsr_soft_fallback=jnp.zeros_like(empty),
                _nsr_fallback_hold=empty if self.feasibility_mode=='blackbox' else jnp.zeros_like(empty))
        if condition is None:
            condition = jax.nn.sigmoid(self._condition_logits(feat,obs)['condition'])
        if getattr(self,'d1_calibrated',False) and self.imag_fallback_topk:
            from c3_d1_scoring import lazy_template_pool
            pool,result = lazy_template_pool(obs, condition, self.plan_tau,
                self.plan_score_mode, self.imag_fallback_topk)
        else:
            pool,result = imagined_template_pool(
                obs, condition, self.plan_tau, recover=self.recover_uncertain,
                score_mode=self.plan_score_mode, fallback_topk=self.imag_fallback_topk)
        # A gate score is not a joint success label. Use it only as an
        # imagination prior; keep the execution and condition losses separate.
        proposal = result['gate_score']
        if self.kb_enabled:
            if '_d1_encoded' in obs:
                kappa, weakest, features = obs['_d1_kappa'], obs['_d1_weakest'], None
                pool = dict(pool, **{k:obs[k] for k in ('_d1_encoded','_d1_action','_d1_empirical')})
            else:
                kappa,features,weakest=candidate_kb(obs,obs['nsr_template_entity'],obs['nsr_template_skill'],obs['nsr_template_mapped'],with_weakest=True)
            # semantic_descriptor zeroes masked candidates. Encode the same
            # templates as at sampling even if the batched threshold flips.
            residual_pool = pool if sampled_valid is None else dict(pool, candidate_valid=sampled_valid)
            residual=self.execution_residual(self.feat2tensor(feat),residual_pool,features)
            proposal=proposal*decision_reliability(
                kappa,residual,self.lambda_res,self.failure_gain,weakest)
        if getattr(self,'d1_calibrated',False):
            pool = dict(pool, _d1_hold=obs['nsr_template_hold'],
                        _d1_failure=kb_failure_evidence(weakest))
        return dict(pool,_nsr_condition=condition,_nsr_rule_prob=result['rule_prob'],
                    _nsr_success_prob=proposal, _nsr_max_gate=result['max_gate'],
                    _nsr_strict_empty=result['strict_empty'], _nsr_recovered=result['recovered'],
                    _nsr_structural_count=result['structural_count'], _nsr_supported_count=result['supported_count'],
                    _nsr_max_rule=result['max_rule'],
                    _nsr_empty_mask=result['empty_mask'],_nsr_fallback_hold=result['fallback_hold'])

    def _set_policy(self, feat, obs):
        result = self.pol(self.feat2tensor(feat), obs)
        if self.kb_enabled and 'kb_reliability' in obs:
            kappa,features,weakest=candidate_kb(obs,obs['nsr_candidate_entity'],obs['nsr_candidate_skill'],obs['nsr_candidate_mapped'],with_weakest=True)
            residual=self.execution_residual(self.feat2tensor(feat),obs,features)
            risk=decision_reliability(kappa,residual,self.lambda_res,self.failure_gain,weakest)
            rules=DifferentiableFeasibilityReasoner()(
                jnp.where(obs['nsr_entity_feasibility_known'],obs['nsr_entity_feasibility'],.5),
                obs['nsr_entity_feasibility_applicable'],obs['nsr_entity_feasibility_applicability_known'],
                obs['nsr_entity_feasibility_known'],obs['nsr_candidate_entity'],obs['nsr_candidate_skill'],
                obs['nsr_candidate_mapped'],obs['nsr_skill_avail'],obs['nsr_skill_avail_known'])
            risk=rules['rule_prob']*risk
            result['execution_probability']=risk
            result['raw_logits'] = result['logits']
            # Keep the full penalty on known zeros. Tune only positive estimates.
            weight = getattr(self, 'actor_risk_weight', self.plan_risk_weight)
            # Reuse these terms for evaluation diagnostics on the real menu.
            result.update(kappa=kappa, residual=residual, rule=rules['rule_prob'],
                          rule_known=rules['known'])
            if getattr(self,'d1_calibrated',False):
                result.update(ready=ready_controls(obs),failure_evidence=kb_failure_evidence(weakest))
                result['logits'] = calibrated_scores(result['raw_logits'], obs['candidate_valid'],
                    risk, result['failure_evidence'], weight, ready=result['ready'])
            else:
                result['logits'] += actor_risk_penalty(risk, weight, getattr(self,'actor_risk_mode','log'))
        if '_nsr_rule_prob' in obs:
            if getattr(self.config,'dev_trace_future',False):
                result['before_prior'] = result['logits']
            if getattr(self,'d1_calibrated',False):
                result['logits'] = calibrated_scores(result['logits'], obs['candidate_valid'],
                    obs['_nsr_success_prob'], obs['_d1_failure'], self.actor_risk_weight,
                    hold=obs['_d1_hold'])
            else:
                bias = jnp.log(jnp.maximum(obs.get('_nsr_success_prob',obs['_nsr_rule_prob']),1e-8))
                result['logits'] = jnp.where(jnp.asarray(obs['candidate_valid'], bool), result['logits'] + bias, -1e30)
        return {'plan': embodied.jax.outs.Categorical(result['logits'])}, result

    def _select_context(self, context, plan):
        # Actual menus and declared future vocabularies have different K.
        return jnp.take_along_axis(jnp.asarray(context,jnp.float32),
            jnp.asarray(plan,jnp.int32)[...,None,None],axis=-2).squeeze(-2)

    def _condition_candidate_valid(self, belief, pool):
        """Replace the old slot-validity head with the [E,R,10,3] forecast."""
        from types import SimpleNamespace
        from graph_scorer.c3.world_model.candidate_feasibility import (
            candidate_channel_probability, candidate_condition_mask)
        logits = self.cond(belief, pool.get('condition_query_id', pool['condition_entity_id']))
        mapping = SimpleNamespace(
            row=pool['condition_candidate_row'],
            skill=pool['condition_candidate_skill'],
            required=pool['condition_candidate_required'],
            hold_slot=pool['condition_hold_slot'])
        channel_logits = candidate_channel_probability(
            logits, mapping.row, mapping.skill)
        return candidate_condition_mask(
            channel_logits, mapping, pool['candidate_valid'],
            threshold=float(getattr(
                self.config, 'condition_candidate_threshold', 0.5)))

    def _action_context(self, obs):
        return (semantic_descriptor(obs) if self.action_input == 'semantic_action_v2'
                else fixed_action_context(obs))

    def init_train(self, batch_size):
        # The precompiled learner requires the carry tree to remain identical
        # after every update, including the previous physical descriptor.
        return self.init_policy(batch_size)

    def init_report(self, batch_size):
        return self.init_policy(batch_size)

    def policy(self, carry, obs, mode='train'):
        enc_carry, dyn_carry, dec_carry, prevact = carry
        enc_carry, enc_entry, tokens = self.enc(enc_carry, obs, obs['is_first'],
                                              training=False, single=True)
        dyn_carry, dyn_entry, feat = self.dyn.observe(dyn_carry, tokens, prevact,
            obs['is_first'], training=False, single=True)
        policy, scores = self._set_policy(feat, obs)
        actor_logits = scores['logits']
        rerank=None
        if self.rerank_enabled and self.plan_horizon:
            logits,rerank=self._rerank_policy(feat,obs,scores)
            scores=dict(scores,logits=logits)
            policy={'plan':embodied.jax.outs.Categorical(logits)}
        if mode == 'eval':
            plan, unresolved = semantic_argmax(scores['logits'], obs)
            act = {'plan': plan}
        else:
            act, unresolved = sample(policy), jnp.zeros_like(obs['is_first'], bool)
        fullact = dict(act, _semantic=self._select_context(self._action_context(obs), act['plan']))
        out = {'log/policy_logits': scores['logits'],
               'log/candidate_value': scores['value'],
               'log/candidate_td_std': scores['uncertainty'],
               'log/empty_candidates': ~scores['has_valid'],
               'log/unresolved_semantic_tie': unresolved}
        if self.kb_enabled and mode == 'eval':
            out['log/nsr_raw_actor'] = scores['raw_logits']
            out['log/nsr_adjusted_actor'] = actor_logits
        if rerank is not None:
            out.update({'log/nsr_rerank_'+key:value for key,value in rerank.items()})
            out['log/nsr_plan_horizon']=jnp.full_like(obs['is_first'],self.plan_horizon,dtype=jnp.int32)
        if self.cooperation_schema:
            out['log/nsr_critic_summary']=condition_summary(obs)
        if self.nsr_enabled and self.feasibility_mode=='nsr':
            if self.kb_enabled:
                rules = dict(rule_prob=scores['rule'],known=scores['rule_known'])
            else:
                p=jnp.where(obs['nsr_entity_feasibility_known'],obs['nsr_entity_feasibility'],.5)
                rules=DifferentiableFeasibilityReasoner()(p,
                    obs['nsr_entity_feasibility_applicable'],obs['nsr_entity_feasibility_applicability_known'],
                    obs['nsr_entity_feasibility_known'],obs['nsr_candidate_entity'],obs['nsr_candidate_skill'],
                    obs['nsr_candidate_mapped'],obs['nsr_skill_avail'],obs['nsr_skill_avail_known'])
            out['log/nsr_current_rule_prob']=rules['rule_prob']
            out['log/nsr_current_rule_known']=rules['known']
            if self.kb_enabled:
                kappa,residual=scores['kappa'],scores['residual']
                odds=jnp.exp(jnp.clip(self.lambda_res*residual,-30.,30.))
                out['log/nsr_decision_probability']=scores['execution_probability']
                probability = scores['execution_probability']
                invalid = ~jnp.isfinite(probability) | (probability < 0) | (probability > 1)
                out['log/invalid_execution_probability'] = jnp.any(invalid & obs['candidate_valid'], -1)
                out['log/nsr_kappa']=kappa
                out['log/nsr_execution_residual']=residual
                out['log/nsr_success_prob']=rules['rule_prob']*(kappa*odds/(1-kappa+kappa*odds))
        if self.teacher_bc_scale:
            out['teacher_mask'] = jnp.zeros_like(obs['is_first'], bool)
        if mode == 'eval':
            out['log/belief'] = self.feat2tensor(feat)
            out['log/belief_deter'] = feat['deter']
            out['log/belief_stoch'] = feat['stoch']
        if self.config.replay_context:
            out.update(elements.tree.flatdict(dict(enc=enc_entry, dyn=dyn_entry, dec={})))
        out['finite'] = elements.tree.flatdict(jax.tree.map(
            lambda x: jnp.isfinite(x).all(range(1, x.ndim)),
            dict(tokens=tokens, feat=feat, scores=scores)))
        return (enc_carry, dyn_carry, dec_carry, fullact), act, out

    def _apply_replay_context(self, carry, data):
        previous = carry[-1]
        carry, obs, prevact, stepid = UpstreamAgent._apply_replay_context(self, carry, data)
        context = self._action_context(data)
        offset = int(self.config.replay_context)
        if offset:
            previous_context = context[:, offset - 1:-1]
        else:
            selected = self._select_context(context, data['plan'])
            initial = previous.get('_semantic', jnp.zeros_like(selected[:, 0]))
            selected = jnp.concatenate((initial[:, None], selected[:, :-1]), 1)
            previous_context = None
        prevact = dict(prevact)
        prevact['_semantic'] = (self._select_context(previous_context, prevact['plan'])
                                if offset else selected)
        obs = dict(obs, _action_plan=data['plan'][:, offset:])
        if self.nsr_enabled:
            missing=set(NEXT_KEYS)-set(data)
            if missing: raise ValueError('NSR target schema v2 fields missing: '+str(sorted(missing)))
            obs.update({key:data[key][:,offset:] for key in NEXT_KEYS})
        if self.kb_enabled: obs.update({key:data[key][:,offset:] for key in EXEC_KEYS})
        if self.teacher_bc_partial:
            obs['bc_local_success'] = data['bc_local_success'][:,offset:]
        return carry, obs, prevact, stepid

    def train(self, carry, data):
        carry, outs, metrics = GraphAgent.train(self, carry, data)
        last = dict(carry[-1])
        last['_semantic'] = self._select_context(self._action_context(data), data['plan'])[:, -1]
        return (*carry[:-1], last), outs, metrics

    def report(self, carry, data):
        # The legacy report assumes packed slot candidates. Do not silently
        # reinterpret semantic tensors or label old reports as new results.
        base, obs, prevact, _ = self._apply_replay_context(carry, data)
        teacher_plan,teacher_mask=self._teacher_supervision(data,obs)
        _, (new_carry, _, _, metrics) = self.loss(base, obs, prevact, False,teacher_plan,teacher_mask)
        last = {key: data[key][:, -1] for key in self.act_space}
        last['_semantic'] = self._select_context(self._action_context(data), data['plan'])[:, -1]
        return (*new_carry, last), metrics

    def loss(self, carry, obs, prevact, training, teacher_plan=None, teacher_mask=None):
        enc, dyn, dec = carry
        reset = obs['is_first']
        batch, length = reset.shape
        enc, enc_entry, tokens = self.enc(enc, obs, reset, training)
        dyn, dyn_entry, losses, feat, metrics = self.dyn.loss(dyn, tokens, prevact, reset, training)
        if self.condition_head_enabled:
            condition_action = (
                prevact.get('_semantic') if isinstance(prevact, dict) else None)
            (losses['condition'], losses['condition_delta'],
             condition_metrics) = self.cond.loss(feat, obs, condition_action)
            metrics.update(condition_metrics)
        dec, dec_entry, recons = self.dec(dec, feat, reset, training)
        belief = self.feat2tensor(feat)
        losses['rew'] = self.rew(sg(belief, skip=self.config.reward_grad), 2).loss(obs['reward'])
        continuation = f32(~obs['is_terminal'])
        if self.config.contdisc:
            continuation *= 1 - 1 / self.config.horizon
        losses['con'] = self.con(belief, 2).loss(continuation)
        for key, recon in recons.items():
            target = obs['candidate_valid'] if key == 'candidatevalid' else obs[key]
            if key == 'graphnodes':
                losses[key], losses['nodestate'] = semantic_graph_reconstruction(
                    jnp.asarray(target, jnp.float32), recon.output.pred(),
                    jnp.asarray(obs['graphmask'], jnp.float32),
                    jnp.asarray(obs['graphtypes'], jnp.int32))
                continue
            losses[key] = recon.loss(sg(target))
        valid = jnp.asarray(obs['candidate_valid'], jnp.float32)
        if self.action_input == 'legacy_identity_semantic':
            context = self._action_context(obs)
            error = jnp.square(self.dyn.predict_action_contexts(feat) - sg(context)).mean(-1)
            losses['actsem'] = (error * valid).sum(-1) / jnp.maximum(valid.sum(-1), 1.)

        if self.nsr_enabled and self.feasibility_mode=='nsr':
            # One-step PRIOR from posterior(t) + actual action(t). The target
            # observation(t+1) never enters this forecast or its physical inputs.
            predicted=self._causal_condition_logits(feat,obs,training)
            active=obs['nsr_entity_present'][..., :,None,None,None] & obs['nsr_robot_present'][...,None,:,None,None]
            mask=obs['nsr_next_mask'] & active & obs['nsr_next_matched'][...,:,None,None,None] & ~obs['is_last'][...,None,None,None,None]
            effects,audit=condition_effect_loss(predicted,obs['nsr_entity_feasibility'],
                obs['nsr_entity_feasibility_known'] & active,obs['nsr_next_labels'],mask,
                transition=getattr(self.config, 'nsr_transition', False),
                unweighted=getattr(self.config, 'nsr_policy_transition', False))
            losses.update({'nsr_'+key:value for key,value in effects.items()})
            metrics.update(audit)
            metrics['nsr/next_skill_supervised']=obs['nsr_next_skill_mask'].sum().astype(jnp.float32)
            forecast = jax.nn.sigmoid(predicted['condition'])
            metrics['nsr/forecast_mean'] = forecast.mean()  # legacy, includes padding
            for i, name in enumerate(('reach', 'contact', 'ready')):
                valid_channel = mask[..., i]
                count = valid_channel.sum()
                metrics['nsr/'+name+'_count'] = count.astype(jnp.float32)
                metrics['nsr/'+name+'_mean'] = jnp.where(
                    valid_channel, forecast[..., i], 0.).sum() / jnp.maximum(count, 1)
                error = forecast[..., i] - obs['nsr_next_labels'][..., i]
                metrics['nsr/'+name+'_brier'] = jnp.where(
                    valid_channel, error**2, 0.).sum() / jnp.maximum(count, 1)

        if self.nsr_enabled and self.feasibility_mode=='blackbox':
            flatten=lambda x:x.reshape((batch*length,*x.shape[2:]))
            origin={key:flatten(feat[key]) for key in ('deter','stoch')}
            action=dict(plan=flatten(obs['_action_plan']),
                _semantic=flatten(self._select_context(self._action_context(obs),obs['_action_plan'])))
            _,(prior,_) = self.dyn.imagine(origin,action,1,training,single=True)
            physical={key:flatten(obs[key]) for key in SET_KEYS}
            logits=self.blackbox(self.feat2tensor(prior),physical).reshape((batch,length,self.plans))
            target,mask=covered_future_target(obs)
            clean=jnp.where(mask,logits,0.)
            losses['blackbox']=jnp.where(mask,jax.nn.softplus(clean)-jnp.where(mask,target,0.)*clean,0.).sum()/jnp.maximum(mask.sum(),1)
            metrics['blackbox/covered_supervised']=mask.sum().astype(jnp.float32)

        if self.kb_enabled:
            # Pre-action posterior(t), descriptors(t), KB(t) predict actual receipt(t+1).
            kappa,features=candidate_kb(obs,obs['nsr_candidate_entity'],obs['nsr_candidate_skill'],obs['nsr_candidate_mapped'])
            residual=self.execution_residual(belief,obs,features)
            action=obs['_action_plan'][...,None]
            pick=lambda x:jnp.take_along_axis(x,action,-1)[...,0]
            base=jnp.clip(pick(kappa),1e-6,1-1e-6)
            delivered_mask=obs['nsr_execution_mask'] & ~obs['is_last']
            mask=empirical_training_mask(pick(kappa),delivered_mask)
            losses['nsr_execution']=execution_success_loss(jnp.log(base)-jnp.log1p(-base),
                pick(residual),obs['nsr_execution_label'],mask,self.lambda_res)
            metrics['nsr/execution_delivered']=delivered_mask.sum().astype(jnp.float32)
            metrics['nsr/execution_supervised']=mask.sum().astype(jnp.float32)
            metrics['nsr/execution_residual_abs']=jnp.abs(residual).mean()

        # Shared per-candidate value and positive TD residual scale. This is
        # value uncertainty, NOT calibrated physical-feasibility probability.
        real = self.pol(sg(belief), obs)
        plan = jnp.asarray(obs['_action_plan'], jnp.int32)
        chosen = lambda value: jnp.take_along_axis(value, plan[..., None], -1)[..., 0]
        mean = chosen(real['value'])
        std = jnp.maximum(chosen(real['uncertainty']), 1e-3)
        offset, scale = self.valnorm.stats()
        nextval = self.val(sg(self._value_input(feat,obs)), 2).pred() * scale + offset
        target = sg(obs['reward'][:, 1:] + (1 - 1 / self.config.horizon) *
                    (~obs['is_terminal'][:, 1:]) * nextval[:, 1:])
        usable = (~obs['is_last'][:, :-1] & ~obs['is_first'][:, 1:] &
                  chosen(obs['candidate_valid'])[:, :-1])
        residual = (target - mean[:, :-1]) / std[:, :-1]
        nll = .5 * jnp.square(residual) + jnp.log(std[:, :-1])
        losses['candidate_td'] = jnp.pad(jnp.where(usable, nll, 0.), ((0, 0), (0, 1)))
        if self.teacher_bc_scale:
            if teacher_plan is None or teacher_mask is None:
                raise ValueError('semantic_set BC requires explicit teacher provenance')
            bc_scores = real['logits']
            from c3_semantic_teacher import semantic_bc_policy, confirmed_interactions, selected_skills
            step=self.opt.step.read().astype(jnp.float32)
            keep,distribution,policy_metrics=semantic_bc_policy(
                bc_scores,sg(real['value']),obs,teacher_plan,teacher_mask,
                self.teacher_bc_filter_enabled,self.teacher_bc_filter_margin,
                self.teacher_bc_soft_targets, use_receipts=self.teacher_bc_receipts,
                guard_interactions=self.teacher_bc_guarded,
                verified_only=self.teacher_bc_guarded and self.teacher_bc_partial,
                filter_active=step >= self.teacher_bc_filter_warmup_updates)
            safe_plan = jnp.clip(teacher_plan, 0, valid.shape[-1] - 1)
            skills = selected_skills(obs, safe_plan)
            is_interaction = jnp.any((skills >= 4) & (skills <= 8), -1)
            if self.teacher_bc_guarded:
                confirmed = keep & confirmed_interactions(obs, safe_plan)
                row_weights = jnp.where(confirmed,self.teacher_bc_interaction_weight,1.)
                metrics['bc/confirmed_interactions'] = confirmed.sum().astype(jnp.float32)
            elif self.teacher_bc_receipts:
                confirmed = keep & confirmed_interactions(obs, safe_plan)
                count = confirmed.sum()
                boost = jnp.clip((keep.sum() - count) / jnp.maximum(count, 1), 1., 4.)
                row_weights = jnp.where(confirmed, jnp.maximum(boost,self.teacher_bc_interaction_weight), 1.)
                metrics['bc/confirmed_interactions'] = count.astype(jnp.float32)
            else:
                row_weights = jnp.where(is_interaction,self.teacher_bc_interaction_weight,1.)
            group = None
            if self.d1_calibrated:
                from c3_semantic_teacher import interaction_group
                group = interaction_group(obs, safe_plan, skills) & confirmed[...,None]
            losses['bc'], bc_metrics = teacher_behavior_cloning(
                bc_scores, obs['candidate_valid'], teacher_plan, keep, obs['is_last'],
                target_distribution=distribution,row_weights=row_weights,semantic_group=group)
            if self.teacher_bc_partial:
                from c3_semantic_teacher import partial_bc_loss
                local, rows = partial_bc_loss(bc_scores, obs, teacher_plan, teacher_mask,
                    protect_interactions=self.d1_calibrated)
                losses['bc'] += .25 * local
                metrics['bc/partial_rows'] = rows
                metrics['bc/partial_loss'] = local.mean()
            fraction=(jnp.minimum(step/self.teacher_bc_anneal_updates,1.)
                      if self.teacher_bc_anneal_updates else jnp.asarray(0.))
            effective=self.teacher_bc_scale+fraction*(self.teacher_bc_final_scale-self.teacher_bc_scale)
            losses['bc']=losses['bc']*(effective/self.teacher_bc_scale)
            usable_mask=keep & ~obs['is_last'] & (teacher_plan>=0) & (teacher_plan<obs['candidate_valid'].shape[-1])
            w_eff=usable_mask.astype(jnp.float32)*row_weights
            w_inter=(usable_mask & is_interaction).astype(jnp.float32)*row_weights
            pred_plan=jnp.argmax(jnp.where(obs['candidate_valid'],bc_scores,-1e30),-1).astype(jnp.int32)
            inter_acc=((pred_plan==teacher_plan)&usable_mask&is_interaction).astype(jnp.float32).sum()/jnp.maximum((usable_mask&is_interaction).astype(jnp.float32).sum(),1.)
            metrics.update(bc_metrics)
            metrics.update(policy_metrics)
            metrics.update({
                'bc/effective_scale':effective,'bc/anneal_update':step,
                'bc/interaction_weight_share':w_inter.sum()/jnp.maximum(w_eff.sum(),1.),
                'bc/interaction_accuracy':inter_acc})

        keep = min(self.config.imag_last or length, length)
        horizon = self.config.imag_length
        starts = self.dyn.starts(dyn_entry, dyn, keep)
        if self.nsr_enabled:
            template_obs = {key:obs[key][:,-keep:].reshape((batch*keep,*obs[key].shape[2:]))
                            for key in self.obs_space}
            def policyfn(state):
                future=jax.tree.map(sg, self._future_pool(jax.tree.map(sg, state), template_obs))
                distribution,_=self._set_policy(state,future)
                action=sample(distribution)
                action['_candidatevalid'] = future['candidate_valid']
                for name in ('empty_mask', 'fallback_hold', 'strict_empty', 'recovered',
                             'structural_count', 'supported_count', 'max_rule', 'max_gate'):
                    if '_nsr_' + name in future:
                        action['_nsr_' + name] = future['_nsr_' + name]
                action['_semantic']=self._select_context(self._action_context(future),action['plan'])
                return action
        else:
            extra_keys = ()
            if self.condition_candidate_mask:
                from graph_scorer.c3.world_model.condition_effect_probe import CANDIDATE_KEYS
                extra_keys = (*CANDIDATE_KEYS, 'condition_entity_id')
                if 'condition_query_id' in obs:
                    extra_keys = (*extra_keys, 'condition_query_id')
            pool = {key: obs[key][:, -keep:].reshape((batch * keep, *obs[key].shape[2:]))
                    for key in (*SET_KEYS, *extra_keys)}
            pool_context = self._action_context(pool)
            def active_pool(state, source):
                if not self.condition_candidate_mask:
                    return source
                valid, _, _ = self._condition_candidate_valid(state, source)
                return dict(source, candidate_valid=valid)
            def policyfn(state):
                current = active_pool(state, pool)
                distribution, _ = self._set_policy(state, current)
                action = sample(distribution)
                action['_candidatevalid'] = current['candidate_valid']
                action['_semantic'] = self._select_context(pool_context, action['plan'])
                return action
        _, imgfeat, imgprev = self.dyn.imagine(starts, policyfn, horizon, training)
        first = jax.tree.map(lambda x: x[:, -keep:].reshape((batch * keep, 1, *x.shape[2:])), feat)
        imgfeat = concat([sg(first, skip=self.config.ac_grads), sg(imgfeat)], 1)
        last = jax.tree.map(lambda x: x[:, None], policyfn(jax.tree.map(lambda x: x[:, -1], imgfeat)))
        imgact = concat([imgprev, last], 1)
        if self.nsr_enabled:
            repeated_obs={key:jnp.broadcast_to(value[:,None],(batch*keep,horizon+1,*value.shape[1:]))
                          for key,value in template_obs.items()}
            structural = repeated_obs['nsr_template_candidate_valid']
            repeated=jax.tree.map(sg, self._future_pool(imgfeat,repeated_obs,sampled_valid=imgact['_candidatevalid']))
        else:
            repeated = {key: jnp.broadcast_to(value[:, None],
                        (batch * keep, horizon + 1, *value.shape[1:])) for key, value in pool.items()}
            structural = repeated['candidate_valid']
            if self.condition_candidate_mask:
                observed_valid = repeated['candidate_valid']
                masked_valid, empty, fallback = self._condition_candidate_valid(
                    imgfeat, repeated)
                repeated = dict(repeated, candidate_valid=masked_valid)
                metrics['imag/condition_empty_mask_rate'] = (
                    empty.astype(jnp.float32).mean())
                metrics['imag/condition_fallback_hold_rate'] = (
                    fallback.astype(jnp.float32).mean())
                kept = (masked_valid & observed_valid).astype(jnp.float32).sum()
                metrics['imag/condition_masked_fraction'] = (
                    1.0 - kept / jnp.maximum(
                        observed_valid.astype(jnp.float32).sum(), 1.0))
        repeated, support_metrics = align_imagined_support(repeated, imgact, structural)
        metrics.update(support_metrics)
        distribution, _ = self._set_policy(imgfeat, repeated)
        inp = self.feat2tensor(imgfeat)
        value_inp=(self._value_input(imgfeat,repeated_obs,repeated['_nsr_condition'])
                   if self.nsr_enabled else inp)
        imagined, imagined_out, imagined_metrics = imag_loss(
            {'plan': imgact['plan']}, self.rew(inp, 2).pred(), self.con(inp, 2).prob(1),
            distribution, self.val(value_inp, 2), self.slowval(value_inp, 2), self.retnorm,
            self.valnorm, self.advnorm, update=training, contdisc=self.config.contdisc,
            horizon=self.config.horizon, **self.config.imag_loss)
        losses.update({key: value.mean(1).reshape(batch, keep) for key, value in imagined.items()})
        metrics.update(imagined_metrics)
        metrics['imag/frozen_current_pool'] = jnp.asarray(0. if self.nsr_enabled else 1.)
        if self.nsr_enabled:
            metrics['imag/nsr_template_pool'] = jnp.asarray(1.)
            if self.feasibility_mode == 'nsr':
                for name in ('strict_empty', 'recovered', 'structural_count', 'supported_count', 'max_rule', 'max_gate'):
                    metrics['imag/nsr_'+name] = imgact['_nsr_'+name].astype(jnp.float32).mean()
                # Exclude the bootstrap-only state from policy diagnostics.
                choices = repeated['candidate_valid'][:, :-1].sum(-1)
                metrics['imag/nsr_choice_rate'] = (choices > 1).astype(jnp.float32).mean()
                metrics['imag/nsr_policy_entropy'] = distribution['plan'].entropy()[:, :-1].mean()
                metrics['imag/nsr_abs_policy'] = jnp.abs(imagined['policy']).mean()
            metrics['imag/nsr_empty_mask'] = imgact['_nsr_empty_mask'].astype(jnp.float32).mean()
            metrics['imag/nsr_fallback_hold'] = imgact['_nsr_fallback_hold'].astype(jnp.float32).mean()
        metrics['set/unknown_candidate_fraction'] = (obs['candidate_unknown'] * valid).sum() / jnp.maximum(valid.sum(), 1.)
        if self.config.repval_loss:
            state = sg(feat, skip=self.config.repval_grad)
            sliced = lambda x: x[:, -keep:]
            rep_losses, _, rep_metrics = repl_loss(
                sliced(obs['is_last']), sliced(obs['is_terminal']), sliced(obs['reward']),
                imagined_out['ret'][:, 0].reshape(batch, keep),
                self.val(self._value_input(jax.tree.map(sliced,state),jax.tree.map(sliced,obs)), 2),
                self.slowval(self._value_input(jax.tree.map(sliced,state),jax.tree.map(sliced,obs)), 2),
                self.valnorm, update=training, horizon=self.config.horizon, **self.config.repl_loss)
            losses.update(rep_losses)
            metrics.update(prefix(rep_metrics, 'reploss'))
        assert set(losses) == set(self.scales), (sorted(losses), sorted(self.scales))
        metrics.update({f'loss/{key}': value.mean() for key, value in losses.items()})
        total = sum(value.mean() * self.scales[key] for key, value in losses.items())
        return total, ((enc, dyn, dec), (enc_entry, dyn_entry, dec_entry),
                       dict(tokens=tokens, repfeat=feat, losses=losses), metrics)


def create_graph_agent(obs_space, act_space, config):
    actor_type = getattr(config, 'actor_type', 'legacy_actor')
    if actor_type == 'legacy_actor':
        return GraphAgent(obs_space, act_space, config)
    if actor_type == 'semantic_set':
        return SemanticSetAgent(obs_space, act_space, config)
    raise ValueError(f'unknown actor_type: {actor_type}')
