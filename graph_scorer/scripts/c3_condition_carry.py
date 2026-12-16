"""Pure JAX update for the three C1 channels. No simulator or future inputs."""
import jax.numpy as jnp
from graph_scorer.c3.planning.feasibility_contract import SKILLS


def retain_conditions(current, previous, obs, template_plan, matched, task_mode, spatial_mode, *, return_mask=False):
    """Reuse previous *logits* only on supported origin queries after step one."""
    skills = jnp.take_along_axis(
        obs['nsr_template_skill'], template_plan[..., None, None], -2)[..., 0, :]
    present = obs['nsr_robot_present']
    hold = skills == SKILLS.index('HOLD')
    all_hold = jnp.all(hold | ~present, axis=-1)
    quiet = jnp.all(hold | (skills == SKILLS.index('ASSIGN_FRONTIER')) | ~present, axis=-1)
    known = (obs['nsr_entity_feasibility_known']
             & obs['nsr_entity_feasibility_applicable']
             & obs['nsr_entity_feasibility_applicability_known']
             & obs['nsr_entity_present'][..., :, None, None, None]
             & present[..., None, :, None, None]
             & matched[..., None, None, None, None])
    task = quiet if task_mode == 'hold_move' else all_hold
    task_keep = (task_mode != 'off') & task[..., None, None, None] & known[..., 2]
    if spatial_mode == 'all_hold':
        still = all_hold[..., None] & present
    elif spatial_mode == 'off':
        still = jnp.zeros_like(hold)
    else:
        raise ValueError('unknown spatial carry mode')
    spatial_keep = still[..., None, :, None, None] & known[..., :2]
    keep = jnp.concatenate((spatial_keep, task_keep[..., None]), axis=-1)
    updated = jnp.where(keep, previous, current)
    return (updated, keep) if return_mask else updated
