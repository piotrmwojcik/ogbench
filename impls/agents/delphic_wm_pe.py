"""Delphic world models fitted on policy evaluation, as stage 1 of the released Delphic ORL code (no RL, no policy).

Stage 1 of the source (scripts/train_worldmodels.py, WorldModelLearner) first fits a value function of the behavior
policy on the demonstrations (Q_hat ~ Q^{pi_beta}, supervised: no policy optimisation), then fits the world models
against it with the value function fixed. This agent does the same in two phases of one run:

  1. steps 1..pe_steps: only CRL's contrastive critic is trained (agents/crl.py's contrastive_loss; no actor loss).
     With future states of the same trajectory as positives it is a Monte Carlo estimate of the behavior policy's
     discounted occupancy, f(s, a, g) ~ log p^{pi_beta}_gamma(g | s, a) / p(g): policy evaluation of pi_beta.
  2. steps pe_steps+1..: the critic is frozen and only the world models (utils/delphic_wm.py) are trained, with the
     same losses as in agents/delphic_wm_crl.py, against the frozen goal encoder psi.

There is no learned policy, so delphic uncertainty is measured without an importance ratio (the paper's App. C
variant): the variance over worlds of S_w = log E_{z ~ p_w(z)} Q_w(s, a, g, z) at dataset actions, next to the
observational variance (z from the window's posterior) and the epistemic one (over bootstrap heads). The learned-policy
counterfactual of the paper (Sec. 5.1) belongs to the next stage, which trains a policy.

The actor parameters of the CRL network exist (CRLAgent.create) but are never trained or used.
"""

import functools

import jax
import jax.numpy as jnp
import ml_collections

from agents.delphic_wm_crl import DelphicWMCRLAgent
from agents.delphic_wm_crl import get_config as wm_crl_get_config
from utils.delphic_wm import WINDOW_KEYS

_NAN_KEYS = {}  # Info keys of each phase, from jax.eval_shape (computed once per agent configuration).


def _split(batch):
    return {k: v for k, v in batch.items() if k not in WINDOW_KEYS}, {k: batch[k] for k in WINDOW_KEYS}


class DelphicWMPEAgent(DelphicWMCRLAgent):
    """A policy-evaluation critic, then W Delphic world models fitted against it (frozen)."""

    evaluate_in_env = False  # No policy: main.py skips the environment evaluation.

    def critic_loss(self, crl_batch, grad_params):
        loss, info = self.crl.contrastive_loss(crl_batch, grad_params, 'critic')
        return loss, {f'critic/{k}': v for k, v in info.items()}

    @jax.jit
    def critic_eval_loss(self, crl_batch):
        return self.critic_loss(crl_batch, None)

    @jax.jit
    def critic_update(self, crl_batch):
        new_network, info = self.crl.network.apply_loss_fn(loss_fn=lambda p: self.critic_loss(crl_batch, p))
        return self.replace(crl=self.crl.replace(network=new_network)), info

    def _nan_info(self, phase, fn, *args):
        """Info of the phase that is not running, as NaN, so that every step logs the same keys (CsvLogger fixes its
        columns at the first row)."""
        key = (phase, self.z_mask.shape, tuple(jnp.shape(a) for a in jax.tree_util.tree_leaves(args)))
        if key not in _NAN_KEYS:
            _NAN_KEYS[key] = list(jax.eval_shape(fn, *args)[1])
        return {k: jnp.nan for k in _NAN_KEYS[key]}

    def update(self, batch):
        """Phase 1: a critic step. Phase 2: a world-model step with the critic frozen."""
        crl_batch, world_batch = _split(batch)
        if int(self.crl.network.step) <= self.config['pe_steps']:  # TrainState.step starts at 1.
            agent, info = self.critic_update(crl_batch)
            world_info = self._nan_info('world', self.world_eval_loss, world_batch)
            phase = 1
        else:
            agent, world_info = self.world_update(world_batch)
            info = self._nan_info('critic', self.critic_update, crl_batch)
            phase = 2
        info = dict(info, phase=phase)
        info.update({f'wm/{k}': v for k, v in world_info.items()})
        return agent, info

    def total_loss(self, batch, grad_params=None, rng=None):
        """Critic and world-model losses (for validation logging)."""
        crl_batch, world_batch = _split(batch)
        loss, info = self.critic_eval_loss(crl_batch)
        _, world_info = self.world_eval_loss(world_batch)
        info.update({f'wm/{k}': v for k, v in world_info.items()})
        return loss, info

    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        raise NotImplementedError('delphic_wm_pe has no policy (stage 1 only).')

    @functools.partial(jax.jit, static_argnames=('use_actor',))
    def delphic_scores(self, batch, use_actor=False):
        """Per-world log values of (s, a, g) at the dataset action, with the variances over worlds (no ratio: no
        policy), and the critic's score f(s, a, g) for reference. use_actor is not supported."""
        assert not use_actor, 'delphic_wm_pe has no policy.'
        obs, goals, actions = batch['observations'], batch['value_goals'], batch['actions']
        res = self.world_scores(batch, actions)
        res['base'] = jnp.mean(self.crl.network.select('critic')(obs, goals, actions), axis=0)
        return res


def get_config():
    config = wm_crl_get_config().to_dict()  # CRL critic and world-model hyperparameters as in delphic_wm_crl.
    config.update(
        dict(
            agent_name='delphic_wm_pe',
            pe_steps=500000,  # Critic (policy evaluation) steps before the world models are fitted.
        )
    )
    return ml_collections.ConfigDict(config)
