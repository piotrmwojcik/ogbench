"""CRL with Delphic world models for monitoring delphic uncertainty (no pessimism).

The CRL agent is agents/crl.py, unchanged: `update` calls CRLAgent.update on the CRL keys of the batch (the same jitted
function and inputs as plain CRL), then trains the world models (utils/delphic_wm.py) in a separate step. The world
models read the CRL goal encoder with a stop-gradient and never change the CRL parameters, and the dataset draws the
world windows with its own random generator, so the CRL batches, parameters and actions are those of plain CRL with
the same seed. Evaluation calls only the CRL actor.

World losses (one world w, B windows of L steps, bootstrap heads b = 1..n_b, each on a random 80% of the windows):

    L_w = n_b * kl_weight * KL(q_w(z | window) || p_w(z))
          + sum_b [ q_weight * NCE_b + pi_weight * NLL_b ],
    NCE_b = mean over steps t and pairs (i, j) of BCE(f_{w,b}(s_{i,t}, a_{i,t}, g_{j,t}, z_i), [i == j]),
    NLL_b = -mean over steps of log pi_{b,w,b}(a_{i,t} | s_{i,t}, g_i, z_i),

with f_{w,b} = q_{w,b}(z, s, a)^T sg(psi(g)) / sqrt(d) and g_{i,t} a future state of step t of window i. The worlds
have disjoint parameters, so minimising sum_w L_w trains each world on its own loss (as the source's loop does).
"""

import functools
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from agents.crl import CRLAgent
from agents.crl import get_config as crl_get_config
from utils.delphic_wm import (
    WINDOW_KEYS,
    WorldModel,
    gaussian_kl,
    gaussian_log_prob,
    logmeanexp,
    world_settings,
)
from utils.flax_utils import nonpytree_field


class DelphicWMCRLAgent(flax.struct.PyTreeNode):
    """Plain CRL plus W Delphic world models trained alongside it."""

    crl: CRLAgent
    wm_params: Any  # World-model parameters, stacked on a leading world axis W.
    wm_opt_state: Any
    z_mask: Any  # (W, D): active latent coordinates of each world.
    prior_log_std: Any  # (W, D): log-std of each world's prior.
    rng: Any
    wm_def: Any = nonpytree_field()
    wm_tx: Any = nonpytree_field()
    config: Any = nonpytree_field()

    def goal_reps(self, goals):
        """CRL goal representations psi(g) of the first critic ensemble member, without gradient: (N, o) -> (N, d)."""
        actions = jnp.zeros((goals.shape[0], self.config['action_dim']), goals.dtype)
        _, _, psi = self.crl.network.select('critic')(goals, goals, actions, info=True)
        return jax.lax.stop_gradient(psi[0])

    def world_loss(self, wm_params, batch, rng):
        obs = batch['window_observations']  # (B, L, o)
        actions = batch['window_actions']  # (B, L, a)
        mask = batch['window_mask']  # (B, L)
        policy_goals = batch['window_goals']  # (B, o)
        batch_size, steps = mask.shape
        num_worlds, latent_dim = self.z_mask.shape
        num_boot = self.config['wm_num_bootstraps']
        psi = self.goal_reps(batch['window_value_goals'].reshape(batch_size * steps, -1)).reshape(batch_size, steps, -1)
        sqrt_d = jnp.sqrt(psi.shape[-1])

        eps_rng, boot_rng = jax.random.split(rng)
        eps = jax.random.normal(eps_rng, (num_worlds, batch_size, latent_dim))
        boot = jax.random.bernoulli(boot_rng, self.config['wm_boot_frac'], (num_worlds, num_boot, batch_size))
        boot = boot.astype(jnp.float32)
        labels = jnp.eye(batch_size)
        pair_mask = mask.T[:, :, None] * mask.T[:, None, :]  # (L, B, B)

        def one_world(params, z_mask, prior_log_std, eps, boot):
            mean, log_std = self.wm_def.apply({'params': params}, obs, actions, mask, method=WorldModel.encode)
            mean, log_std = mean * z_mask, log_std * z_mask
            z = z_mask * (mean + jnp.exp(log_std) * eps)
            q, pi_mean, pi_log_std = self.wm_def.apply(
                {'params': params}, z, obs, actions, policy_goals, method=WorldModel.heads
            )
            logits = jnp.einsum('bitk,jtk->btij', q, psi) / sqrt_d  # (n_b, L, B, B)
            bce = optax.sigmoid_binary_cross_entropy(logits, labels)
            q_weights = pair_mask[None] * boot[:, None, :, None]
            q_loss = jnp.sum(bce * q_weights, axis=(1, 2, 3)) / jnp.maximum(jnp.sum(q_weights, axis=(1, 2, 3)), 1.0)
            pi_ll = gaussian_log_prob(actions, pi_mean, pi_log_std)  # (n_b, B, L)
            pi_weights = mask[None] * boot[:, :, None]
            pi_nll = -jnp.sum(pi_ll * pi_weights, axis=(1, 2)) / jnp.maximum(jnp.sum(pi_weights, axis=(1, 2)), 1.0)
            kl = jnp.mean(gaussian_kl(mean, log_std, prior_log_std, z_mask))
            loss = num_boot * self.config['wm_kl_weight'] * kl + jnp.sum(
                self.config['wm_q_weight'] * q_loss + self.config['wm_pi_weight'] * pi_nll
            )
            correct = (jnp.argmax(logits, axis=-1) == jnp.arange(batch_size)) * mask.T[None]
            info = dict(
                loss=loss,
                q_loss=q_loss.mean(),
                pi_nll=pi_nll.mean(),
                kl=kl,
                q_categorical_accuracy=correct.sum() / jnp.maximum(num_boot * mask.sum(), 1.0),
                posterior_std=jnp.sum(jnp.exp(log_std) * z_mask) / jnp.maximum(batch_size * z_mask.sum(), 1.0),
            )
            return loss, info

        losses, infos = jax.vmap(one_world)(wm_params, self.z_mask, self.prior_log_std, eps, boot)
        info = {k: v.mean() for k, v in infos.items()}
        for w in range(num_worlds):
            for k in ('q_loss', 'pi_nll', 'kl'):
                info[f'world{w}_{k}'] = infos[k][w]
        return jnp.sum(losses), info

    @jax.jit
    def world_update(self, batch):
        new_rng, rng = jax.random.split(self.rng)
        grads, info = jax.grad(self.world_loss, has_aux=True)(self.wm_params, batch, rng)
        updates, new_opt_state = self.wm_tx.update(grads, self.wm_opt_state, self.wm_params)
        new_params = optax.apply_updates(self.wm_params, updates)
        return self.replace(wm_params=new_params, wm_opt_state=new_opt_state, rng=new_rng), info

    @jax.jit
    def world_eval_loss(self, batch):
        return self.world_loss(self.wm_params, batch, jax.random.PRNGKey(0))

    def update(self, batch):
        """CRL update (unchanged, on the CRL keys only), then a world-model update with the same CRL parameters."""
        crl_batch = {k: v for k, v in batch.items() if k not in WINDOW_KEYS}
        world_batch = {k: batch[k] for k in WINDOW_KEYS}
        new_crl, info = self.crl.update(crl_batch)
        agent, world_info = self.world_update(world_batch)
        info = dict(info)
        info.update({f'wm/{k}': v for k, v in world_info.items()})
        return agent.replace(crl=new_crl), info

    def total_loss(self, batch, grad_params=None, rng=None):
        """CRL loss and information (as CRL), plus the world-model losses (for validation logging)."""
        crl_batch = {k: v for k, v in batch.items() if k not in WINDOW_KEYS}
        loss, info = self.crl.total_loss(crl_batch, grad_params, rng=rng)
        _, world_info = self.world_eval_loss({k: batch[k] for k in WINDOW_KEYS})
        info = dict(info)
        info.update({f'wm/{k}': v for k, v in world_info.items()})
        return loss, info

    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        """Actions of the CRL actor (the world models are not used)."""
        return self.crl.sample_actions(observations, goals=goals, seed=seed, temperature=temperature)

    @functools.partial(jax.jit, static_argnames=('use_actor',))
    def delphic_scores(self, batch, use_actor=False):
        """Per-world log counterfactual values of (s, a, g) and their variances over worlds.

        a is the dataset action, or the CRL actor's action if use_actor. The learned policy pi in the importance ratio
        is the CRL actor. Each (s, a, g) has the window that starts at s.
        """
        obs, goals = batch['observations'], batch['value_goals']
        dist = self.crl.network.select('actor')(obs, goals)
        actions = jnp.clip(dist.mode(), -1, 1) if use_actor else batch['actions']
        res = self.world_scores(batch, actions, log_pi=dist.log_prob(actions))
        res['base'] = jnp.mean(self.crl.network.select('critic')(obs, goals, actions), axis=0)  # CRL score.
        return res

    def world_scores(self, batch, actions, log_pi=None):
        """Per-world log values of (s, a, g) under the world models, and their variances over worlds (traced inside
        the jitted callers). Without log_pi (no learned policy) the importance-weighted values (is_*) are left out.
        """
        obs, goals = batch['observations'], batch['value_goals']
        psi = self.goal_reps(goals)  # (B, d)
        sqrt_d = jnp.sqrt(psi.shape[-1])

        num_worlds, latent_dim = self.z_mask.shape
        num_samples = self.config['wm_eval_samples']
        batch_size = obs.shape[0]
        post_rng, prior_rng = jax.random.split(jax.random.PRNGKey(0))
        eps_post = jax.random.normal(post_rng, (num_worlds, num_samples, batch_size, latent_dim))
        eps_prior = jax.random.normal(prior_rng, (num_worlds, num_samples, batch_size, latent_dim))

        def one_world(params, z_mask, prior_log_std, eps_post, eps_prior):
            mean, log_std = self.wm_def.apply(
                {'params': params},
                batch['window_observations'],
                batch['window_actions'],
                batch['window_mask'],
                method=WorldModel.encode,
            )
            z_post = z_mask * (mean[None] + jnp.exp(log_std)[None] * eps_post)  # (N, B, D)
            z_prior = z_mask * jnp.exp(prior_log_std) * eps_prior

            def at(z):
                q, pi_mean, pi_log_std = self.wm_def.apply(
                    {'params': params},
                    z,
                    obs[:, None],
                    actions[:, None],
                    batch['window_goals'],
                    method=WorldModel.heads,
                )
                f = jnp.einsum('bik,ik->bi', q[:, :, 0], psi) / sqrt_d  # (n_b, B)
                log_pi_b = logmeanexp(gaussian_log_prob(actions, pi_mean[:, :, 0], pi_log_std[:, :, 0]), axis=0)
                return f, logmeanexp(f, axis=0), log_pi_b

            f_post, log_q_post, log_pi_b = jax.lax.map(at, z_post)  # (N, n_b, B), (N, B), (N, B)
            _, log_q_prior, _ = jax.lax.map(at, z_prior)
            out = dict(
                obs_scores=logmeanexp(log_q_post, axis=0),
                prior_scores=logmeanexp(log_q_prior, axis=0),
                epistemic=jnp.mean(jnp.var(f_post, axis=1), axis=0),
            )
            if log_pi is not None:
                log_ratio = log_pi[None] - log_pi_b
                out['is_scores'] = logmeanexp(log_ratio + log_q_post, axis=0)
                out['log_ratio'] = jnp.mean(log_ratio, axis=0)
            return out

        res = jax.vmap(one_world)(self.wm_params, self.z_mask, self.prior_log_std, eps_post, eps_prior)
        out = dict(
            prior_scores=res['prior_scores'],
            obs_scores=res['obs_scores'],
            prior_var=jnp.var(res['prior_scores'], axis=0),
            obs_var=jnp.var(res['obs_scores'], axis=0),
            epistemic=jnp.mean(res['epistemic'], axis=0),
            latent_dims=jnp.sum(self.z_mask, axis=-1),
        )
        if log_pi is not None:
            out.update(
                is_scores=res['is_scores'],
                log_ratio=res['log_ratio'],
                is_var=jnp.var(res['is_scores'], axis=0),
            )
        return out

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        """Create the agent. The CRL part is CRLAgent.create with the same seed, so it starts as plain CRL does."""
        crl = CRLAgent.create(seed, ex_observations, ex_actions, config)

        action_dim = ex_actions.shape[-1]
        num_worlds = config['num_worlds']
        z_mask, prior_log_std = world_settings(num_worlds, config['wm_latent_dims'], config['wm_prior_vars'], seed)
        wm_def = WorldModel(
            hidden_dims=tuple(config['wm_hidden_dims']),
            latent_dim=z_mask.shape[1],
            repr_dim=config['latent_dim'],
            action_dim=action_dim,
            num_bootstraps=config['wm_num_bootstraps'],
        )
        window_len = config['window_len']
        ex_obs = jnp.zeros((1, window_len, ex_observations.shape[-1]))
        ex_act = jnp.zeros((1, window_len, action_dim))
        ex_mask = jnp.ones((1, window_len))
        ex_goals = jnp.zeros((1, ex_observations.shape[-1]))
        rng = jax.random.fold_in(jax.random.PRNGKey(seed), 1)
        rng, init_rng = jax.random.split(rng)
        keys = jax.random.split(init_rng, num_worlds)
        wm_params = jax.vmap(lambda k: wm_def.init(k, ex_obs, ex_act, ex_mask, ex_goals)['params'])(keys)
        wm_tx = optax.adam(learning_rate=config['wm_lr'])

        config = dict(config)
        config['action_dim'] = action_dim
        return cls(
            crl=crl,
            wm_params=wm_params,
            wm_opt_state=wm_tx.init(wm_params),
            z_mask=jnp.asarray(z_mask),
            prior_log_std=jnp.asarray(prior_log_std),
            rng=rng,
            wm_def=wm_def,
            wm_tx=wm_tx,
            config=flax.core.FrozenDict(**config),
        )


def get_config():
    config = crl_get_config().to_dict()  # CRL hyperparameters, unchanged.
    config.update(
        dict(
            agent_name='delphic_wm_crl',
            dataset_class='DelphicWMDataset',
            # World models (defaults from the released code and the paper's Appendix C).
            num_worlds=10,  # Worlds W (paper: 10 for sepsis, 15 for ICU; released code: 5).
            wm_num_bootstraps=5,  # Bootstrap Q and pi heads per world (epistemic uncertainty).
            wm_boot_frac=0.8,  # Fraction of the windows each bootstrap head trains on (released code: 0.8).
            wm_latent_dims=(1, 2, 4, 8, 16),  # Latent dimensions to draw from, one per world (paper).
            wm_prior_vars=(1.0, 0.1, 0.01),  # Prior variances to draw from, one per latent coordinate (paper).
            wm_hidden_dims=(128, 64, 32),  # Encoder layers; decoders use them reversed (released code).
            wm_kl_weight=1e-2,  # KL weight (released code).
            wm_pi_weight=1.0,  # Behavior-policy log-likelihood weight (released code).
            wm_q_weight=1.0,  # Weight of the contrastive Q loss.
            wm_lr=4e-4,  # World-model learning rate (released code).
            wm_batch_size=256,  # Windows per world-model update (the first rows of the CRL batch).
            wm_eval_samples=8,  # z samples per world for the delphic estimates.
            window_len=20,  # Steps per window (released code: max_len=20).
            window_seed=0,  # Seed of the window sampler (separate from the CRL batch sampler).
            teleport_threshold=1.0,  # x-y jump above which a step counts as a teleport (for the evaluation subsets).
        )
    )
    return ml_collections.ConfigDict(config)
