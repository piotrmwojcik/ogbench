"""Networks, data windows and monitoring for Delphic CRL (see agents/delphic_crl.py).

Delphic CRL keeps the CRL critic f(s, a, g) = phi(s, a)^T psi(g) / sqrt(d) and adds, for each possible world w and
hidden context z, a low-rank operator M_{w,z} = I + U diag(c_{w,z}) V^T on the shared latent space:

    f_{w,z}(s, a, g) = phi(s, a)^T M_{w,z} psi(g) / sqrt(d) = f(s, a, g) + c_{w,z}^T (U^T phi * V^T psi) / sqrt(d).

Each world explains the data through its contexts with a behavior-policy head pi_w(a | s, g, z) and a teleport-landing
head T_w(landing | s, z) and a context prior nu_w(z). Ordinary (non-teleport) dynamics are shared by all worlds and
contexts, so they do not enter the world likelihoods. Worlds differ in which mechanisms depend on z:

    'unconfounded': z only selects the teleport landing; the expert's actions do not depend on it.
    'confounded':   z selects the landing and the expert's actions depend on it (the expert knows the landing).

Delphic uncertainty is the disagreement between worlds of the context-marginalized scores
f_w = log sum_z b_w(z) exp(f_{w,z}), with b_w = nu_w (pre-action belief) for counterfactual scores and b_w the posterior
given the observed window for observational scores.
"""

from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from utils.datasets import GCDataset
from utils.networks import MLP, ensemblize

WORLD_TYPES = ('unconfounded', 'confounded')


def gaussian_log_prob(x, mean, log_std):
    """Log density of a diagonal Gaussian, summed over the last axis."""
    return jnp.sum(-0.5 * ((x - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)


class DelphicBilinearCritic(nn.Module):
    """CRL bilinear critic (an ensemble of two, as in CRL) with the shared low-rank factors U and V.

    Called like GCBilinearValue, it returns the CRL critic f(s, a, g) with shape (2, B), so the CRL actor loss uses it
    unchanged. With info=True it also returns phi, psi (2, B, d) and the projections p = U^T phi, q = V^T psi (2, B, r);
    detach_projections stops their gradients into the encoders (not into U and V).
    """

    hidden_dims: Sequence[int]
    latent_dim: int
    rank: int
    layer_norm: bool = True

    def setup(self):
        mlp = ensemblize(MLP, 2)
        self.phi = mlp((*self.hidden_dims, self.latent_dim), activate_final=False, layer_norm=self.layer_norm)
        self.psi = mlp((*self.hidden_dims, self.latent_dim), activate_final=False, layer_norm=self.layer_norm)
        init = nn.initializers.normal(stddev=1.0 / np.sqrt(self.latent_dim))
        self.U = self.param('U', init, (2, self.latent_dim, self.rank))
        self.V = self.param('V', init, (2, self.latent_dim, self.rank))

    def __call__(self, observations, goals, actions, info=False, detach_projections=False):
        phi = self.phi(jnp.concatenate([observations, actions], axis=-1))
        psi = self.psi(goals)
        v = (phi * psi).sum(axis=-1) / jnp.sqrt(self.latent_dim)
        if not info:
            return v
        if detach_projections:  # Gradients of p and q reach U and V but not the encoders.
            p = jnp.einsum('ebd,edr->ebr', jax.lax.stop_gradient(phi), self.U)
            q = jnp.einsum('ebd,edr->ebr', jax.lax.stop_gradient(psi), self.V)
        else:
            p = jnp.einsum('ebd,edr->ebr', phi, self.U)
            q = jnp.einsum('ebd,edr->ebr', psi, self.V)
        return v, phi, psi, p, q


class WorldModels(nn.Module):
    """Context codes, context priors and the behavior-policy and landing heads of all possible worlds.

    Called without a window, it returns the codes c (W, K, r) and the log priors log nu (W, K). With a window (a dict
    with the keys of DelphicGCDataset.add_windows), it also returns the window log-likelihoods under each world and
    context, log p_w(window | z) with shape (W, K, B), split into the policy and landing parts.
    """

    world_types: Sequence[str]
    num_contexts: int
    rank: int
    hidden_dims: Sequence[int]
    action_dim: int
    learn_prior: bool = True

    def setup(self):
        num_worlds = len(self.world_types)
        self.codes = self.param('codes', nn.initializers.normal(stddev=1.0), (num_worlds, self.num_contexts, self.rank))
        if self.learn_prior:
            self.prior_logits = self.param('prior_logits', nn.initializers.zeros, (num_worlds, self.num_contexts))
        self.policy_nets = [
            MLP((*self.hidden_dims, self.action_dim), activate_final=False, layer_norm=True) for _ in self.world_types
        ]
        self.landing_nets = [
            MLP((*self.hidden_dims, 2), activate_final=False, layer_norm=True) for _ in self.world_types
        ]
        self.policy_log_std = self.param('policy_log_std', nn.initializers.zeros, (num_worlds, self.action_dim))
        self.landing_log_std = self.param('landing_log_std', nn.initializers.zeros, (num_worlds, 2))

    def log_prior(self):
        if self.learn_prior:
            return jax.nn.log_softmax(self.prior_logits, axis=-1)
        return jnp.full((len(self.world_types), self.num_contexts), -jnp.log(self.num_contexts))

    def __call__(self, window=None):
        log_prior = self.log_prior()
        if window is None:
            return dict(codes=self.codes, log_prior=log_prior)

        obs = window['window_observations']  # (B, L, o)
        actions = window['window_actions']  # (B, L, a)
        goals = jnp.broadcast_to(window['window_goals'][:, None, :], obs.shape)  # (B, L, o)
        mask = window['window_mask']  # (B, L)
        teleport = window['window_teleport']  # (B, L)
        batch_shape = (self.num_contexts, *obs.shape[:2])

        def with_codes(x, w):
            codes = jnp.broadcast_to(self.codes[w][:, None, None, :], (*batch_shape, self.rank))
            return jnp.concatenate([jnp.broadcast_to(x, (*batch_shape, x.shape[-1])), codes], axis=-1)

        policy_lls, landing_lls = [], []
        for w, world_type in enumerate(self.world_types):
            assert world_type in WORLD_TYPES, f'Unknown world type {world_type}; use one of {WORLD_TYPES}.'
            policy_inputs = jnp.concatenate([obs, goals], axis=-1)
            if world_type == 'confounded':
                action_mean = self.policy_nets[w](with_codes(policy_inputs, w))  # (K, B, L, a)
            else:
                action_mean = jnp.broadcast_to(self.policy_nets[w](policy_inputs), (*batch_shape, self.action_dim))
            policy_ll = gaussian_log_prob(actions, action_mean, self.policy_log_std[w])  # (K, B, L)
            landing_mean = self.landing_nets[w](with_codes(obs, w))  # (K, B, L, 2)
            landing_ll = gaussian_log_prob(window['window_next_xy'], landing_mean, self.landing_log_std[w])
            policy_lls.append(jnp.sum(policy_ll * mask, axis=-1))
            landing_lls.append(jnp.sum(landing_ll * teleport, axis=-1))
        policy_ll = jnp.stack(policy_lls)  # (W, K, B)
        landing_ll = jnp.stack(landing_lls)
        return dict(
            codes=self.codes,
            log_prior=log_prior,
            log_lik=policy_ll + landing_ll,
            policy_log_lik=policy_ll,
            landing_log_lik=landing_ll,
        )


class SharedDynamics(nn.Module):
    """Predicts s_{t+1} - s_t from the shared state-action representation phi(s_t, a_t)."""

    hidden_dims: Sequence[int]
    obs_dim: int

    @nn.compact
    def __call__(self, phi):
        return MLP((*self.hidden_dims, self.obs_dim), activate_final=False, layer_norm=True)(phi)


def world_scores(conditional, log_belief):
    """Context-marginalized scores f_w = log sum_z b_w(z) exp(f_{w,z}).

    Args:
        conditional: Conditional scores f_{w,z}, shape (W, K, B).
        log_belief: Log context beliefs, shape (W, K) or (W, K, B).
    """
    if log_belief.ndim == 2:
        log_belief = log_belief[:, :, None]
    return jax.scipy.special.logsumexp(conditional + log_belief, axis=1)


def world_variance(scores):
    """Disagreement between worlds: the (biased) variance over the world axis of scores with shape (W, B)."""
    return jnp.var(scores, axis=0)


class DelphicGCDataset(GCDataset):
    """GCDataset that also returns, for each sampled transition, the window of the next `window_len` transitions.

    Extra keys (B = batch size, L = window_len):
        window_observations, window_actions: s_t and a_t for t = i, ..., i + L - 1, shape (B, L, .).
        window_next_xy: x-y position after each step, shape (B, L, 2).
        window_mask: 1 for steps inside the trajectory, shape (B, L).
        window_teleport: 1 for steps that teleported (x-y jump above teleport_threshold), shape (B, L).
        window_goals: goal of the behavior-policy head, a state after the window (geometric offset), shape (B, o).
    """

    def __post_init__(self):
        super().__post_init__()
        assert self.config['frame_stack'] is None, 'DelphicGCDataset does not support frame stacking.'
        obs = self.dataset['observations']
        jumps = np.linalg.norm(obs[1:, :2] - obs[:-1, :2], axis=-1)
        valid = self.dataset['valids'][:-1] > 0 if 'valids' in self.dataset else np.ones(len(jumps), dtype=bool)
        self.teleports = np.concatenate([(jumps > self.config['teleport_threshold']) & valid, [False]])

    def sample(self, batch_size, idxs=None, evaluation=False):
        if idxs is None:
            idxs = self.dataset.get_random_idxs(batch_size)
        batch = super().sample(batch_size, idxs, evaluation)
        self.add_windows(batch, idxs)
        return batch

    def add_windows(self, batch, idxs):
        obs = self.dataset['observations']
        window_len = self.config['window_len']
        final = self.terminal_locs[np.searchsorted(self.terminal_locs, idxs)]
        steps = idxs[:, None] + np.arange(window_len)[None, :]
        mask = steps <= final[:, None]
        steps = np.minimum(steps, final[:, None])
        batch['window_observations'] = obs[steps]
        batch['window_actions'] = self.dataset['actions'][steps]
        batch['window_next_xy'] = obs[steps + 1, :2]
        batch['window_mask'] = mask.astype(np.float32)
        batch['window_teleport'] = (self.teleports[steps] & mask).astype(np.float32)
        offsets = np.random.geometric(p=1 - self.config['discount'], size=len(idxs))
        batch['window_goals'] = obs[np.minimum(idxs + window_len - 1 + offsets, final)]


WINDOW_KEYS = (
    'window_observations',
    'window_actions',
    'window_next_xy',
    'window_mask',
    'window_teleport',
    'window_goals',
)

SUBSETS = ('teleport', 'approach', 'alternative', 'ordinary')


def build_eval_set(gc_dataset, env, per_subset=256, seed=0):
    """Fixed evaluation tuples (s, a, g) with their windows, in four subsets, drawn once from `gc_dataset`.

    Subsets (steps counted along the trajectory; holes = the black holes of the teleport maze):
        teleport:    a teleport happens within the next 5 steps (the action dives).
        approach:    the next teleport is 5 to 49 steps ahead.
        alternative: within 1.5 cells of a black hole, but no teleport in the next 100 steps (walks past).
        ordinary:    more than 3 cells from both black holes and no teleport in the next 100 steps.
    Goals are future states of the same trajectory (geometric offsets, as the critic's positives).

    Returns:
        (batch, masks): the batch (dict of arrays, as DelphicGCDataset.sample) and a dict of boolean subset masks.
    """
    info = env.unwrapped._teleport_info
    assert info is not None, 'Delphic monitoring needs the teleport maze.'
    holes = np.asarray(info['teleport_in_xys'], dtype=np.float32)
    unit = env.unwrapped._maze_unit

    obs = gc_dataset.dataset['observations']
    n = len(obs)
    final = gc_dataset.terminal_locs[np.searchsorted(gc_dataset.terminal_locs, np.arange(n))]
    # Steps to the next teleport in the same trajectory (inf if none).
    tele_idxs = np.nonzero(gc_dataset.teleports)[0]
    pos = np.searchsorted(tele_idxs, np.arange(n))
    next_tele = np.where(pos < len(tele_idxs), tele_idxs[np.minimum(pos, len(tele_idxs) - 1)], n + 10**9)
    steps_to = np.where(next_tele <= final, next_tele - np.arange(n), np.inf)
    hole_dist = np.min(np.linalg.norm(obs[:, None, :2] - holes[None], axis=-1), axis=1)
    valid = gc_dataset.dataset['valids'] > 0 if 'valids' in gc_dataset.dataset else np.ones(n, dtype=bool)
    room = final - np.arange(n) >= 100  # The 100-step look-ahead stays inside the trajectory.

    candidates = {
        'teleport': valid & (steps_to < 5),
        'approach': valid & (steps_to >= 5) & (steps_to < 50),
        'alternative': valid & room & (steps_to >= 100) & (hole_dist < 1.5 * unit),
        'ordinary': valid & room & (steps_to >= 100) & (hole_dist > 3 * unit),
    }
    rng = np.random.default_rng(seed)
    idxs, labels = [], []
    for name in SUBSETS:
        (cand,) = np.nonzero(candidates[name])
        chosen = rng.choice(cand, size=min(per_subset, len(cand)), replace=False)
        idxs.append(chosen)
        labels += [name] * len(chosen)
    idxs = np.concatenate(idxs)
    labels = np.array(labels)

    state = np.random.get_state()
    np.random.seed(seed)
    batch = gc_dataset.sample(len(idxs), idxs=idxs, evaluation=True)
    np.random.set_state(state)
    masks = {name: labels == name for name in SUBSETS}
    return batch, masks


def summarize(values, masks, prefix):
    """Mean, std, p95 and max of `values` (B,), and the mean in each subset."""
    values = np.asarray(values)
    out = {
        f'{prefix}/mean': float(values.mean()),
        f'{prefix}/std': float(values.std()),
        f'{prefix}/p95': float(np.quantile(values, 0.95)),
        f'{prefix}/max': float(values.max()),
    }
    for name, mask in masks.items():
        if mask.any():
            out[f'{prefix}/{name}'] = float(values[mask].mean())
    return out


def delphic_metrics(agent, eval_batch, masks):
    """Delphic-uncertainty metrics of `agent` on the fixed evaluation set (see agents/delphic_crl.py)."""
    data = jax.device_get(agent.delphic_scores(eval_batch))
    actor = jax.device_get(agent.delphic_actor_scores(eval_batch['observations'], eval_batch['value_goals']))

    metrics = {}
    # Counterfactual (pre-action belief = prior) scores for the dataset actions: the delphic-uncertainty proxy.
    metrics.update(summarize(data['cf_var'], masks, 'delphic'))
    metrics.update(summarize(actor['cf_var'], masks, 'delphic_actor'))
    metrics['delphic/actor'] = metrics['delphic_actor/mean']
    metrics['world/observational_var'] = float(data['obs_var'].mean())
    metrics['world/counterfactual_var'] = float(data['cf_var'].mean())
    for name, mask in masks.items():
        if mask.any():
            metrics[f'world/observational_var_{name}'] = float(data['obs_var'][mask].mean())
    # World-specific scores per subset (to spot world collapse) and the CRL score for reference.
    for w in range(data['cf_scores'].shape[0]):
        for name, mask in masks.items():
            if mask.any():
                metrics[f'world{w}/score_{name}'] = float(data['cf_scores'][w][mask].mean())
                metrics[f'world{w}/actor_score_{name}'] = float(actor['cf_scores'][w][mask].mean())
        metrics[f'world{w}/nll'] = float(data['nll'][w])
        prior = np.exp(data['log_prior'][w])
        for z, p in enumerate(prior):
            metrics[f'world{w}/prior_{z}'] = float(p)
    for name, mask in masks.items():
        if mask.any():
            metrics[f'crl/score_{name}'] = float(data['base'][mask].mean())
    metrics['world/latent_distance'] = float(data['latent_distance'])
    return metrics
