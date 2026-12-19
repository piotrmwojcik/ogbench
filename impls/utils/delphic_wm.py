"""Delphic world models for CRL: a JAX port of the released Delphic ORL code (Pace et al., 2023).

Source: delphic/DelphicORL_Code/delphicORL/algos/confounding/worldmodel.py (WorldModel_QPi, EpistemicWorldModel,
CompatibleWorldModels). One world w is a variational model of a window of the data:

    encoder      q_w(z | window)          window = (s_t, a_t), t = i, ..., i + L - 1, flattened (as in the source)
    Q decoders   Q_{w,b}(s, a, g, z)      one per bootstrap b (EpistemicWorldModel)
    pi decoders  pi_{b,w,b}(a | s, g, z)  one per bootstrap b
    prior        p_w(z) = N(0, diag(s_w^2))

and the delphic uncertainty is the variance over worlds of the counterfactual value of the learned policy pi:

    Q^pi_w(s, a, g) = E_{z ~ q_w(z | window)} [ pi(a | s, g) / pi_{b,w}(a | s, g, z) * Q_w(s, a, g, z) ].

What is changed from the source, and why (everything else follows it):

  Adaptation to CRL (the source fits a scalar Q to targets from a separately fitted Q function):
    * The Q decoder outputs a representation q_{w,b}(z, s, a) in R^d, and Q_{w,b} = exp(f_{w,b}) with
      f_{w,b}(s, a, g, z) = q_{w,b}(z, s, a)^T psi(g) / sqrt(d), psi the CRL goal encoder (first ensemble member,
      stop-gradient). It is trained with CRL's binary NCE loss, the positives being future states of the window's own
      trajectory (geometric offsets): the goal-conditioned counterpart of the source's Monte Carlo returns. Scores of
      all worlds share psi, so they are comparable.
    * Goal conditioning: pi_{b,w} also takes the hindsight goal of the window (a goal-conditioned expert cannot be
      modelled without its goal; z would otherwise have to encode it).
    * Uncertainties are computed on log Q (score space): exp(f) spans orders of magnitude.
    * BatchNorm -> LayerNorm (no mutable batch statistics in the jitted update).

  Fixes of errors in the source:
    1. Sign: the source minimises the behavior-policy log-likelihood (loss = -(ll_q - pi_weight * ll_pi - ...)).
       Here the loss is -ll_q - pi_weight * ll_pi + kl_weight * KL.
    2. Decoder scale: the source uses a raw linear output as the standard deviation. Here it is exp(clipped log-std).
    3. Decoder layer order: the source reverses the shared `hidden_size` list in place, so successive decoders get
       alternating layer orders. Here every decoder uses the reversed encoder dimensions.
    4. Identical worlds with an N(0, 1) prior: the paper (App. C) varies the latent dimension over {1, 2, 4, 8, 16}
       and the prior variance of each dimension over {1, 0.1, 0.01} between worlds. Here they are drawn per world.
    5. Behavior probability: the source divides by the mean of the Gaussian policy head. Here pi_{b,w} is the density
       of a (the mean over bootstrap heads of their densities), and the ratio is computed in log space.
    6. Broken delphic prediction (`predict` does not exist; torch.mean of a list): reimplemented.

The prior-based variant of the paper's App. C (z ~ p_w(z) instead of the posterior, no importance ratio) is logged
too, as is the variance over bootstrap heads (epistemic).
"""

import dataclasses
from typing import Sequence

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

from utils.datasets import GCDataset
from utils.delphic import summarize

LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0  # Behavior-policy log-std range (as GCActor).
ENC_LOG_STD_MIN, ENC_LOG_STD_MAX = -10.0, 4.0  # Posterior log-std range (keeps exp finite).


def world_settings(num_worlds, latent_dims, prior_vars, seed):
    """Latent dimension and per-dimension prior variance of each world (paper, App. C).

    Returns:
        z_mask: (W, D) with D = max(latent_dims); 1 on the first d_w coordinates of world w.
        prior_log_std: (W, D) log standard deviation of the prior of each coordinate (0 on masked coordinates).
    """
    rng = np.random.default_rng(seed)
    max_dim = max(latent_dims)
    z_mask = np.zeros((num_worlds, max_dim), dtype=np.float32)
    prior_log_std = np.zeros((num_worlds, max_dim), dtype=np.float32)
    for w in range(num_worlds):
        dim = int(rng.choice(latent_dims))
        z_mask[w, :dim] = 1.0
        prior_log_std[w, :dim] = 0.5 * np.log(rng.choice(prior_vars, size=dim))
    return z_mask, prior_log_std


@dataclasses.dataclass
class DelphicWMDataset(GCDataset):
    """GCDataset that also returns windows for the world models.

    The CRL keys are sampled exactly as by GCDataset (same calls to the global NumPy RNG). The windows use their own
    generator, so adding them does not change the CRL batches.

    Extra keys, for the first `wm_batch_size` rows (all rows when evaluation=True); Bw rows, L = window_len:
        window_observations, window_actions: s_t, a_t for t = i, ..., i + L - 1, shape (Bw, L, .).
        window_mask: 1 for steps inside the trajectory, shape (Bw, L).
        window_value_goals: a future state of each step's trajectory (geometric offset), the positives of the
            world Q decoders, shape (Bw, L, o).
        window_goals: hindsight goal of the window's behavior policy, a state after the window, shape (Bw, o).
    """

    def __post_init__(self):
        super().__post_init__()
        assert self.config['frame_stack'] is None, 'DelphicWMDataset does not support frame stacking.'
        obs = self.dataset['observations']
        jumps = np.linalg.norm(obs[1:, :2] - obs[:-1, :2], axis=-1)
        valid = self.dataset['valids'][:-1] > 0 if 'valids' in self.dataset else np.ones(len(jumps), dtype=bool)
        # Used by the delphic evaluation set (utils/delphic.build_eval_set).
        self.teleports = np.concatenate([(jumps > self.config['teleport_threshold']) & valid, [False]])
        self.window_rng = np.random.default_rng(self.config['window_seed'])

    def sample(self, batch_size, idxs=None, evaluation=False):
        if idxs is None:
            idxs = self.dataset.get_random_idxs(batch_size)
        batch = super().sample(batch_size, idxs, evaluation)
        rows = idxs if evaluation else idxs[: self.config['wm_batch_size']]
        self.add_windows(batch, rows)
        return batch

    def add_windows(self, batch, rows):
        obs = self.dataset['observations']
        window_len = self.config['window_len']
        p = 1 - self.config['discount']
        final = self.terminal_locs[np.searchsorted(self.terminal_locs, rows)]
        steps = rows[:, None] + np.arange(window_len)[None, :]
        mask = steps <= final[:, None]
        steps = np.minimum(steps, final[:, None])
        goal_steps = np.minimum(steps + self.window_rng.geometric(p=p, size=steps.shape), final[:, None])
        batch['window_observations'] = obs[steps]
        batch['window_actions'] = self.dataset['actions'][steps]
        batch['window_mask'] = mask.astype(np.float32)
        batch['window_value_goals'] = obs[goal_steps]
        offsets = self.window_rng.geometric(p=p, size=len(rows))
        batch['window_goals'] = obs[np.minimum(rows + window_len - 1 + offsets, final)]


WINDOW_KEYS = ('window_observations', 'window_actions', 'window_mask', 'window_value_goals', 'window_goals')


class WMEncoder(nn.Module):
    """Encoder of the source (Linear -> norm -> LeakyReLU per layer; mean and log-std heads)."""

    hidden_dims: Sequence[int]
    latent_dim: int

    @nn.compact
    def __call__(self, x):
        for h in self.hidden_dims:
            x = nn.leaky_relu(nn.LayerNorm()(nn.Dense(h)(x)))
        return nn.Dense(self.latent_dim)(x), nn.Dense(self.latent_dim)(x)


class WMDecoder(nn.Module):
    """Decoder of the source (same layers; a mean head and, if `with_scale`, a log-std head)."""

    hidden_dims: Sequence[int]
    out_dim: int
    with_scale: bool

    @nn.compact
    def __call__(self, x):
        for h in self.hidden_dims:
            x = nn.leaky_relu(nn.LayerNorm()(nn.Dense(h)(x)))
        mean = nn.Dense(self.out_dim)(x)
        if self.with_scale:
            return mean, jnp.clip(nn.Dense(self.out_dim)(x), LOG_STD_MIN, LOG_STD_MAX)
        return mean


def bootstrapped(cls, num):
    return nn.vmap(
        cls,
        variable_axes={'params': 0},
        split_rngs={'params': True},
        in_axes=None,
        out_axes=0,
        axis_size=num,
    )


class WorldModel(nn.Module):
    """One world (EpistemicWorldModel of the source, adapted to CRL)."""

    hidden_dims: Sequence[int]
    latent_dim: int  # Maximum latent dimension D; a world uses the first d_w coordinates.
    repr_dim: int  # CRL latent dimension d.
    action_dim: int
    num_bootstraps: int

    def setup(self):
        self.encoder = WMEncoder(tuple(self.hidden_dims), self.latent_dim)
        decoder_dims = tuple(reversed(self.hidden_dims))
        self.q_heads = bootstrapped(WMDecoder, self.num_bootstraps)(decoder_dims, self.repr_dim, False)
        self.pi_heads = bootstrapped(WMDecoder, self.num_bootstraps)(decoder_dims, self.action_dim, True)

    def encode(self, observations, actions, mask):
        """Posterior parameters from the flattened window (B, L, .) -> (B, D), (B, D)."""
        tokens = jnp.concatenate([observations, actions], axis=-1) * mask[..., None]
        mean, log_std = self.encoder(tokens.reshape(tokens.shape[0], -1))
        return mean, jnp.clip(log_std, ENC_LOG_STD_MIN, ENC_LOG_STD_MAX)

    def heads(self, z, observations, actions, policy_goals):
        """Decoders at every step: z (B, D), observations/actions (B, L, .), policy_goals (B, o).

        Returns q (n_b, B, L, d), pi_mean and pi_log_std (n_b, B, L, a).
        """
        steps = observations.shape[1]
        z = jnp.broadcast_to(z[:, None, :], (*observations.shape[:2], z.shape[-1]))
        goals = jnp.broadcast_to(policy_goals[:, None, :], (policy_goals.shape[0], steps, policy_goals.shape[-1]))
        q = self.q_heads(jnp.concatenate([z, observations, actions], axis=-1))
        pi_mean, pi_log_std = self.pi_heads(jnp.concatenate([z, observations, goals], axis=-1))
        return q, pi_mean, pi_log_std

    def __call__(self, observations, actions, mask, policy_goals):
        mean, _ = self.encode(observations, actions, mask)
        return self.heads(mean, observations, actions, policy_goals)


def gaussian_log_prob(x, mean, log_std):
    """Log-density of a diagonal Gaussian, summed over the last axis."""
    return jnp.sum(-0.5 * ((x - mean) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)


def gaussian_kl(mean, log_std, prior_log_std, z_mask):
    """KL(N(mean, std^2) || N(0, prior_std^2)) over the active coordinates: (B, D) -> (B,)."""
    var, prior_var = jnp.exp(2 * log_std), jnp.exp(2 * prior_log_std)
    kl = prior_log_std - log_std + (var + mean**2) / (2 * prior_var) - 0.5
    return jnp.sum(kl * z_mask, axis=-1)


def logmeanexp(x, axis):
    return jax.nn.logsumexp(x, axis=axis) - jnp.log(x.shape[axis])


def delphic_wm_metrics(agent, eval_batch, masks):
    """Delphic-uncertainty metrics of a world-model agent (delphic_wm_crl or delphic_wm_pe) on the fixed evaluation
    set. Agents without a policy (delphic_wm_pe) have no importance-weighted (delphic/) or actor (_actor) values."""
    has_policy = getattr(agent, 'evaluate_in_env', True)
    runs = [('', jax.device_get(agent.delphic_scores(eval_batch, use_actor=False)))]
    if has_policy:
        runs.append(('_actor', jax.device_get(agent.delphic_scores(eval_batch, use_actor=True))))
    data = runs[0][1]

    metrics = {}
    for prefix, res in runs:
        # Paper (Sec. 5.1): posterior z, one-step importance ratio of the learned (CRL actor) policy.
        if 'is_var' in res:
            metrics.update(summarize(res['is_var'], masks, f'delphic{prefix}'))
        # Paper (App. C): prior z, no ratio.
        metrics.update(summarize(res['prior_var'], masks, f'delphic_prior{prefix}'))
        # Variance over bootstrap heads, averaged over worlds.
        metrics.update(summarize(res['epistemic'], masks, f'epistemic{prefix}'))
        # Posterior z, no ratio: the worlds should agree here (all fit the same data).
        metrics.update(summarize(res['obs_var'], masks, f'observational{prefix}'))
    for w in range(data['prior_scores'].shape[0]):
        metrics[f'world{w}/latent_dim'] = float(data['latent_dims'][w])
        for name, mask in masks.items():
            if mask.any():
                metrics[f'world{w}/prior_score_{name}'] = float(data['prior_scores'][w][mask].mean())
                metrics[f'world{w}/obs_score_{name}'] = float(data['obs_scores'][w][mask].mean())
                if 'is_scores' in data:
                    metrics[f'world{w}/is_score_{name}'] = float(data['is_scores'][w][mask].mean())
                    metrics[f'world{w}/log_ratio_{name}'] = float(data['log_ratio'][w][mask].mean())
    for name, mask in masks.items():
        if mask.any():
            metrics[f'crl/score_{name}'] = float(data['base'][mask].mean())
    return metrics
