from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.delphic import DelphicBilinearCritic, SharedDynamics, WorldModels, world_scores, world_variance
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCActor


class DelphicCRLAgent(flax.struct.PyTreeNode):
    """Delphic Contrastive RL: CRL with several possible worlds that explain the hidden confounding differently.

    The actor and its DDPG+BC loss are those of CRL, on the CRL critic f(s, a, g) = phi(s, a)^T psi(g) / sqrt(d). On top
    of the shared encoders, each world w and hidden context z gets a conditional critic
    f_{w,z} = phi^T (I + U diag(c_{w,z}) V^T) psi / sqrt(d) (see utils/delphic.py), and each world explains the data
    with a context prior nu_w(z), a behavior-policy head and a teleport-landing head. Training adds to the CRL loss:

        world_coef * L_world: the contrastive loss of each f_{w,z}, each row weighted by the posterior
            b_w(z | window) of the window that follows the transition (same negatives for all worlds and contexts);
        obs_coef * L_obs:     the windows' negative log-likelihood under each world, marginalized over z (per step);
        dyn_coef * L_dyn:     prediction of s_{t+1} - s_t from phi(s_t, a_t) on non-teleport transitions.

    Monitoring (delphic_scores, delphic_actor_scores) computes, for each world, the context-marginalized score
    f_w = log sum_z b_w(z) exp(f_{w,z}) and its variance over worlds: with b_w = nu_w (counterfactual, the
    delphic-uncertainty proxy) and with b_w the posterior given the observed window (observational).
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def critic_loss(self, batch, grad_params):
        """CRL contrastive loss, conditional (world) contrastive loss, world likelihood and shared dynamics."""
        cfg = self.config
        batch_size = batch['observations'].shape[0]
        d = cfg['latent_dim']
        _, phi, psi, p, q = self.network.select('critic')(
            batch['observations'],
            batch['value_goals'],
            batch['actions'],
            info=True,
            detach_projections=cfg['detach_world_encoders'],
            params=grad_params,
        )
        logits = jnp.einsum('eik,ejk->eij', phi, psi) / jnp.sqrt(d)  # (E, B, B)
        I = jnp.eye(batch_size)
        crl_loss = optax.sigmoid_binary_cross_entropy(logits=logits, labels=I).mean()

        world = self.network.select('world')(
            {k: batch[k] for k in batch if k.startswith('window_')}, params=grad_params
        )
        joint = world['log_lik'] + world['log_prior'][:, :, None]  # (W, K, B)
        marginal = jax.scipy.special.logsumexp(joint, axis=1)  # (W, B)
        steps = jnp.maximum(batch['window_mask'].sum(axis=-1), 1.0)  # (B,)
        nll_per_step = -(marginal / steps[None]).mean(axis=1)  # (W,)
        obs_loss = nll_per_step.mean()
        posterior = jax.lax.stop_gradient(jax.nn.softmax(joint, axis=1))  # (W, K, B)

        base = jax.lax.stop_gradient(logits) if cfg['detach_world_encoders'] else logits
        low_rank = jnp.einsum('wkr,eir,ejr->wkeij', world['codes'], p, q) / jnp.sqrt(d)
        world_logits = base[None, None] + low_rank  # (W, K, E, B, B)
        world_bce = optax.sigmoid_binary_cross_entropy(logits=world_logits, labels=I)
        # Rows weighted by the posterior of their window; the posterior sums to 1 over z.
        world_loss = (world_bce.mean(axis=-1) * posterior[:, :, None, :]).sum(axis=1).mean()

        target = batch['next_observations'] - batch['observations']
        pred = self.network.select('dynamics')(phi, params=grad_params)  # (E, B, o)
        dyn_mask = batch['window_mask'][:, 0] * (1.0 - batch['window_teleport'][:, 0])
        dyn_loss = (((pred - target[None]) ** 2).mean(axis=-1) * dyn_mask[None]).sum() / (2 * dyn_mask.sum() + 1e-6)

        total = crl_loss + cfg['world_coef'] * world_loss + cfg['obs_coef'] * obs_loss + cfg['dyn_coef'] * dyn_loss

        mean_logits = logits.mean(axis=0)
        correct = jnp.argmax(mean_logits, axis=1) == jnp.arange(batch_size)
        codes = world['codes']
        info = {
            'contrastive_loss': crl_loss,
            'world_contrastive_loss': world_loss,
            'world_obs_loss': obs_loss,
            'dynamics_loss': dyn_loss,
            'categorical_accuracy': jnp.mean(correct),
            'binary_accuracy': jnp.mean((mean_logits > 0) == I),
            'logits_pos': jnp.sum(mean_logits * I) / batch_size,
            'logits_neg': jnp.sum(mean_logits * (1 - I)) / (batch_size * (batch_size - 1)),
            'low_rank_abs': jnp.abs(low_rank).mean(),
            'posterior_entropy': -(posterior * jnp.log(posterior + 1e-12)).sum(axis=1).mean(),
            'teleport_window_frac': (batch['window_teleport'].sum(axis=-1) > 0).mean(),
            'latent_distance': latent_distance(codes),
        }
        for w in range(codes.shape[0]):
            info[f'nll_world{w}'] = nll_per_step[w]
            info[f'policy_ll_world{w}'] = (world['policy_log_lik'][w].mean(axis=0) / steps).mean()
            info[f'landing_ll_world{w}'] = world['landing_log_lik'][w].mean()
            info[f'posterior_max_world{w}'] = posterior[w].max(axis=0).mean()
        return total, info

    def actor_loss(self, batch, grad_params, rng=None):
        """DDPG+BC actor loss of CRL, on the CRL critic."""
        dist = self.network.select('actor')(batch['observations'], batch['actor_goals'], params=grad_params)
        if self.config['const_std']:
            q_actions = jnp.clip(dist.mode(), -1, 1)
        else:
            q_actions = jnp.clip(dist.sample(seed=rng), -1, 1)
        q1, q2 = self.network.select('critic')(batch['observations'], batch['actor_goals'], q_actions)
        q = jnp.minimum(q1, q2)
        q_loss = -q.mean() / jax.lax.stop_gradient(jnp.abs(q).mean() + 1e-6)
        log_prob = dist.log_prob(batch['actions'])
        bc_loss = -(self.config['alpha'] * log_prob).mean()
        actor_loss = q_loss + bc_loss
        return actor_loss, {
            'actor_loss': actor_loss,
            'q_loss': q_loss,
            'bc_loss': bc_loss,
            'q_mean': q.mean(),
            'q_abs_mean': jnp.abs(q).mean(),
            'bc_log_prob': log_prob.mean(),
            'mse': jnp.mean((dist.mode() - batch['actions']) ** 2),
            'std': jnp.mean(dist.scale_diag),
        }

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        critic_loss, critic_info = self.critic_loss(batch, grad_params)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        rng, actor_rng = jax.random.split(rng)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        return critic_loss + actor_loss, info

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        """Sample actions from the actor."""
        dist = self.network.select('actor')(observations, goals, temperature=temperature)
        actions = dist.sample(seed=seed)
        return jnp.clip(actions, -1, 1)

    def conditional_scores(self, observations, goals, actions):
        """Conditional scores f_{w,z}(s, a, g) of positive pairs, averaged over the critic ensemble: (W, K, B).

        Also returns the CRL score f(s, a, g) (B,).
        """
        world = self.network.select('world')()
        v, _, _, p, q = self.network.select('critic')(observations, goals, actions, info=True)
        low_rank = jnp.einsum('wkr,ebr,ebr->wkeb', world['codes'], p, q) / jnp.sqrt(self.config['latent_dim'])
        return (v[None, None] + low_rank).mean(axis=2), v.mean(axis=0)

    @jax.jit
    def delphic_scores(self, batch):
        """World scores and their disagreement for the dataset actions of `batch` (with windows)."""
        conditional, base = self.conditional_scores(batch['observations'], batch['value_goals'], batch['actions'])
        world = self.network.select('world')({k: batch[k] for k in batch if k.startswith('window_')})
        joint = world['log_lik'] + world['log_prior'][:, :, None]
        log_posterior = jax.nn.log_softmax(joint, axis=1)
        steps = jnp.maximum(batch['window_mask'].sum(axis=-1), 1.0)
        cf_scores = world_scores(conditional, world['log_prior'])  # Pre-action belief: the prior.
        obs_scores = world_scores(conditional, log_posterior)  # Belief given the observed window.
        return dict(
            conditional=conditional,
            base=base,
            cf_scores=cf_scores,
            obs_scores=obs_scores,
            cf_var=world_variance(cf_scores),
            obs_var=world_variance(obs_scores),
            log_prior=world['log_prior'],
            nll=-(jax.scipy.special.logsumexp(joint, axis=1) / steps[None]).mean(axis=1),
            latent_distance=latent_distance(world['codes']),
        )

    @jax.jit
    def delphic_actor_scores(self, observations, goals):
        """World scores and their disagreement for the current actor's (deterministic) actions."""
        actions = jnp.clip(self.network.select('actor')(observations, goals).mode(), -1, 1)
        conditional, base = self.conditional_scores(observations, goals, actions)
        log_prior = self.network.select('world')()['log_prior']
        cf_scores = world_scores(conditional, log_prior)
        return dict(conditional=conditional, base=base, cf_scores=cf_scores, cf_var=world_variance(cf_scores))

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config, ex_batch=None):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
            ex_batch: Example batch with the window keys (from DelphicGCDataset). If None, a dummy window is used.
        """
        assert config['actor_loss'] == 'ddpgbc' and not config['discrete'] and config['encoder'] is None, (
            'Delphic CRL supports continuous actions, DDPG+BC and state observations only.'
        )
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_goals = ex_observations
        action_dim = ex_actions.shape[-1]
        obs_dim = ex_observations.shape[-1]
        world_types = tuple(t.strip() for t in config['world_types'].split(','))
        if ex_batch is None:
            n, length = ex_observations.shape[0], config['window_len']
            ex_window = dict(
                window_observations=jnp.zeros((n, length, obs_dim)),
                window_actions=jnp.zeros((n, length, action_dim)),
                window_next_xy=jnp.zeros((n, length, 2)),
                window_mask=jnp.ones((n, length)),
                window_teleport=jnp.zeros((n, length)),
                window_goals=jnp.zeros((n, obs_dim)),
            )
        else:
            ex_window = {k: ex_batch[k] for k in ex_batch if k.startswith('window_')}

        critic_def = DelphicBilinearCritic(
            hidden_dims=config['value_hidden_dims'],
            latent_dim=config['latent_dim'],
            rank=config['world_rank'],
            layer_norm=config['layer_norm'],
        )
        world_def = WorldModels(
            world_types=world_types,
            num_contexts=config['num_contexts'],
            rank=config['world_rank'],
            hidden_dims=config['world_hidden_dims'],
            action_dim=action_dim,
            learn_prior=config['learn_prior'],
        )
        dynamics_def = SharedDynamics(hidden_dims=config['world_hidden_dims'], obs_dim=obs_dim)
        actor_def = GCActor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            state_dependent_std=False,
            const_std=config['const_std'],
        )
        ex_phi = jnp.zeros((2, ex_observations.shape[0], config['latent_dim']))

        network_info = dict(
            critic=(critic_def, (ex_observations, ex_goals, ex_actions)),
            world=(world_def, (ex_window,)),
            dynamics=(dynamics_def, (ex_phi,)),
            actor=(actor_def, (ex_observations, ex_goals)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def latent_distance(codes):
    """Mean distance between the context codes of different worlds (codes: (W, K, r)); 0 for a single world."""
    num_worlds = codes.shape[0]
    if num_worlds < 2:
        return jnp.zeros(())
    dists = jnp.linalg.norm(codes[:, None, :, None, :] - codes[None, :, None, :, :], axis=-1)  # (W, W, K, K)
    off_diagonal = 1.0 - jnp.eye(num_worlds)
    return (dists.mean(axis=(2, 3)) * off_diagonal).sum() / off_diagonal.sum()


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters (as CRL).
            agent_name='delphic_crl',  # Agent name.
            lr=3e-4,  # Learning rate.
            batch_size=1024,  # Batch size.
            actor_hidden_dims=(512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512),  # Critic encoder hidden dimensions.
            latent_dim=512,  # Latent dimension d of phi and psi.
            layer_norm=True,  # Whether to use layer normalization.
            discount=0.99,  # Discount factor.
            actor_loss='ddpgbc',  # Actor loss type (only 'ddpgbc').
            alpha=0.1,  # BC coefficient in DDPG+BC.
            const_std=True,  # Whether to use constant standard deviation for the actor.
            discrete=False,  # Whether the action space is discrete (must be False).
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (must be None).
            # Possible worlds.
            world_types='unconfounded,confounded',  # One world per entry: 'unconfounded' or 'confounded'.
            num_contexts=3,  # Hidden contexts K per world (the teleport maze has three landings).
            world_rank=4,  # Rank r of the world operators.
            world_hidden_dims=(256, 256),  # Hidden dimensions of the world heads and the dynamics decoder.
            learn_prior=True,  # Whether to learn the context priors nu_w (else uniform).
            world_coef=1.0,  # Weight of the conditional contrastive loss.
            obs_coef=1.0,  # Weight of the world negative log-likelihood (per step).
            dyn_coef=1.0,  # Weight of the shared dynamics loss.
            detach_world_encoders=False,  # Whether the world losses leave phi and psi untouched (only U, V, c learn).
            window_len=32,  # Steps per window for the world likelihoods.
            teleport_threshold=1.0,  # x-y jump (per step) above which a transition counts as a teleport.
            # Dataset hyperparameters.
            dataset_class='DelphicGCDataset',  # Dataset class name.
            value_p_curgoal=0.0,  # Probability of using the current state as the value goal.
            value_p_trajgoal=1.0,  # Probability of using a future state in the same trajectory as the value goal.
            value_p_randomgoal=0.0,  # Probability of using a random state as the value goal.
            value_geom_sample=True,  # Whether to use geometric sampling for future value goals.
            actor_p_curgoal=0.0,  # Probability of using the current state as the actor goal.
            actor_p_trajgoal=1.0,  # Probability of using a future state in the same trajectory as the actor goal.
            actor_p_randomgoal=0.0,  # Probability of using a random state as the actor goal.
            actor_geom_sample=False,  # Whether to use geometric sampling for future actor goals.
            gc_negative=False,  # Unused (defined for compatibility with GCDataset).
            p_aug=0.0,  # Probability of applying image augmentation.
            frame_stack=ml_collections.config_dict.placeholder(int),  # Number of frames to stack (must be None).
        )
    )
    return config
