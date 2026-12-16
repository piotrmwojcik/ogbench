import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import GCActor, GCBilinearValue


class TDInfoNCEAgent(flax.struct.PyTreeNode):
    """Temporal Difference InfoNCE (TD InfoNCE) agent, a basic state-based port.

    Zheng, Salakhutdinov and Eysenbach, "Contrastive Difference Predictive Coding", ICLR 2024 (arXiv 2310.20141). The
    critic loss follows the official code (github.com/chongyi-zheng/td_infonce, td_infonce/learning.py, critic_loss).

    The critic is f(s, a, g, s+) = phi(s, g, a)^T psi(s+) / sqrt(d). Unlike CRL, the commanded goal g enters phi, because
    the occupancy it estimates is that of the goal-conditioned policy pi(a | s, g). Its loss is

        (1 - discount) * CE(f(s_i, a_i, g_i, s'_j), I)  +  discount * CE(f(s_i, a_i, g_i, s+_j), W),

    where s' is the next state, s+_j are random dataset states, and the soft labels W_ij = softmax_j f_target(s'_i, a'_i,
    g_i, s+_j) come from the target critic at the next state with the policy's action a' ~ pi(. | s', g), without
    gradient. So positives come from one real transition plus a bootstrap, not from a future state of the same trajectory
    as in CRL. The actor is CRL's DDPG+BC on the log occupancy ratio log p(g | s, a, g) / p(g), estimated as
    f(s, a, g, g) - logsumexp_j f(s, a, g, g_j) over the batch's actor goals.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def critic_logits(self, observations, goals, actions, futures, params=None, module_name='critic'):
        """Return the (B, B, ensemble) logits f(s_i, a_i, g_i, futures_j)."""
        sg = jnp.concatenate([observations, goals], axis=-1)
        if params is None:
            _, phi, psi = self.network.select(module_name)(sg, futures, actions=actions, info=True)
        else:
            _, phi, psi = self.network.select(module_name)(sg, futures, actions=actions, info=True, params=params)
        return jnp.einsum('eik,ejk->ije', phi, psi) / jnp.sqrt(phi.shape[-1])

    def aggregate(self, logits):
        """Aggregate the ensemble axis (last) of the logits."""
        if self.config['logit_agg'] == 'min':
            return jnp.min(logits, axis=-1)
        return jnp.mean(logits, axis=-1)

    def critic_loss(self, batch, grad_params):
        """Compute the TD InfoNCE critic loss."""
        batch_size = batch['observations'].shape[0]
        observations = batch['observations']
        goals = batch['value_goals']  # Commanded goals g (random dataset states).
        futures = jnp.roll(goals, -1, axis=0)  # Candidate future states s+_j, as in the official code.
        I = jnp.eye(batch_size)

        def ce(logits, labels):
            return jax.vmap(
                lambda _logits: optax.softmax_cross_entropy(logits=_logits, labels=labels), in_axes=-1, out_axes=-1
            )(logits)

        # (1 - discount) term: the observed next state is the positive.
        next_logits = self.critic_logits(
            observations, goals, batch['actions'], batch['next_observations'], params=grad_params
        )
        loss1 = ce(next_logits, I)

        # discount term: soft labels from the target critic at the next state with the policy's action.
        next_dist = self.network.select('actor')(batch['next_observations'], goals)
        next_actions = jnp.clip(next_dist.mode(), -1, 1)
        w_logits = self.critic_logits(
            batch['next_observations'], goals, next_actions, futures, module_name='target_critic'
        )
        w = jax.lax.stop_gradient(jax.nn.softmax(self.aggregate(w_logits), axis=-1))
        future_logits = self.critic_logits(observations, goals, batch['actions'], futures, params=grad_params)
        # The official code drops the factor N on w so that the one term of loss1 balances the N terms of loss2.
        loss2 = ce(future_logits, w)

        loss = jnp.mean((1 - self.config['discount']) * loss1 + self.config['discount'] * loss2)

        logits = jnp.mean(next_logits, axis=-1)
        correct = jnp.argmax(logits, axis=1) == jnp.arange(batch_size)
        w_entropy = -jnp.sum(w * jnp.log(w + 1e-12), axis=-1)
        return loss, {
            'critic_loss': loss,
            'loss1': loss1.mean(),
            'loss2': loss2.mean(),
            'categorical_accuracy': jnp.mean(correct),
            'logits_pos': jnp.sum(logits * I) / batch_size,
            'logits_neg': jnp.sum(logits * (1 - I)) / (batch_size * (batch_size - 1)),
            'future_logits': future_logits.mean(),
            'w_max': jnp.max(w, axis=-1).mean(),
            'w_entropy': w_entropy.mean(),
        }

    def actor_loss(self, batch, grad_params, rng=None):
        """Compute the DDPG+BC actor loss on the log occupancy ratio."""
        observations = batch['observations']
        goals = batch['actor_goals']
        dist = self.network.select('actor')(observations, goals, params=grad_params)
        if self.config['const_std']:
            q_actions = jnp.clip(dist.mode(), -1, 1)
        else:
            q_actions = jnp.clip(dist.sample(seed=rng), -1, 1)

        # Softmax cross-entropy fixes f only up to a constant per (s, a, g), so normalize over the batch's goals.
        logits = self.critic_logits(observations, goals, q_actions, goals)  # (B, B, e)
        log_ratios = jnp.diagonal(logits).T - jax.nn.logsumexp(logits, axis=1) + jnp.log(logits.shape[1])  # (B, e)
        q = self.aggregate(log_ratios)

        # Normalize Q values by the absolute mean to make the loss scale invariant.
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

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the actor."""
        dist = self.network.select('actor')(observations, goals, temperature=temperature)
        actions = dist.sample(seed=seed)
        actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        assert not config['discrete'] and config['encoder'] is None, 'This port supports state-based continuous tasks.'
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_goals = ex_observations
        ex_state_goals = jnp.concatenate([ex_observations, ex_goals], axis=-1)
        action_dim = ex_actions.shape[-1]

        critic_def = GCBilinearValue(
            hidden_dims=config['value_hidden_dims'],
            latent_dim=config['latent_dim'],
            layer_norm=config['layer_norm'],
            ensemble=True,
            value_exp=False,
        )
        actor_def = GCActor(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            state_dependent_std=False,
            const_std=config['const_std'],
        )

        network_info = dict(
            critic=(critic_def, (ex_state_goals, ex_goals, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_state_goals, ex_goals, ex_actions)),
            actor=(actor_def, (ex_observations, ex_goals)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network_params
        params['modules_target_critic'] = params['modules_critic']

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters. Sizes, learning rate, alpha and the actor follow agents/crl.py, so the comparison
            # with CRL isolates the critic objective.
            agent_name='td_infonce',  # Agent name.
            lr=3e-4,  # Learning rate.
            batch_size=1024,  # Batch size.
            actor_hidden_dims=(512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512),  # Critic network hidden dimensions.
            latent_dim=512,  # Latent dimension for phi and psi.
            layer_norm=True,  # Whether to use layer normalization.
            discount=0.99,  # Discount factor.
            tau=0.005,  # Target network update rate.
            logit_agg='min',  # Ensemble aggregation for the bootstrap weights and the actor ('min' as official, 'mean').
            alpha=0.1,  # BC coefficient in DDPG+BC.
            const_std=True,  # Whether to use constant standard deviation for the actor.
            discrete=False,  # Unsupported; defined for compatibility with main.py.
            encoder=ml_collections.config_dict.placeholder(str),  # Unsupported; must be None.
            # Dataset hyperparameters. Value goals are the commanded goals of the critic and, rolled by one, its
            # candidate future states; both are random dataset states, as in the official code.
            dataset_class='GCDataset',  # Dataset class name.
            value_p_curgoal=0.0,  # Probability of using the current state as the value goal.
            value_p_trajgoal=0.0,  # Probability of using a future state in the same trajectory as the value goal.
            value_p_randomgoal=1.0,  # Probability of using a random state as the value goal.
            value_geom_sample=True,  # Whether to use geometric sampling for future value goals.
            actor_p_curgoal=0.0,  # Probability of using the current state as the actor goal.
            actor_p_trajgoal=1.0,  # Probability of using a future state in the same trajectory as the actor goal.
            actor_p_randomgoal=0.0,  # Probability of using a random state as the actor goal.
            actor_geom_sample=False,  # Whether to use geometric sampling for future actor goals.
            gc_negative=False,  # Unused (defined for compatibility with GCDataset).
            p_aug=0.0,  # Probability of applying image augmentation.
            frame_stack=ml_collections.config_dict.placeholder(int),  # Number of frames to stack.
        )
    )
    return config
