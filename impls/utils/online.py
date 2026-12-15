"""Online data collection for fine-tuning goal-conditioned agents after offline training.

The online phase of main.py (--online_steps > 0) uses these pieces:
- `OnlineBuffer` stores the agent's own episodes in the compact format of the offline datasets and keeps a GCDataset
  over them up to date, so the same goal relabelling (geometric value goals, uniform actor goals) applies to both.
- `EpisodeCollector` runs one environment step at a time with noisy actor actions and commanded goals, and hands each
  finished episode to the buffer.
- `teleport_events` and `teleport_stats` record which black hole an episode entered and where it landed, for the
  teleport mazes.
"""

import numpy as np

from utils.datasets import GCDataset, ReplayBuffer


def concat_batches(batches):
    """Concatenate batches (dicts of arrays with the same keys) along the first axis."""
    batches = [b for b in batches if b is not None]
    if len(batches) == 1:
        return batches[0]
    return {k: np.concatenate([b[k] for b in batches], axis=0) for k in batches[0]}


class OnlineBuffer:
    """Episode storage in the compact dataset format, with a GCDataset for goal-conditioned sampling.

    An episode with observations o_0..o_T (o_T is the observation after the last action) and actions a_0..a_{T-1}
    takes T + 1 rows. As in `ogbench.utils.load_dataset(compact_dataset=True)`, 'valids' is 0 on the last row (it has
    no action) and 'terminals' is 1 on the last two rows. The buffer never overwrites rows: it is sized for the whole
    online phase, so episodes are never split.
    """

    def __init__(self, ob_dim, action_dim, capacity, config):
        example = dict(
            observations=np.zeros(ob_dim, dtype=np.float32),
            actions=np.zeros(action_dim, dtype=np.float32),
            terminals=np.float32(0),
            valids=np.float32(0),
        )
        self.buffer = ReplayBuffer.create(example, capacity)
        self.buffer.valid_idxs = np.zeros(0, dtype=np.int64)
        self.config = config
        self.gc_dataset = None

    @property
    def num_transitions(self):
        """Number of stored transitions (rows that can be sampled)."""
        return len(self.buffer.valid_idxs)

    def add_episode(self, observations, actions):
        """Add an episode: T + 1 observations and T actions."""
        observations = np.asarray(observations, dtype=np.float32)
        actions = np.asarray(actions, dtype=np.float32)
        num_steps = len(actions)
        assert num_steps >= 1 and len(observations) == num_steps + 1
        start, end = self.buffer.size, self.buffer.size + num_steps + 1
        if end > self.buffer.max_size:
            raise RuntimeError(f'Online buffer is full ({self.buffer.max_size} rows); increase its capacity.')

        valids = np.ones(num_steps + 1, dtype=np.float32)
        valids[-1] = 0.0
        terminals = np.zeros(num_steps + 1, dtype=np.float32)
        terminals[-2:] = 1.0
        rows = dict(
            observations=observations,
            actions=np.concatenate([actions, np.zeros_like(actions[:1])], axis=0),
            terminals=terminals,
            valids=valids,
        )
        for k, v in rows.items():
            self.buffer[k][start:end] = v
        self.buffer.size = self.buffer.pointer = end

        # Refresh what Dataset and GCDataset compute only once at construction.
        (self.buffer.valid_idxs,) = np.nonzero(self.buffer['valids'][:end] > 0)
        if self.gc_dataset is None:
            self.gc_dataset = GCDataset(self.buffer, self.config)
        else:
            self.gc_dataset.size = end
            (self.gc_dataset.terminal_locs,) = np.nonzero(self.buffer['terminals'][:end] > 0)
            self.gc_dataset.initial_locs = np.concatenate([[0], self.gc_dataset.terminal_locs[:-1] + 1])

    def sample(self, batch_size):
        return self.gc_dataset.sample(batch_size)


def free_cells(maze_map):
    """All open cells and the 'vertex' cells (open cells that are not straight hallway cells), as in
    data_gen_scripts/generate_locomaze.py, where episodes start in any open cell and goals are vertex cells."""
    all_cells, vertex_cells = [], []
    for i in range(maze_map.shape[0]):
        for j in range(maze_map.shape[1]):
            if maze_map[i, j] != 0:
                continue
            all_cells.append((i, j))
            vertical_hall = maze_map[i - 1, j] == 0 and maze_map[i + 1, j] == 0 and maze_map[i, j - 1] == 1 and maze_map[i, j + 1] == 1
            horizontal_hall = maze_map[i, j - 1] == 0 and maze_map[i, j + 1] == 0 and maze_map[i - 1, j] == 1 and maze_map[i + 1, j] == 1
            if not (vertical_hall or horizontal_hall):
                vertex_cells.append((i, j))
    return all_cells, vertex_cells


def teleport_events(env, xys, infos):
    """Teleports in one episode as (entered black hole index, landing white hole index) pairs.

    `xys[t]` is the agent's xy in the observation returned by step t. The environment teleports after computing that
    observation, so it still shows the agent in the black hole it entered.
    """
    teleport_info = getattr(env.unwrapped, '_teleport_info', None)
    if teleport_info is None:
        return []
    in_xys = np.array(teleport_info['teleport_in_xys'])
    events = []
    for xy, info in zip(xys, infos):
        if info.get('teleported', False):
            in_idx = int(np.argmin(np.linalg.norm(in_xys - np.asarray(xy)[None], axis=-1)))
            events.append((in_idx, int(info['teleport_out_idx'])))
    return events


def teleport_stats(events_per_episode, num_in=2, num_out=3):
    """Per-episode teleport statistics: the fraction of episodes that entered each black hole (and any), and the
    landing frequencies over all teleports."""
    stats = {}
    n = max(len(events_per_episode), 1)
    stats['dive_rate'] = sum(len(e) > 0 for e in events_per_episode) / n
    for b in range(num_in):
        stats[f'enter_b{b}_rate'] = sum(any(i == b for i, _ in e) for e in events_per_episode) / n
    landings = [o for e in events_per_episode for _, o in e]
    stats['num_teleports'] = len(landings)
    for w in range(num_out):
        stats[f'land_w{w}_frac'] = (sum(o == w for o in landings) / len(landings)) if landings else float('nan')
    return stats


class EpisodeCollector:
    """Collects episodes one environment step at a time.

    Each episode starts in a random open cell with a goal in a random vertex cell (goal_mode='random', the same
    distribution as the navigate datasets) or is one of the evaluation tasks (goal_mode='tasks'). Actions are the
    actor's mean plus Gaussian noise of standard deviation `noise`, clipped to [-1, 1]: the navigate datasets use the
    same noise level, while sampling from the actor itself would use its fixed standard deviation of 1.
    """

    def __init__(self, env, actor_fn, noise=0.2, goal_mode='random'):
        assert goal_mode in ('random', 'tasks')
        self.env = env
        self.actor_fn = actor_fn
        self.noise = noise
        self.goal_mode = goal_mode
        self.all_cells, self.vertex_cells = free_cells(env.unwrapped.maze_map)
        self.num_episodes = 0
        self._reset()

    def _reset(self):
        if self.goal_mode == 'random':
            init_ij = self.all_cells[np.random.randint(len(self.all_cells))]
            goal_ij = self.vertex_cells[np.random.randint(len(self.vertex_cells))]
            options = dict(task_info=dict(init_ij=init_ij, goal_ij=goal_ij))
        else:
            num_tasks = len(self.env.unwrapped.task_infos)
            options = dict(task_id=np.random.randint(1, num_tasks + 1))
        self.observation, info = self.env.reset(options=options)
        self.goal = info['goal']
        task_info = self.env.unwrapped.cur_task_info
        self.init_ij, self.goal_ij = tuple(task_info['init_ij']), tuple(task_info['goal_ij'])
        self.observations = [self.observation]
        self.actions = []
        self.xys = []
        self.infos = []

    def step(self):
        """Take one environment step. Returns the finished episode (a dict) when this step ends it, else None."""
        action = np.array(self.actor_fn(observations=self.observation, goals=self.goal, temperature=0.0))
        action = np.clip(action + np.random.normal(0.0, self.noise, action.shape), -1, 1)
        next_observation, _, terminated, truncated, info = self.env.step(action)
        self.actions.append(action)
        self.observations.append(next_observation)
        self.xys.append(next_observation[:2])  # Before any teleport of this step (see teleport_events).
        self.infos.append({k: info[k] for k in ('teleported', 'teleport_out_idx', 'success') if k in info})
        self.observation = next_observation

        if not (terminated or truncated):
            return None
        episode = dict(
            observations=np.array(self.observations),
            actions=np.array(self.actions),
            length=len(self.actions),
            success=float(info.get('success', 0.0)),
            init_ij=self.init_ij,
            goal_ij=self.goal_ij,
            teleports=teleport_events(self.env, self.xys, self.infos),
        )
        self.num_episodes += 1
        self._reset()
        return episode
