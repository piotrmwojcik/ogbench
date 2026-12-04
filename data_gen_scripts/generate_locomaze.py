import glob
import json
import pathlib
from collections import defaultdict

import gymnasium
import numpy as np
from absl import app, flags
from agents import SACAgent
from tqdm import trange
from utils.evaluation import supply_rng
from utils.flax_utils import restore_agent

import ogbench.locomaze  # noqa

FLAGS = flags.FLAGS

flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'antmaze-large-v0', 'Environment name.')
flags.DEFINE_string('dataset_type', 'navigate', 'Dataset type.')
flags.DEFINE_string('restore_path', 'experts/ant', 'Expert agent restore path.')
flags.DEFINE_integer('restore_epoch', 400000, 'Expert agent restore epoch.')
flags.DEFINE_string('save_path', None, 'Save path.')
flags.DEFINE_float('noise', 0.2, 'Gaussian action noise level.')
flags.DEFINE_integer('num_episodes', 1000, 'Number of episodes.')
flags.DEFINE_integer('max_episode_steps', 1001, 'Maximum number of steps in an episode.')
flags.DEFINE_float(
    'peek_prob',
    0.0,
    'Confounded teleport data (navigate only): probability that the expert peeks at the pre-drawn teleport '
    'destination for the current goal. A peeking expert enters a black hole only when the known landing gives a '
    'shorter route to its goal, and otherwise treats black holes as walls. 0 reproduces the original expert.',
)


def bfs_dist(maze_map, source_ij, blocked=()):
    """Return BFS distances (in cells) from `source_ij`; -1 marks unreachable cells.

    Cells in `blocked` are never entered, except the source itself.
    """
    dist = np.full(maze_map.shape, -1, dtype=np.int64)
    dist[source_ij] = 0
    queue = [source_ij]
    while len(queue) > 0:
        i, j = queue.pop(0)
        for di, dj in [(-1, 0), (0, -1), (1, 0), (0, 1)]:
            ni, nj = i + di, j + dj
            if maze_map[ni, nj] == 0 and dist[ni, nj] == -1 and (ni, nj) not in blocked:
                dist[ni, nj] = dist[i, j] + 1
                queue.append((ni, nj))
    return dist


def step_towards(maze_map, start_ij, target_ij, blocked=()):
    """Return the neighbouring cell of `start_ij` on a shortest path to `target_ij` (or `start_ij` itself)."""
    if start_ij == target_ij:
        return start_ij
    dist = bfs_dist(maze_map, target_ij, blocked)
    best_ij, best_d = start_ij, None
    for di, dj in [(-1, 0), (0, -1), (1, 0), (0, 1)]:
        ni, nj = start_ij[0] + di, start_ij[1] + dj
        d = dist[ni, nj]
        if maze_map[ni, nj] == 0 and d >= 0 and (best_d is None or d < best_d):
            best_ij, best_d = (ni, nj), d
    return best_ij


def peeking_subgoal(env, start_xy, goal_xy):
    """Oracle subgoal of an expert that knows where the next teleport will land.

    It compares the safe route (black holes treated as walls) with the route through each black hole followed by the
    known landing, and takes the shorter one. A landing that cannot reach the goal (the dead end) is never taken.

    Returns:
        A tuple of the subgoal position and whether the chosen route goes through a black hole.
    """
    maze_map = env.maze_map
    info = env._teleport_info
    holes = set(info['teleport_in_ijs'])
    start_ij = env.xy_to_ij(start_xy)
    goal_ij = env.xy_to_ij(goal_xy)

    safe = bfs_dist(maze_map, start_ij, holes)[goal_ij]
    best_len = safe if safe >= 0 else np.inf
    best_hole = None
    land_ij = info['teleport_out_ijs'][env.next_teleport_out_idx]
    land_to_goal = bfs_dist(maze_map, land_ij, holes)[goal_ij]
    if land_to_goal >= 0:
        for hole_ij in info['teleport_in_ijs']:
            to_hole = bfs_dist(maze_map, start_ij, holes - {hole_ij})[hole_ij]
            if to_hole >= 0 and to_hole + land_to_goal < best_len:
                best_len, best_hole = to_hole + land_to_goal, hole_ij

    if best_hole is None:
        subgoal_ij = step_towards(maze_map, start_ij, goal_ij, holes)
    else:
        subgoal_ij = step_towards(maze_map, start_ij, best_hole, holes - {best_hole})
    return np.array(env.ij_to_xy(subgoal_ij)), best_hole is not None


def main(_):
    assert FLAGS.dataset_type in ['path', 'navigate', 'stitch', 'explore']
    # 'path': Reach a single goal and stay there.
    # 'navigate': Repeatedly reach randomly sampled goals in a single episode.
    # 'stitch': Reach a nearby goal that is 4 cells away and stay there.
    # 'explore': Repeatedly follow random directions sampled every 10 steps.

    confounded = FLAGS.peek_prob > 0
    if confounded:
        assert 'teleport' in FLAGS.env_name, 'peek_prob requires a teleport maze.'
        assert FLAGS.dataset_type == 'navigate', 'peek_prob is only implemented for navigate datasets.'
        np.random.seed(FLAGS.seed)

    # Initialize environment.
    env_kwargs = dict(teleport_predraw=True) if confounded else {}
    env = gymnasium.make(
        FLAGS.env_name,
        terminate_at_goal=False,
        max_episode_steps=FLAGS.max_episode_steps,
        **env_kwargs,
    )
    ob_dim = env.observation_space.shape[0]

    # Initialize oracle agent.
    if 'point' in FLAGS.env_name:

        def actor_fn(ob, temperature):
            return ob[-2:]
    else:
        # Load agent config.
        restore_path = FLAGS.restore_path
        candidates = glob.glob(restore_path)
        assert len(candidates) == 1, f'Found {len(candidates)} candidates: {candidates}'

        with open(candidates[0] + '/flags.json', 'r') as f:
            agent_config = json.load(f)['agent']

        # Load agent.
        agent = SACAgent.create(
            FLAGS.seed,
            np.zeros(ob_dim),
            env.action_space.sample(),
            agent_config,
        )
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)
        actor_fn = supply_rng(agent.sample_actions, rng=agent.rng)

    # Store all empty cells and vertex cells.
    all_cells = []
    vertex_cells = []
    maze_map = env.unwrapped.maze_map
    for i in range(maze_map.shape[0]):
        for j in range(maze_map.shape[1]):
            if maze_map[i, j] == 0:
                all_cells.append((i, j))

                # Exclude hallway cells.
                if (
                    maze_map[i - 1, j] == 0
                    and maze_map[i + 1, j] == 0
                    and maze_map[i, j - 1] == 1
                    and maze_map[i, j + 1] == 1
                ):
                    continue
                if (
                    maze_map[i, j - 1] == 0
                    and maze_map[i, j + 1] == 0
                    and maze_map[i - 1, j] == 1
                    and maze_map[i + 1, j] == 1
                ):
                    continue

                vertex_cells.append((i, j))

    # Collect data.
    dataset = defaultdict(list)
    # Hidden confounder record (confounded data only). Saved to a separate file, never seen by the learner.
    confounder = defaultdict(list)
    total_steps = 0
    total_train_steps = 0
    num_train_episodes = FLAGS.num_episodes
    num_val_episodes = FLAGS.num_episodes // 10
    for ep_idx in trange(num_train_episodes + num_val_episodes):
        if FLAGS.dataset_type in ['path', 'navigate', 'explore']:
            # Sample an initial state from all cells.
            init_ij = all_cells[np.random.randint(len(all_cells))]
            # Sample a goal state from vertex cells.
            goal_ij = vertex_cells[np.random.randint(len(vertex_cells))]
        elif FLAGS.dataset_type == 'stitch':
            # Sample an initial state from all cells.
            init_ij = all_cells[np.random.randint(len(all_cells))]

            # Perform BFS to find adjacent cells.
            adj_cells = []
            adj_steps = 4  # Target distance from the initial cell.
            bfs_map = maze_map.copy()
            for i in range(bfs_map.shape[0]):
                for j in range(bfs_map.shape[1]):
                    bfs_map[i][j] = -1
            bfs_map[init_ij[0], init_ij[1]] = 0
            queue = [init_ij]
            while len(queue) > 0:
                i, j = queue.pop(0)
                for di, dj in [(-1, 0), (0, -1), (1, 0), (0, 1)]:
                    ni, nj = i + di, j + dj
                    if (
                        0 <= ni < bfs_map.shape[0]
                        and 0 <= nj < bfs_map.shape[1]
                        and maze_map[ni, nj] == 0
                        and bfs_map[ni, nj] == -1
                    ):
                        bfs_map[ni][nj] = bfs_map[i][j] + 1
                        queue.append((ni, nj))
                        if bfs_map[ni][nj] == adj_steps:
                            adj_cells.append((ni, nj))

            # Sample a goal state from adjacent cells.
            goal_ij = adj_cells[np.random.randint(len(adj_cells))] if len(adj_cells) > 0 else init_ij
        else:
            raise ValueError(f'Unsupported dataset_type: {FLAGS.dataset_type}')

        ob, _ = env.reset(options=dict(task_info=dict(init_ij=init_ij, goal_ij=goal_ij)))

        done = False
        step = 0

        cur_subgoal_dir = None  # Current subgoal direction (only for 'explore').
        # Whether the expert peeks at the teleport destination; redrawn for every new goal.
        peek = confounded and np.random.rand() < FLAGS.peek_prob

        while not done:
            hole_route = False
            next_out_idx = env.unwrapped.next_teleport_out_idx
            if FLAGS.dataset_type == 'explore':
                # Sample a random direction every 10 steps.
                if step % 10 == 0:
                    cur_subgoal_dir = np.random.randn(2)
                    cur_subgoal_dir = cur_subgoal_dir / (np.linalg.norm(cur_subgoal_dir) + 1e-6)
                subgoal_dir = cur_subgoal_dir
            else:
                # Get the oracle subgoal and compute the direction.
                if peek:
                    subgoal_xy, hole_route = peeking_subgoal(
                        env.unwrapped, env.unwrapped.get_xy(), env.unwrapped.cur_goal_xy
                    )
                else:
                    subgoal_xy, _ = env.unwrapped.get_oracle_subgoal(
                        env.unwrapped.get_xy(), env.unwrapped.cur_goal_xy
                    )
                subgoal_dir = subgoal_xy - env.unwrapped.get_xy()
                subgoal_dir = subgoal_dir / (np.linalg.norm(subgoal_dir) + 1e-6)

            agent_ob = env.unwrapped.get_ob(ob_type='states')
            # Exclude the agent's position and add the subgoal direction.
            agent_ob = np.concatenate([agent_ob[2:], subgoal_dir])
            action = actor_fn(agent_ob, temperature=0)
            # Add Gaussian noise to the action.
            action = action + np.random.normal(0, FLAGS.noise, action.shape)
            action = np.clip(action, -1, 1)

            next_ob, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            success = info['success']

            if confounded:
                # The landing of a teleport on this step is `next_teleport_out_idx`.
                confounder['next_teleport_out_idx'].append(next_out_idx)
                confounder['peek'].append(peek)
                confounder['hole_route'].append(hole_route)
                confounder['teleported'].append(info.get('teleported', False))

            # Sample a new goal state when the current goal is reached.
            if success and FLAGS.dataset_type == 'navigate':
                goal_ij = vertex_cells[np.random.randint(len(vertex_cells))]
                env.unwrapped.set_goal(goal_ij)
                peek = confounded and np.random.rand() < FLAGS.peek_prob

            dataset['observations'].append(ob)
            dataset['actions'].append(action)
            dataset['terminals'].append(done)
            dataset['qpos'].append(info['prev_qpos'])
            dataset['qvel'].append(info['prev_qvel'])

            ob = next_ob
            step += 1

        total_steps += step
        if ep_idx < num_train_episodes:
            total_train_steps += step

    print('Total steps:', total_steps)

    train_path = FLAGS.save_path
    val_path = FLAGS.save_path.replace('.npz', '-val.npz')
    pathlib.Path(train_path).parent.mkdir(parents=True, exist_ok=True)

    # Split the dataset into training and validation sets.
    train_dataset = {}
    val_dataset = {}
    for k, v in dataset.items():
        if 'observations' in k and v[0].dtype == np.uint8:
            dtype = np.uint8
        elif k == 'terminals':
            dtype = bool
        else:
            dtype = np.float32
        train_dataset[k] = np.array(v[:total_train_steps], dtype=dtype)
        val_dataset[k] = np.array(v[total_train_steps:], dtype=dtype)

    for path, dataset in [(train_path, train_dataset), (val_path, val_dataset)]:
        np.savez_compressed(path, **dataset)

    if confounded:
        # The hidden confounder goes to separate files so the learner never loads it.
        for path, sl in [(train_path, slice(None, total_train_steps)), (val_path, slice(total_train_steps, None))]:
            np.savez_compressed(
                path.replace('.npz', '-confounder.npz'),
                peek_prob=np.float32(FLAGS.peek_prob),
                **{k: np.array(v[sl]) for k, v in confounder.items()},
            )
        teleported = np.array(confounder['teleported'])
        landings = np.array(confounder['next_teleport_out_idx'])[teleported]
        print('Teleports:', teleported.sum(), 'landing counts:', np.bincount(landings, minlength=3))


if __name__ == '__main__':
    app.run(main)
