import json
import os
import random
import time
from collections import defaultdict, deque

import jax
import numpy as np
import ogbench
import tqdm
import wandb
from absl import app, flags
from agents import agents
from ml_collections import config_flags
from utils.datasets import Dataset, GCDataset, HGCDataset
from utils.delphic import DelphicGCDataset, build_eval_set, delphic_metrics
from utils.delphic_heatmap import HeatmapSet, MazeLayout, make_figure
from utils.delphic_wm import DelphicWMDataset, delphic_wm_metrics
from utils.env_utils import make_env_and_datasets
from utils.evaluation import evaluate
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb
from utils.online import EpisodeCollector, OnlineBuffer, concat_batches, teleport_events, teleport_stats

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'antmaze-large-navigate-v0', 'Environment (dataset) name.')
flags.DEFINE_string(
    'dataset_dir', '~/.ogbench/data', 'Dataset directory (e.g. one holding a confounded <env_name>.npz).'
)
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')

flags.DEFINE_integer('train_steps', 1000000, 'Number of training steps.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 1000000, 'Saving interval.')
flags.DEFINE_integer('delphic_interval', 1000, 'Delphic-uncertainty logging interval (delphic agents only).')
flags.DEFINE_integer('delphic_eval_size', 256, 'Fixed evaluation tuples per subset for delphic monitoring.')
flags.DEFINE_integer(
    'heatmap_interval', 50000, 'Interval of the delphic disagreement heatmaps over the maze (delphic agents '
    'on locomaze only; also at the last step), logged to W&B as delphic/heatmap and saved in heatmaps/. 0 disables them.'
)
flags.DEFINE_string('heatmap_goals', 'task2,shortcut3', 'Goal tasks of the fixed-goal heatmap rows (comma-separated).')
flags.DEFINE_integer('heatmap_states', 30000, 'Validation states binned in the heatmaps.')

flags.DEFINE_integer('eval_tasks', None, 'Number of tasks to evaluate (None for all).')
flags.DEFINE_string(
    'eval_epochs',
    None,
    'Evaluation only (--train_steps=0 and --online_steps=0, with --restore_path): comma-separated checkpoint steps to '
    'evaluate, each logged to eval.csv at its step. Default: --restore_epoch.',
)
flags.DEFINE_enum(
    'eval_task_set',
    'official',
    ['official', 'shortcut', 'all'],
    "Evaluation tasks: the benchmark's ('official'), or for teleport mazes the extra tasks where only an expert that "
    "knows the teleport destination would enter a black hole ('shortcut', named shortcut1-5), or both ('all').",
)
flags.DEFINE_integer('eval_episodes', 20, 'Number of episodes for each task.')
flags.DEFINE_float('eval_temperature', 0, 'Actor temperature for evaluation.')
flags.DEFINE_float('eval_gaussian', None, 'Action Gaussian noise for evaluation.')
flags.DEFINE_integer('video_episodes', 1, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')
flags.DEFINE_integer('eval_on_cpu', 1, 'Whether to evaluate on CPU.')

# Online phase (offline-to-online fine-tuning). It runs after the train_steps offline steps; use --train_steps=0 with
# --restore_path/--restore_epoch to fine-tune a saved offline agent, or without a restore path to train online from
# scratch.
flags.DEFINE_integer('online_steps', 0, 'Number of online environment steps after offline training (0: none).')
flags.DEFINE_float(
    'online_ratio',
    None,
    'Fraction of each batch drawn from the online data once there is some. None: in proportion to the number of '
    'online and offline transitions (uniform over all data).',
)
flags.DEFINE_integer('online_offline_data', 1, 'Whether batches in the online phase also use the offline dataset.')
flags.DEFINE_float('online_noise', 0.2, 'Standard deviation of the Gaussian noise added to the actor mean online.')
flags.DEFINE_string(
    'online_goals', 'random', "Commanded goals online: 'random' (as in the datasets) or 'tasks' (--eval_task_set)."
)
flags.DEFINE_integer('online_utd', 1, 'Gradient updates per online environment step.')

config_flags.DEFINE_config_file('agent', 'agents/gciql.py', lock_config=False)


def eval_env_kwargs():
    """Environment keyword arguments for the evaluation task set (none for the official tasks, so that environments
    without task sets still work)."""
    return {} if FLAGS.eval_task_set == 'official' else dict(task_set=FLAGS.eval_task_set)


def log_heatmaps(agent, heatmaps, config, step, logger):
    """Compute the delphic heatmaps, save the figure in <save_dir>/heatmaps/, log it and its summaries to W&B."""
    import matplotlib.pyplot as plt

    start = time.time()
    values = heatmaps.compute(agent)
    fig = make_figure(heatmaps, values, config.get('world_types'), title=f'{FLAGS.run_group}, step {step}: ')
    path = os.path.join(FLAGS.save_dir, 'heatmaps', f'delphic_heatmap_{step}.png')
    fig.savefig(path, dpi=110)
    plt.close(fig)
    summary = {f'delphic_heatmap/{k}': v for k, v in heatmaps.summary(values).items()}
    summary['delphic_heatmap/seconds'] = time.time() - start
    wandb.log({'delphic/heatmap': wandb.Image(path), **summary}, step=step)
    logger.log(summary, step=step)


def run_evaluation(agent, env, config):
    """Evaluate on all tasks. For teleport mazes, also record per task how often episodes entered each black hole and
    where they landed."""
    if FLAGS.eval_on_cpu:
        eval_agent = jax.device_put(agent, device=jax.devices('cpu')[0])
    else:
        eval_agent = agent
    renders = []
    eval_metrics = {}
    overall_metrics = defaultdict(list)
    task_infos = env.unwrapped.task_infos if hasattr(env.unwrapped, 'task_infos') else env.task_infos
    num_tasks = FLAGS.eval_tasks if FLAGS.eval_tasks is not None else len(task_infos)
    has_teleports = getattr(env.unwrapped, '_teleport_info', None) is not None
    for task_id in tqdm.trange(1, num_tasks + 1):
        task_name = task_infos[task_id - 1]['task_name']
        eval_info, trajs, cur_renders = evaluate(
            agent=eval_agent,
            env=env,
            task_id=task_id,
            config=config,
            num_eval_episodes=FLAGS.eval_episodes,
            num_video_episodes=FLAGS.video_episodes,
            video_frame_skip=FLAGS.video_frame_skip,
            eval_temperature=FLAGS.eval_temperature,
            eval_gaussian=FLAGS.eval_gaussian,
        )
        renders.extend(cur_renders)
        metric_names = ['success']
        eval_metrics.update({f'evaluation/{task_name}_{k}': v for k, v in eval_info.items() if k in metric_names})
        for k, v in eval_info.items():
            if k in metric_names:
                overall_metrics[k].append(v)
        if has_teleports:
            events = [
                teleport_events(env, [np.asarray(o)[:2] for o in traj['next_observation']], traj['info'])
                for traj in trajs
            ]
            eval_metrics.update({f'evaluation/{task_name}_{k}': v for k, v in teleport_stats(events).items()})
    for k, v in overall_metrics.items():
        eval_metrics[f'evaluation/overall_{k}'] = np.mean(v)

    if FLAGS.video_episodes > 0:
        video = get_wandb_video(renders=renders, n_cols=num_tasks)
        eval_metrics['video'] = video
    return eval_metrics


def run_online(agent, env, train_dataset, val_dataset, config, step_offset):
    """Online phase: collect episodes with the current actor and keep training on online (and offline) data.

    Logs training metrics to train_online.csv, one row per collected episode to online_episodes.csv, and evaluations
    to eval.csv. Steps in all logs continue from the offline phase (step_offset + online step).
    """
    assert config['frame_stack'] is None, 'The online phase does not support frame stacking.'
    assert config['dataset_class'] == 'GCDataset', 'The online phase supports GCDataset agents only.'
    assert FLAGS.online_ratio is None or 0.0 <= FLAGS.online_ratio <= 1.0

    online_env = ogbench.make_env_and_datasets(FLAGS.env_name, env_only=True, **eval_env_kwargs())
    offline_data = train_dataset.dataset
    ob_dim = offline_data['observations'].shape[-1]
    action_dim = offline_data['actions'].shape[-1]
    num_offline = len(offline_data.valid_idxs) if hasattr(offline_data, 'valid_idxs') else offline_data.size
    # Each episode of T steps takes T + 1 rows, so 2 rows per step always suffice.
    online_buffer = OnlineBuffer(ob_dim, action_dim, capacity=2 * FLAGS.online_steps + 2, config=config)

    act_key = jax.random.PRNGKey(FLAGS.seed)  # Unused: the collector acts with the actor mean (temperature 0).

    def actor_fn(observations, goals, temperature):
        return agent.sample_actions(observations=observations, goals=goals, seed=act_key, temperature=temperature)

    collector = EpisodeCollector(online_env, actor_fn, noise=FLAGS.online_noise, goal_mode=FLAGS.online_goals)

    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train_online.csv'))
    episode_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'online_episodes.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval_online.csv'))
    recent_episodes = deque(maxlen=100)
    batch_size = config['batch_size']
    update_info = {}
    num_updates = 0
    first_time = last_time = time.time()

    def log_eval(step):
        eval_metrics = run_evaluation(agent, env, config)
        wandb.log(eval_metrics, step=step)
        eval_logger.log(eval_metrics, step=step)

    if FLAGS.train_steps == 0 or FLAGS.train_steps % FLAGS.eval_interval != 0:
        log_eval(step_offset)  # Starting point of the online phase (otherwise the offline phase just evaluated it).

    for i in tqdm.tqdm(range(1, FLAGS.online_steps + 1), smoothing=0.1, dynamic_ncols=True):
        # Collect one environment step.
        episode = collector.step()
        if episode is not None:
            online_buffer.add_episode(episode['observations'], episode['actions'])
            recent_episodes.append(episode)
            row = dict(
                length=episode['length'],
                success=episode['success'],
                init_ij=f'{episode["init_ij"][0]}_{episode["init_ij"][1]}',
                goal_ij=f'{episode["goal_ij"][0]}_{episode["goal_ij"][1]}',
                num_teleports=len(episode['teleports']),
                teleports=';'.join(f'b{b}>w{w}' for b, w in episode['teleports']),
            )
            episode_logger.log(row, step=step_offset + i)

        # Mix online and offline data in each batch (the batch size stays fixed, so nothing recompiles).
        num_online = online_buffer.num_transitions
        if num_online == 0:
            num_online_batch = 0
        elif not FLAGS.online_offline_data:
            num_online_batch = batch_size
        elif FLAGS.online_ratio is None:
            num_online_batch = int(round(batch_size * num_online / (num_online + num_offline)))
        else:
            num_online_batch = int(round(batch_size * FLAGS.online_ratio))
        num_offline_batch = batch_size - num_online_batch if FLAGS.online_offline_data else 0

        if num_online_batch + num_offline_batch > 0:
            for _ in range(FLAGS.online_utd):
                batch = concat_batches(
                    [
                        train_dataset.sample(num_offline_batch) if num_offline_batch > 0 else None,
                        online_buffer.sample(num_online_batch) if num_online_batch > 0 else None,
                    ]
                )
                agent, update_info = agent.update(batch)
                num_updates += 1

        # Log metrics.
        if i % FLAGS.log_interval == 0:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            if val_dataset is not None and num_updates > 0:
                val_batch = val_dataset.sample(batch_size)
                _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
            train_metrics['online/num_episodes'] = collector.num_episodes
            train_metrics['online/num_transitions'] = num_online
            train_metrics['online/batch_fraction'] = num_online_batch / batch_size
            train_metrics['online/num_updates'] = num_updates
            train_metrics['online/recent_success'] = (
                np.mean([e['success'] for e in recent_episodes]) if recent_episodes else float('nan')
            )
            train_metrics['online/recent_length'] = (
                np.mean([e['length'] for e in recent_episodes]) if recent_episodes else float('nan')
            )
            train_metrics.update(
                {f'online/recent_{k}': v for k, v in teleport_stats([e['teleports'] for e in recent_episodes]).items()}
            )
            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            last_time = time.time()
            wandb.log(train_metrics, step=step_offset + i)
            train_logger.log(train_metrics, step=step_offset + i)

        # Evaluate agent.
        if i % FLAGS.eval_interval == 0 or i == FLAGS.online_steps:
            log_eval(step_offset + i)

        # Save agent.
        if i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, step_offset + i)

    train_logger.close()
    episode_logger.close()
    eval_logger.close()
    return agent


def main(_):
    # Set up logger.
    exp_name = get_exp_name(FLAGS.seed)
    setup_wandb(project='OGBench', group=FLAGS.run_group, name=exp_name)

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    # Set up environment and dataset.
    config = FLAGS.agent
    env, train_dataset, val_dataset = make_env_and_datasets(
        FLAGS.env_name, frame_stack=config['frame_stack'], dataset_dir=FLAGS.dataset_dir, **eval_env_kwargs()
    )

    dataset_class = {
        'GCDataset': GCDataset,
        'HGCDataset': HGCDataset,
        'DelphicGCDataset': DelphicGCDataset,
        'DelphicWMDataset': DelphicWMDataset,
    }[config['dataset_class']]
    train_dataset = dataset_class(Dataset.create(**train_dataset), config)
    if val_dataset is not None:
        val_dataset = dataset_class(Dataset.create(**val_dataset), config)

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    example_batch = train_dataset.sample(1)
    if config['discrete']:
        # Fill with the maximum action to let the agent know the action space size.
        example_batch['actions'] = np.full_like(example_batch['actions'], env.action_space.n - 1)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )

    if FLAGS.train_steps == 0 and FLAGS.online_steps == 0:
        # Evaluation only: evaluate saved checkpoints without training them.
        assert FLAGS.restore_path is not None, 'Evaluation only (no training steps) needs --restore_path.'
        if FLAGS.eval_epochs:
            epochs = sorted(int(epoch) for epoch in FLAGS.eval_epochs.split(','))
        else:
            assert FLAGS.restore_epoch is not None, 'Evaluation only needs --restore_epoch or --eval_epochs.'
            epochs = [FLAGS.restore_epoch]
        eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
        for epoch in epochs:
            agent = restore_agent(agent, FLAGS.restore_path, epoch)
            eval_metrics = run_evaluation(agent, env, config)
            wandb.log(eval_metrics, step=epoch)
            eval_logger.log(eval_metrics, step=epoch)
            overall = eval_metrics['evaluation/overall_success']
            print(f'Evaluated step {epoch}: overall success {overall:.3f}', flush=True)
        eval_logger.close()
        return

    # Restore agent.
    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    first_time = time.time()
    last_time = time.time()
    delphic_eval = None
    if hasattr(agent, 'delphic_scores'):
        # Fixed tuples (from the validation data if there is any), so changes reflect learning, not resampling.
        delphic_eval = build_eval_set(val_dataset or train_dataset, env, per_subset=FLAGS.delphic_eval_size)
        delphic_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'delphic.csv'))
        print('Delphic evaluation set:', {k: int(v.sum()) for k, v in delphic_eval[1].items()}, flush=True)
    heatmaps = None
    # The heatmaps read the scores of agents/delphic_crl.py, agents/delphic_wm_crl.py and agents/delphic_wm_pe.py.
    heatmap_agents = ('delphic_crl', 'delphic_wm_crl', 'delphic_wm_pe')
    if delphic_eval is not None and FLAGS.heatmap_interval > 0 and config['agent_name'] in heatmap_agents:
        if hasattr(env.unwrapped, 'maze_map'):
            goals = [g for g in FLAGS.heatmap_goals.split(',') if g]
            heatmaps = HeatmapSet(val_dataset or train_dataset, MazeLayout(env), goals, FLAGS.heatmap_states)
            heatmap_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'heatmap.csv'))
            os.makedirs(os.path.join(FLAGS.save_dir, 'heatmaps'), exist_ok=True)
        else:
            print('Delphic heatmaps need a maze environment; not logging them.', flush=True)
    for i in tqdm.tqdm(range(1, FLAGS.train_steps + 1), smoothing=0.1, dynamic_ncols=True):
        # Update agent.
        batch = train_dataset.sample(config['batch_size'])
        agent, update_info = agent.update(batch)

        # Log metrics.
        if i % FLAGS.log_interval == 0:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            if val_dataset is not None:
                val_batch = val_dataset.sample(config['batch_size'])
                _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        # Delphic uncertainty on the fixed evaluation set.
        if delphic_eval is not None and (i == 1 or i % FLAGS.delphic_interval == 0):
            world_model_agents = ('delphic_wm_crl', 'delphic_wm_pe')
            metrics_fn = delphic_wm_metrics if config['agent_name'] in world_model_agents else delphic_metrics
            delphic_logs = metrics_fn(agent, *delphic_eval)
            wandb.log(delphic_logs, step=i)
            delphic_logger.log(delphic_logs, step=i)

        # Delphic disagreement over the maze.
        if heatmaps is not None and (i % FLAGS.heatmap_interval == 0 or i == FLAGS.train_steps):
            log_heatmaps(agent, heatmaps, config, i, heatmap_logger)

        # Evaluate agent (not agents without a policy, such as delphic_wm_pe).
        if getattr(agent, 'evaluate_in_env', True) and (i == 1 or i % FLAGS.eval_interval == 0):
            eval_metrics = run_evaluation(agent, env, config)
            wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)

        # Save agent.
        if i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)

    train_logger.close()
    eval_logger.close()
    if delphic_eval is not None:
        delphic_logger.close()
    if heatmaps is not None:
        heatmap_logger.close()

    if FLAGS.online_steps > 0:
        run_online(agent, env, train_dataset, val_dataset, config, step_offset=FLAGS.train_steps)


if __name__ == '__main__':
    app.run(main)
