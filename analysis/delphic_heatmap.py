#!/usr/bin/env python
"""Plot where the Delphic CRL worlds disagree, as heatmaps over the maze, from a saved checkpoint (delphic_crl,
delphic_wm_crl or delphic_wm_pe).

The same figure is logged to W&B during training (delphic/heatmap, every --heatmap_interval steps); this script
makes it from a checkpoint, with any data, goals or resolution. What the panels show is described in
impls/utils/delphic_heatmap.py.

Get a checkpoint from Snellius first (slurm/fetch_delphic_checkpoint.sh), then, from the repository root:
    .venv/bin/python analysis/delphic_heatmap.py --run_dir checkpoints/<group>/<run> \\
        --data checkpoints/data/peek0.75_gen0/antmaze-teleport-navigate-v0-val.npz
    .venv/bin/python analysis/delphic_heatmap.py --run_dir checkpoints/<group>/<run> --step 500000 --goals task2,task4
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'impls'))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run_dir', required=True, help='Folder with flags.json and params_<step>.pkl.')
    p.add_argument('--step', type=int, default=None, help='Checkpoint step (default: the latest).')
    p.add_argument('--data', default=None, help='Dataset .npz whose states are plotted (default: the official '
                   'validation split in ~/.ogbench/data). Use the data the run was trained on when you have it.')
    p.add_argument('--goals', default='task2,shortcut3', help='Comma-separated tasks for the fixed-goal rows '
                   '(task1-5, shortcut1-5); empty for none.')
    p.add_argument('--num_states', type=int, default=50000, help='States sampled (without replacement).')
    p.add_argument('--bins_per_cell', type=int, default=4, help='Bins per maze cell side (4 = 1 x 1 units).')
    p.add_argument('--min_count', type=int, default=5, help='Bins with fewer states are left blank.')
    p.add_argument('--batch_size', type=int, default=1024)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default=None, help='Output image (default: <run_dir>/delphic_heatmap_<step>.png).')
    p.add_argument('--save_npz', action='store_true', help='Also save the per-state values next to the image.')
    return p.parse_args()


def to_tuples(x):
    """JSON lists back to tuples, so that the config is hashable (it is a static argument of the jitted methods)."""
    if isinstance(x, list):
        return tuple(to_tuples(v) for v in x)
    if isinstance(x, dict):
        return {k: to_tuples(v) for k, v in x.items()}
    return x


def latest_step(run_dir):
    steps = [int(m.group(1)) for f in glob.glob(os.path.join(run_dir, 'params_*.pkl'))
             if (m := re.search(r'params_(\d+)\.pkl$', f))]
    if not steps:
        sys.exit(f'No params_<step>.pkl in {run_dir}.')
    return max(steps)


def main():
    args = parse_args()
    import ogbench
    from ogbench.utils import load_dataset

    from agents import agents
    from utils.datasets import Dataset
    from utils.delphic import DelphicGCDataset
    from utils.delphic_wm import DelphicWMDataset
    from utils.delphic_heatmap import HeatmapSet, MazeLayout, make_figure
    from utils.flax_utils import restore_agent

    step = args.step if args.step is not None else latest_step(args.run_dir)
    with open(os.path.join(args.run_dir, 'flags.json')) as f:
        flags = json.load(f)
    config = to_tuples(flags['agent'])
    dataset_classes = {'delphic_crl': DelphicGCDataset, 'delphic_wm_crl': DelphicWMDataset,
                       'delphic_wm_pe': DelphicWMDataset}
    if config['agent_name'] not in dataset_classes:
        sys.exit(f"{args.run_dir} is a {config['agent_name']} run, not one of {sorted(dataset_classes)}.")
    data_path = args.data or os.path.expanduser(f"~/.ogbench/data/{flags['env_name']}-val.npz")
    dataset_class = dataset_classes[config['agent_name']]
    dataset = dataset_class(Dataset.create(**load_dataset(data_path, compact_dataset=True)), config)
    env = ogbench.make_env_and_datasets(flags['env_name'], env_only=True, task_set='all')
    layout = MazeLayout(env)

    ex = dataset.sample(1)
    agent = agents[config['agent_name']].create(flags['seed'], ex['observations'], ex['actions'], config)
    agent = restore_agent(agent, args.run_dir, step)

    goals = [g for g in args.goals.split(',') if g]
    unknown = [g for g in goals if g not in layout.goals]
    if unknown:
        sys.exit(f'Unknown tasks {unknown}; choose from {sorted(layout.goals)}.')
    hset = HeatmapSet(dataset, layout, goals=goals, num_states=args.num_states, seed=args.seed)
    values = hset.compute(agent, batch_size=args.batch_size)

    run = os.path.basename(os.path.normpath(args.run_dir))
    fig = make_figure(hset, values, config.get('world_types'), title=f'{run}, step {step}, {os.path.basename(data_path)}: ',
                      bins_per_cell=args.bins_per_cell, min_count=args.min_count)
    out = args.out or os.path.join(args.run_dir, f'delphic_heatmap_{step}.png')
    fig.savefig(out, dpi=140)
    print(f'Saved {out}')

    if args.save_npz:
        flat = {f'{name}_{k}': v for name, res in values.items() for k, v in res.items()}
        np.savez_compressed(os.path.splitext(out)[0] + '.npz', xy=hset.xy, idxs=hset.idxs, **flat)

    for k, v in hset.summary(values).items():
        print(f'{k}: {v:.4f}')


if __name__ == '__main__':
    main()
