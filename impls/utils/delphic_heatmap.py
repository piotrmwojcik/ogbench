"""Heatmaps of where the Delphic CRL worlds disagree, over the maze (used by main.py and analysis/delphic_heatmap.py).

Dataset states are binned by the ant's x-y position; each bin shows the mean over its states of a per-state value:
  - sd over worlds of F_w (= sqrt of the delphic uncertainty u; with two worlds |F_0 - F_1| / 2), in the critic's
    log-ratio units: 0.1 means the worlds' predicted reachability differs by about 20%;
  - F_confounded - F_unconfounded (red: the confounded world is more optimistic);
  - the CRL score f, for reference.

Rows of the figure:
  - 'data': dataset actions, each state with its own future goal and window, as in training: counterfactual (prior
    belief) and observational (posterior given the window) disagreement on a shared colour scale, and the signed
    difference under the prior.
  - one row per goal task: the actor's own action at every state towards that task's goal: counterfactual
    disagreement, the signed difference, and the CRL score f(s, pi(s, g), g).

For the world-model agents (agents/delphic_wm_crl.py, agents/delphic_wm_pe.py; W world models with latent z, see
utils/delphic_wm.py) the panels are those of make_wm_figure: the sd over worlds of S_w = log Q_w with posterior z and
the CRL actor's importance ratio (the paper's delphic uncertainty; agents with a policy only), with prior z, and with
posterior z without the ratio (observational), plus the critic's score and the sd over bootstrap heads (epistemic).
"""

import numpy as np

WALL, FLOOR, TEXT, TEXT2 = '#3d3d3d', '#f3f1e8', '#191919', '#666666'


class MazeLayout:
    """Maze geometry from a locomaze environment: walls, black holes, white holes and task goals, in x-y."""

    def __init__(self, env):
        maze = env.unwrapped
        self.maze_map = np.array(maze.maze_map)
        self.unit = float(maze._maze_unit)
        self.offset = np.array([maze._offset_x, maze._offset_y], dtype=float)
        info = getattr(maze, '_teleport_info', None) or {}
        self.holes = np.array(info.get('teleport_in_xys', []), dtype=float).reshape(-1, 2)
        self.landings = np.array(info.get('teleport_out_xys', []), dtype=float).reshape(-1, 2)
        self.goals = {t['task_name']: np.array(t['goal_xy'], dtype=float) for t in maze.task_infos}

    def cells(self, xy):
        """x-y positions (N, 2) to continuous cell coordinates (N, 2) as (column j, row i)."""
        return (np.asarray(xy, dtype=float) + self.offset) / self.unit

    def bin_mean(self, xy, values, bins_per_cell=4, min_count=5):
        """Mean of `values` per bin; NaN where fewer than `min_count` states."""
        h, w = self.maze_map.shape
        c = self.cells(xy)
        bj = np.floor((c[:, 0] + 0.5) * bins_per_cell).astype(int)
        bi = np.floor((c[:, 1] + 0.5) * bins_per_cell).astype(int)
        nh, nw = h * bins_per_cell, w * bins_per_cell
        ok = (bj >= 0) & (bj < nw) & (bi >= 0) & (bi < nh)
        flat = bi[ok] * nw + bj[ok]
        count = np.bincount(flat, minlength=nh * nw)
        total = np.bincount(flat, weights=np.asarray(values, dtype=float)[ok], minlength=nh * nw)
        return np.where(count >= min_count, total / np.maximum(count, 1), np.nan).reshape(nh, nw)


class HeatmapSet:
    """A fixed set of dataset states (and, per goal task, a goal observation) to compute heatmaps on.

    The states, their goals and windows are drawn once (fixed seed), so heatmaps at different steps are comparable.
    Batches are re-sampled per chunk with a chunk-specific seed instead of being stored, which keeps memory small,
    and the global numpy RNG state is restored afterwards, so training's sampling is unaffected.
    """

    def __init__(self, gc_dataset, layout, goals=('task2', 'shortcut3'), num_states=30000, seed=0):
        self.dataset = gc_dataset
        self.layout = layout
        self.seed = seed
        ds = gc_dataset.dataset
        valid = ds.valid_idxs if 'valids' in ds else np.arange(ds.size - 1)
        rng = np.random.default_rng(seed)
        self.idxs = np.sort(rng.choice(valid, size=min(num_states, len(valid)), replace=False))
        obs = ds['observations']
        self.xy = obs[self.idxs, :2]
        self.goal_obs = {}
        for name in goals:
            if name not in layout.goals:
                print(f'Delphic heatmap: no task {name} in this environment (task_set?); skipping it.', flush=True)
                continue
            # A real observation at the goal: the dataset state closest to the goal position.
            self.goal_obs[name] = obs[np.argmin(np.linalg.norm(obs[:, :2] - layout.goals[name], axis=-1))]

    def _chunk(self, k, batch_size):
        """Chunk k of the states as a dataset batch (goals and windows as in training), padded to batch_size."""
        idxs = self.idxs[k * batch_size : (k + 1) * batch_size]
        n = len(idxs)
        idxs = np.concatenate([idxs, np.full(batch_size - n, idxs[-1])])
        state = np.random.get_state()
        np.random.seed(self.seed * 100003 + k)
        # DelphicWMDataset draws its windows with its own generator: fix it per chunk too, and give the training
        # windows their generator back afterwards. evaluation=True adds windows for all rows.
        window_rng = getattr(self.dataset, 'window_rng', None)
        if window_rng is not None:
            self.dataset.window_rng = np.random.default_rng(self.seed * 100003 + k)
        try:
            batch = self.dataset.sample(batch_size, idxs=idxs, evaluation=window_rng is not None)
        finally:
            np.random.set_state(state)
            if window_rng is not None:
                self.dataset.window_rng = window_rng
        return batch, n

    def compute(self, agent, batch_size=1024):
        """Per-state values: {'data': {...}, <goal task>: {...}}, each value with the state axis last."""
        if agent.config['agent_name'] in ('delphic_wm_crl', 'delphic_wm_pe'):
            return self._compute_wm(agent, batch_size)
        out = {'data': [], **{g: [] for g in self.goal_obs}}
        for k in range((len(self.idxs) + batch_size - 1) // batch_size):
            batch, n = self._chunk(k, batch_size)
            res = agent.delphic_scores(batch)
            out['data'].append({key: np.asarray(res[key])[..., :n] for key in
                                ('cf_scores', 'obs_scores', 'cf_var', 'obs_var', 'base')})
            for g, goal in self.goal_obs.items():
                goals = np.broadcast_to(goal, batch['observations'].shape)
                res = agent.delphic_actor_scores(batch['observations'], goals)
                out[g].append({key: np.asarray(res[key])[..., :n] for key in ('cf_scores', 'cf_var', 'base')})
        return {name: {key: np.concatenate([c[key] for c in chunks], axis=-1) for key in chunks[0]}
                for name, chunks in out.items()}

    def _compute_wm(self, agent, batch_size):
        """As compute, for the world-model agents (agents/delphic_wm_crl.py, agents/delphic_wm_pe.py).

        'data': dataset actions, each state with its own future goal; per goal task: the CRL actor's action at every
        state towards that goal, or, for agents without a policy (delphic_wm_pe), the dataset action. Values: is_var
        (posterior z, importance ratio of the CRL actor; agents with a policy only), prior_var (prior z), obs_var
        (posterior z, no ratio; not in the actor rows), epistemic_var (over bootstrap heads, mean over worlds) and base
        (the critic's score f(s, a, g)).
        """
        has_policy = getattr(agent, 'evaluate_in_env', True)
        keys = ('is_var', 'prior_var', 'obs_var', 'epistemic', 'base')
        out = {'data': [], **{g: [] for g in self.goal_obs}}
        for k in range((len(self.idxs) + batch_size - 1) // batch_size):
            batch, n = self._chunk(k, batch_size)
            res = agent.delphic_scores(batch, use_actor=False)
            out['data'].append({key: np.asarray(res[key])[:n] for key in keys if key in res})
            for g, goal in self.goal_obs.items():
                goal_batch = dict(batch, value_goals=np.broadcast_to(goal, batch['observations'].shape))
                res = agent.delphic_scores(goal_batch, use_actor=has_policy)
                skip = ('obs_var',) if has_policy else ()
                out[g].append({key: np.asarray(res[key])[:n] for key in keys if key in res and key not in skip})
        values = {name: {key: np.concatenate([c[key] for c in chunks]) for key in chunks[0]}
                  for name, chunks in out.items()}
        for res in values.values():
            res['epistemic_var'] = res.pop('epistemic')
        return values

    def summary(self, values, near=1.5):
        """Scalar summaries: mean sd (over worlds, or over heads for epistemic_var) near the black holes (within
        `near` cells) and elsewhere, for every *_var value."""
        layout = self.layout
        if len(layout.holes) == 0:
            return {}
        dist = np.min(np.linalg.norm(self.xy[:, None] - layout.holes[None], axis=-1), axis=1)
        close = dist < near * layout.unit
        metrics = {}
        for name, res in values.items():
            for belief in [key[: -len('_var')] for key in res if key.endswith('_var')]:
                sd = np.sqrt(np.maximum(res[f'{belief}_var'], 0))
                prefix = f'{name}_{belief}'
                metrics[f'{prefix}_sd_near_hole'] = float(sd[close].mean()) if close.any() else np.nan
                metrics[f'{prefix}_sd_elsewhere'] = float(sd[~close].mean()) if (~close).any() else np.nan
                metrics[f'{prefix}_sd_ratio'] = metrics[f'{prefix}_sd_near_hole'] / max(
                    metrics[f'{prefix}_sd_elsewhere'], 1e-12)
        return metrics


def world_indices(world_types):
    if isinstance(world_types, str):
        world_types = world_types.split(',')
    world_types = list(world_types)
    conf = world_types.index('confounded') if 'confounded' in world_types else len(world_types) - 1
    unconf = world_types.index('unconfounded') if 'unconfounded' in world_types else 0
    return world_types, conf, unconf


def draw_panel(ax, layout, grid, title, cmap, norm, goal_xy=None, cbar_label=''):
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    h, w = layout.maze_map.shape
    ax.add_patch(mpatches.Rectangle((-0.5, -0.5), w, h, color=FLOOR, zorder=0))
    im = ax.imshow(np.ma.masked_invalid(grid), extent=(-0.5, w - 0.5, h - 0.5, -0.5), cmap=cmap, norm=norm,
                   interpolation='nearest', zorder=1)
    for i in range(h):
        for j in range(w):
            if layout.maze_map[i, j] == 1:
                ax.add_patch(mpatches.Rectangle((j - 0.5, i - 0.5), 1, 1, color=WALL, zorder=2, linewidth=0))
    # Holes as rings, so that the heatmap stays visible inside them.
    for points, name, style in ((layout.holes, 'B', dict(linewidth=1.6)),
                                (layout.landings, 'W', dict(linewidth=1.0, linestyle='--'))):
        for k, (j, i) in enumerate(layout.cells(points)):
            ax.add_patch(mpatches.Circle((j, i), 0.36, fill=False, edgecolor='black', zorder=3, **style))
            ax.text(j - 0.47, i - 0.47, f'{name}{k}', color=TEXT, ha='left', va='top', fontsize=7, zorder=4,
                    fontweight='bold' if name == 'B' else 'normal')
    if goal_xy is not None:
        j, i = layout.cells(np.asarray(goal_xy)[None])[0]
        ax.plot(j, i, marker='*', markersize=13, color='white', markeredgecolor='black', zorder=5)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, fontsize=9, color=TEXT, loc='left')
    cb = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=TEXT2)
    cb.outline.set_visible(False)
    cb.set_label(cbar_label, fontsize=7, color=TEXT2)


def _pyplot():
    import sys

    import matplotlib

    if 'matplotlib.pyplot' not in sys.modules:
        matplotlib.use('Agg')  # No display on the cluster.
    import matplotlib.pyplot as plt

    return plt


def _seq_norm(*grids):
    import matplotlib.colors as mcolors

    finite = np.concatenate([g[np.isfinite(g)] for g in grids])
    top = np.percentile(finite, 99) if len(finite) else 1.0
    return mcolors.Normalize(0, max(top, 1e-6))


def make_wm_figure(hset, values, title='', bins_per_cell=4, min_count=5):
    """Heatmap figure of the world-model agents (matplotlib Figure; the caller closes it).

    Each delphic panel bins the sd over worlds of S_w = log Q_w (with the CRL actor's importance ratio for 'posterior
    z, ratio'); the epistemic panel bins the sd over bootstrap heads of the score, averaged over worlds. Rows: 'data'
    (dataset actions, own future goal), then one per goal task (the CRL actor's action towards that goal, or the
    dataset action for agents without a policy). The delphic panels of a row share one colour scale.
    """
    import matplotlib.colors as mcolors

    plt = _pyplot()
    layout = hset.layout
    seq = plt.get_cmap('Blues')

    def grid(v):
        return layout.bin_mean(hset.xy, v, bins_per_cell, min_count)

    def sd_grid(var):
        return grid(np.sqrt(np.maximum(var, 0)))

    delphic = (('is_var', 'delphic (posterior z, ratio of the CRL actor)'), ('prior_var', 'delphic (prior z)'),
               ('obs_var', 'observational (posterior z, no ratio)'))
    names = list(values)
    ncols = max(sum(key in values[name] for key, _ in delphic) + 2 for name in names)
    fig, axes = plt.subplots(len(names), ncols, figsize=(5 * ncols, 3.9 * len(names)), squeeze=False)
    for ax, name in zip(axes, names):
        res = values[name]
        if name == 'data':
            goal, who = None, 'Dataset actions'
        else:
            goal = layout.goals[name]
            who = f'Actor towards {name} goal' if 'is_var' in res else f'Dataset actions towards {name} goal'
        panels = [(sd_grid(res[key]), label) for key, label in delphic if key in res]
        norm = _seq_norm(*[g for g, _ in panels])
        for col, (g, label) in enumerate(panels):
            draw_panel(ax[col], layout, g, f'{who}: {label}', seq, norm, goal_xy=goal,
                       cbar_label='sd over worlds of log Q_w')
        col = len(panels)
        base = grid(res['base'])
        finite = base[np.isfinite(base)]
        lo, hi = np.percentile(finite, [1, 99]) if len(finite) else (0.0, 1.0)
        draw_panel(ax[col], layout, base, f'{who}: critic score f(s, a, g)', seq,
                   mcolors.Normalize(lo, max(hi, lo + 1e-6)), goal_xy=goal, cbar_label='f')
        epi = sd_grid(res['epistemic_var'])
        draw_panel(ax[col + 1], layout, epi, f'{who}: epistemic (bootstrap heads)', seq, _seq_norm(epi),
                   goal_xy=goal, cbar_label='sd over heads of f_{w,b}')
        for extra in ax[col + 2 :]:
            extra.set_visible(False)
    fig.suptitle(f'{title}{len(hset.idxs)} states, {bins_per_cell}x{bins_per_cell} bins per cell, '
                 f'blank = fewer than {min_count} states', fontsize=10, color=TEXT)
    fig.tight_layout()
    return fig


def make_figure(hset, values, world_types, title='', bins_per_cell=4, min_count=5):
    """The heatmap figure (matplotlib Figure; the caller closes it)."""
    if 'prior_var' in values['data']:
        return make_wm_figure(hset, values, title, bins_per_cell, min_count)

    import matplotlib.colors as mcolors

    plt = _pyplot()
    layout = hset.layout
    world_types, conf, unconf = world_indices(world_types)
    seq, div = plt.get_cmap('Blues'), plt.get_cmap('RdBu_r')

    def grid(v):
        return layout.bin_mean(hset.xy, v, bins_per_cell, min_count)

    def sd_grid(var):
        return grid(np.sqrt(np.maximum(var, 0)))

    seq_norm = _seq_norm

    def div_norm(g):
        finite = np.abs(g[np.isfinite(g)])
        top = max(np.percentile(finite, 99) if len(finite) else 1.0, 1e-6)
        return mcolors.TwoSlopeNorm(0, -top, top)

    sd_label = 'sd over worlds of F_w'
    diff_label = f'F_{world_types[conf]} - F_{world_types[unconf]}'
    names = list(values)
    fig, axes = plt.subplots(len(names), 3, figsize=(15, 3.9 * len(names)), squeeze=False)
    for ax, name in zip(axes, names):
        res = values[name]
        diff = grid(res['cf_scores'][conf] - res['cf_scores'][unconf])
        if name == 'data':
            cf, ob = sd_grid(res['cf_var']), sd_grid(res['obs_var'])
            norm = seq_norm(cf, ob)  # Shared scale, so that the two beliefs can be compared by colour.
            draw_panel(ax[0], layout, cf, 'Dataset actions: counterfactual (prior belief)', seq, norm,
                       cbar_label=sd_label)
            draw_panel(ax[1], layout, ob, 'Dataset actions: observational (posterior given window)', seq, norm,
                       cbar_label=sd_label)
            draw_panel(ax[2], layout, diff, 'Dataset actions: which world is more optimistic (prior)', div,
                       div_norm(diff), cbar_label=diff_label)
        else:
            goal = layout.goals[name]
            cf = sd_grid(res['cf_var'])
            draw_panel(ax[0], layout, cf, f'Actor towards {name} goal: counterfactual', seq, seq_norm(cf),
                       goal_xy=goal, cbar_label=sd_label)
            draw_panel(ax[1], layout, diff, f'Actor towards {name} goal: which world is more optimistic', div,
                       div_norm(diff), goal_xy=goal, cbar_label=diff_label)
            base = grid(res['base'])
            finite = base[np.isfinite(base)]
            lo, hi = np.percentile(finite, [1, 99]) if len(finite) else (0.0, 1.0)
            draw_panel(ax[2], layout, base, f'Actor towards {name} goal: CRL score f(s, pi, g)', seq,
                       mcolors.Normalize(lo, max(hi, lo + 1e-6)), goal_xy=goal, cbar_label='f')
    fig.suptitle(f'{title}{len(hset.idxs)} states, {bins_per_cell}x{bins_per_cell} bins per cell, '
                 f'blank = fewer than {min_count} states', fontsize=10, color=TEXT)
    fig.tight_layout()
    return fig
