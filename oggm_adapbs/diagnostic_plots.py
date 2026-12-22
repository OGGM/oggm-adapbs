"""Diagnostic plots of how AdaPBS converges (supplementary).

Not needed for a run: the saved outputs keep the final ``weight`` of each
particle, which is all the posterior needs. These plots show *how* AdaPBS
gets there, iteration by iteration, from the in-memory result of
:py:func:`oggm_adapbs.adapbs.run_adapbs` (its ``weights_per_iteration``,
which are not saved). They are meant for checking a setup and for
tutorials. Nothing else in the package uses this module: it can be removed
(with ``tests/test_diagnostic_plots.py``) without changing anything else.

:py:func:`dynamic_equifinality_with_history` runs
:py:func:`oggm_adapbs.dynamic.dynamic_equifinality_adapbs` on a glacier as
usual and also returns the result of AdaPBS, with the weights after each
iteration. The run is the usual one (same particles and weights as without
this function, for the same seed), so its dataset can go on to the hydro
rerun: everything runs once. Then:

- :py:func:`plot_weights_per_iteration`: the particles so far in
  observation space, coloured by their weight, one panel per iteration;
- :py:func:`plot_convergence_trace`: the weighted mean and spread of the
  misfit (in observation errors) after each iteration;
- :py:func:`plot_neff`: the effective sample size after each iteration,
  and the threshold at which AdaPBS stops adapting.

Example::

    from oggm_adapbs.diagnostic_plots import (
        dynamic_equifinality_with_history, observations_of, plot_neff,
        plot_weights_per_iteration, plot_convergence_trace)
    ds, res = dynamic_equifinality_with_history(gdir, n_particles=200,
                                                seed=0)
    obs, obs_err, names = observations_of(ds)
    plot_weights_per_iteration(res, obs, obs_err, names)
    plot_convergence_trace(res, obs, obs_err, names)
    plot_neff(res, ds.attrs['neff_threshold'])
    # ... then as usual, e.g. dynamic_hydro_rerun(gdir, ds, ...)
"""
import numpy as np


def dynamic_equifinality_with_history(gdir, **kwargs):
    """:py:func:`oggm_adapbs.dynamic.dynamic_equifinality_adapbs`, which
    also returns the result of AdaPBS
    (:py:func:`oggm_adapbs.adapbs.run_adapbs`), with the weights after
    each iteration.

    It calls ``dynamic_equifinality_adapbs`` unchanged and records the
    result of ``run_adapbs`` on the way (``run_adapbs`` is replaced by a
    recording copy during the call, then restored), so the run is exactly
    the usual one.

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory
    **kwargs
        the arguments of ``dynamic_equifinality_adapbs``

    Returns
    -------
    (ds, res): the usual dataset, and the result of ``run_adapbs``
    """
    from oggm_adapbs.dynamic import equifinality
    recorded = []
    original = equifinality.run_adapbs

    def recording_run_adapbs(*args, **kw):
        res = original(*args, **kw)
        recorded.append(res)
        return res

    equifinality.run_adapbs = recording_run_adapbs
    try:
        ds = equifinality.dynamic_equifinality_adapbs(gdir, **kwargs)
    finally:
        equifinality.run_adapbs = original
    if ds is None or len(recorded) != 1:
        raise RuntimeError(f'{gdir.rgi_id}: the AdaPBS run failed (see the '
                           'log).')
    return ds, recorded[0]


def observations_of(ds):
    """The observations, their errors and their names in a dataset of
    ``dynamic_equifinality_adapbs``, for the plots."""
    return (ds['ref_obs'].values, ds['ref_obs_err'].values,
            [str(o) for o in ds['obs'].values])


def _misfits(res, obs, obs_err):
    """(pred - obs) / obs_err and the weights of the particles so far, after
    each iteration. Failed runs (NaN) have a zero weight and are left
    out."""
    pred = np.asarray(res['pred'], dtype=float)
    out = []
    for w in res['weights_per_iteration']:
        w = np.ravel(w)
        p = pred[:len(w)]
        ok = np.all(np.isfinite(p), axis=1) & (w > 0)
        out.append(((p[ok] - obs) / obs_err, w[ok] / w[ok].sum()))
    return out


def _weight_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list('grey_red', ['lightgrey', 'red'])


def plot_weights_per_iteration(res, obs, obs_err, obs_names, pairs=None,
                               title=None):
    """The particles run so far in observation space, coloured by their
    weight, one column per iteration: the weight should move to the
    observation (cross, and ±1 error bands).

    Parameters
    ----------
    res : dict
        the result of :py:func:`oggm_adapbs.adapbs.run_adapbs`
    obs, obs_err : arrays
        the observations and their errors
    obs_names : list of str
        axis labels
    pairs : list of (int, int), optional
        the pairs of observations to plot, one row each (x, y). Default:
        (0, 1), and with three observations also (2, 1) and (0, 2)
    title : str, optional

    Returns
    -------
    the figure
    """
    import matplotlib.pyplot as plt
    obs = np.asarray(obs, dtype=float)
    obs_err = np.broadcast_to(np.asarray(obs_err, dtype=float), obs.shape)
    if pairs is None:
        pairs = [(0, 1), (2, 1), (0, 2)] if len(obs) > 2 else [(0, 1)]
    pred = np.asarray(res['pred'], dtype=float)
    wpi = res['weights_per_iteration']
    n_it = len(wpi)
    fig, axs = plt.subplots(len(pairs), n_it,
                            figsize=(3.2 * n_it, 3.4 * len(pairs)),
                            sharex='row', sharey='row', squeeze=False)
    cmap = _weight_cmap()
    for r, (ix, iy) in enumerate(pairs):
        for j, w in enumerate(wpi):
            ax = axs[r, j]
            w = np.ravel(w)
            p = pred[:len(w)]
            ok = np.all(np.isfinite(p), axis=1)
            order = np.argsort(w[ok])  # heaviest on top
            ax.scatter(p[ok][order, ix], p[ok][order, iy], c=w[ok][order],
                       cmap=cmap, s=6)
            mean = np.average(p[ok], axis=0, weights=w[ok])
            ax.plot(mean[ix], mean[iy], 'o', color='red', ms=8, mec='black',
                    label='Weighted mean')
            ax.axvspan(obs[ix] - obs_err[ix], obs[ix] + obs_err[ix],
                       color='teal', alpha=0.1)
            ax.axhspan(obs[iy] - obs_err[iy], obs[iy] + obs_err[iy],
                       color='teal', alpha=0.1)
            ax.plot(obs[ix], obs[iy], 'x', color='teal', ms=10, mew=2,
                    label='Observation ±1σ')
            ax.set_xlabel(obs_names[ix])
            if r == 0:
                ax.set_title(f'Iteration {j + 1}')
        axs[r, 0].set_ylabel(obs_names[iy])
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(title or 'Particles so far, coloured by weight '
                          '(grey: low, red: high)')
    fig.tight_layout()
    return fig


def plot_convergence_trace(res, obs, obs_err, obs_names, title=None):
    """The weighted mean ± weighted standard deviation of the misfit
    (prediction - observation) / error of the particles so far, after each
    iteration. Converging: the mean goes to 0 and the band within ±1.

    Parameters as :py:func:`plot_weights_per_iteration`.

    Returns
    -------
    the figure
    """
    import matplotlib.pyplot as plt
    obs = np.asarray(obs, dtype=float)
    obs_err = np.broadcast_to(np.asarray(obs_err, dtype=float), obs.shape)
    per_it = _misfits(res, obs, obs_err)
    mean = np.array([np.average(z, axis=0, weights=w) for z, w in per_it])
    sd = np.array([np.sqrt(np.average((z - m) ** 2, axis=0, weights=w))
                   for (z, w), m in zip(per_it, mean)])
    it = np.arange(1, len(per_it) + 1)
    fig, axs = plt.subplots(1, len(obs), figsize=(4.5 * len(obs), 3.6),
                            sharex=True, squeeze=False)
    for k, ax in enumerate(axs[0]):
        ax.axhspan(-1, 1, color='teal', alpha=0.1, label='Observation ±1σ')
        ax.axhline(0, color='teal', lw=1.5)
        line, = ax.plot(it, mean[:, k], 'o-', label='Weighted mean')
        ax.fill_between(it, mean[:, k] - sd[:, k], mean[:, k] + sd[:, k],
                        color=line.get_color(), alpha=0.2,
                        label='±1 weighted SD')
        ax.set_title(obs_names[k])
        ax.set_xlabel('Iteration')
        ax.xaxis.get_major_locator().set_params(integer=True)
    axs[0, 0].set_ylabel('(prediction - observation) / σ')
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(title or 'Convergence to the observations')
    fig.tight_layout()
    return fig


def plot_neff(res, neff_threshold=0.3, title=None):
    """The effective sample size Neff / Ne after each iteration (from the
    ``diagnostics`` of :py:func:`oggm_adapbs.adapbs.run_adapbs`, also saved
    as ``adapbs_neff_frac`` in the outputs). AdaPBS adapts while it is below
    ``neff_threshold``.

    Returns
    -------
    the figure
    """
    import matplotlib.pyplot as plt
    d = res['diagnostics']
    fig, ax = plt.subplots(figsize=(4.5, 3.4))
    ax.plot(d['iteration'], d['neff_frac'], 'o-')
    ax.axhline(neff_threshold, color='grey', ls='--',
               label=f'threshold ({neff_threshold:g})')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Neff / Ne')
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.legend(fontsize=8)
    ax.set_title(title or 'Effective sample size')
    fig.tight_layout()
    return fig
