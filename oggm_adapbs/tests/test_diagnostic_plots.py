"""Tests of the supplementary diagnostic plots (oggm_adapbs.diagnostic_plots).

Removable together with the module."""
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from numpy.testing import assert_allclose  # noqa: E402

from oggm_adapbs.dynamic import equifinality  # noqa: E402
from oggm_adapbs.dynamic import dynamic_equifinality_adapbs  # noqa: E402
from oggm_adapbs.diagnostic_plots import (  # noqa: E402
    dynamic_equifinality_with_history, observations_of,
    plot_weights_per_iteration, plot_convergence_trace, plot_neff)


class TestDiagnosticPlots:
    # (a class: OGGM's hef_gdir fixture needs one)

    @pytest.mark.slow
    def test_dynamic_equifinality_with_history(self, hef_gdir, tmp_path):
        n = 20
        kwargs = dict(state_year=2000, spinup_years=20,
                      initial_state_years=10,
                      ref_mb_period='1990-01-01_2000-01-01',
                      ref_mb=-700, ref_mb_err=500, mb_err_factor=0.2,
                      ref_volume=0.6, ref_volume_err=0.2,
                      n_particles=n, max_iterations=2, seed=0)
        original = equifinality.run_adapbs
        ds, res = dynamic_equifinality_with_history(hef_gdir, **kwargs)
        assert equifinality.run_adapbs is original
        # The recorded result is the one of the dataset: the weights after
        # the last iteration are the final weights; after iteration j, they
        # cover the particles of the first j iterations
        wpi = res['weights_per_iteration']
        assert len(wpi) == ds.sizes['adapbs_iteration']
        assert_allclose(res['weights'], ds.weight)
        assert_allclose(np.ravel(wpi[-1]), ds.weight)
        for j, w in enumerate(wpi):
            assert np.ravel(w).size == n * (j + 1)
            assert_allclose(np.sum(w), 1)
        # The usual run: the same as without recording
        ds0 = dynamic_equifinality_adapbs(hef_gdir, **kwargs)
        assert_allclose(ds0.weight, ds.weight)
        assert_allclose(ds0.log10_melt_f, ds.log10_melt_f)

        obs, obs_err, names = observations_of(ds)
        assert names == ['dmdtda', 'area', 'thickness']
        fig = plot_weights_per_iteration(res, obs, obs_err, names)
        # Three pairs of observations (rows), one column per iteration
        assert len(fig.axes) == 3 * len(wpi)
        figs = [fig, plot_convergence_trace(res, obs, obs_err, names),
                plot_neff(res, ds.attrs['neff_threshold'])]
        for k, fig in enumerate(figs):
            fig.savefig(tmp_path / f'fig{k}.png')
            assert (tmp_path / f'fig{k}.png').stat().st_size > 0
            plt.close(fig)
