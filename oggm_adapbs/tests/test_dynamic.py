import os
import shutil

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

from oggm import cfg
from oggm.exceptions import InvalidParamsError
from oggm_adapbs.dynamic import (DYNAMIC_PARAMS, CLIMATE_PARAMS,
                                 dynamic_prior, mb_param_values, mb_settings,
                                 terminus_step_km2, area_error_km2,
                                 run_dynamic_particle, ParticlePool,
                                 RUNOFF_VARIABLES,
                                 model_counterparts, dynamic_observations,
                                 dynamic_equifinality_adapbs,
                                 select_particles, dynamic_hydro_rerun,
                                 runoff_metrics, runoff_signatures,
                                 save_netcdf)

# The HISTALP test climate ends in December 2002: the test runs end in 2000
RUN_KWARGS = dict(state_year=2000, spinup_years=20, initial_state_years=10,
                  end_year=2000, mb_years=(1990, 2000))
# The model's values of the observations of these runs
OBS_KWARGS = dict(state_year=2000, mb_period=(1990, 2000))


def _params(gdir, **kwargs):
    p = {k: gdir.settings[k] for k in ['melt_f', 'prcp_fac', 'temp_bias']}
    p.update(log10_glen_a_factor=0., initial_state_temp_offset=0.)
    p.update(kwargs)
    return p


def test_select_particles():
    ds = xr.Dataset({'weight': ('particle', [0.5, 0.3, 0.15, 0.05, 0.])})
    idx, w = select_particles(ds, weight_fraction=0.8)
    assert list(idx) == [0, 1]
    assert_allclose(w, [0.5 / 0.8, 0.3 / 0.8])
    idx, w = select_particles(ds, weight_fraction=0.81)
    assert list(idx) == [0, 1, 2]
    idx, w = select_particles(ds)
    assert list(idx) == [0, 1, 2, 3]
    assert_allclose(w.sum(), 1)
    idx, w = select_particles(ds, n_resample=1000, seed=0)
    assert 4 not in idx
    assert_allclose(w.sum(), 1)
    assert_allclose(w[0], 0.5, atol=0.05)


def test_save_netcdf(tmp_path):
    ds = xr.Dataset({'weight': ('particle', [1e-30, 1 - 1e-30]),
                     'runoff': ('particle', [1.234567890123, 2.]),
                     'status': ('particle', ['ok', 'ok'])})
    f = tmp_path / 'test.nc'
    save_netcdf(ds, f)
    with xr.open_dataset(f) as d:
        assert d.weight.dtype == np.float64
        assert d.weight[0] == 1e-30
        assert d.runoff.encoding['dtype'] == np.float32
        assert_allclose(d.runoff, ds.runoff, rtol=1e-6)
        assert list(d.status.values) == ['ok', 'ok']


def test_runoff_metrics():
    # Two particles, 3 years, a runoff of 1 Mt per month (2 in Jul-Sep for
    # the second particle), half of it from melt on the glacier
    monthly = np.ones((2, 3, 12)) * 1e9
    monthly[1, :, 6:9] = 2e9
    dh = xr.Dataset(coords={'particle': [3, 7], 'time': [2000, 2001, 2002],
                            'month': np.arange(1, 13)})
    dh['melt_f'] = ('particle', [4., 6.])
    dh['weight'] = ('particle', [0.4, 0.6])
    dh['runoff_monthly'] = (('particle', 'time', 'month'), monthly)
    dh['runoff'] = dh['runoff_monthly'].sum('month')
    dh['melt_on_glacier'] = dh['runoff'] / 2
    dh.attrs['calibrate_params'] = ['melt_f']
    m = runoff_metrics(dh, period=(2000, 2002))
    assert_allclose(m['runoff'], [12, 15])
    assert_allclose(m['summer_fraction'], [3 / 12, 6 / 15])
    assert_allclose(m['peak_month'][1], 7)
    assert_allclose(m['glacier_melt_share'], 0.5)
    assert_allclose(m['weight'], [0.4, 0.6])
    with pytest.raises(InvalidParamsError):
        runoff_metrics(dh, period=(2000, 2010))


def test_runoff_signatures():
    # Three particles, 1980-2100 (the last year NaN, as in OGGM's output): a
    # runoff peaking in 2041 at 10 Mt (a parabola), with an alternating
    # +-1 Mt, the second one twice as large, the third one failed (NaN).
    # The 11-year moving average of the alternating series is +1/11 in odd
    # years, -1/11 in even years: the peak stays in 2041.
    t = np.arange(1980, 2101)
    base = 10 - 0.01 * (t - 2041) ** 2
    noise = np.where(t % 2 == 0, 1., -1.)
    runoff = np.stack([base + noise, 2 * (base + noise),
                       np.full(len(t), np.nan)]) * 1e9
    runoff[:, -1] = np.nan
    dh = xr.Dataset(coords={'particle': [0, 5, 9], 'time': t})
    dh['weight'] = ('particle', [0.5, 0.5, 0.])
    dh['runoff'] = (('particle', 'time'), runoff)
    dh['on_area'] = (('particle', 'time'), np.full(runoff.shape, 2e6))
    dh['off_area'] = (('particle', 'time'), np.full(runoff.shape, 0.))
    dh.attrs['ref_area_yr'] = 2000
    m = runoff_signatures(dh)
    assert m.attrs['period'] == '1980-2099'
    # Peak water
    assert_allclose(m.peak_water_year[:2], 2041)
    assert_allclose(m.peak_water_magnitude[0], 10 - 0.1 + 1 / 11)
    assert_allclose(m.peak_water_magnitude[1],
                    2 * m.peak_water_magnitude[0])
    # Above 90% of the peak: 0.01 * dt**2 < ~1 (the moving average of the
    # parabola is lower by 0.1, of the noise ~+-0.09)
    assert 15 <= m.peak_water_duration[0] <= 21
    assert m.peak_water_duration[1] == m.peak_water_duration[0]
    assert not m.peak_water_at_edge[:2].any()
    # Reference magnitude 1980-2015
    ref = runoff[:2, :36].mean(axis=1) * 1e-9
    assert_allclose(m.reference_magnitude[:2], ref)
    # Variability: the noise (std 1, slightly less after the moving average)
    assert 0.9 < m.interannual_variability[0] < 1.1
    assert_allclose(m.interannual_variability[1],
                    2 * m.interannual_variability[0])
    # The failed run: NaN
    for v in ['reference_magnitude', 'peak_water_year',
              'peak_water_magnitude', 'peak_water_duration',
              'interannual_variability']:
        assert np.isnan(m[v][2])
    assert not m.peak_water_at_edge[2]
    assert_allclose(m.weight, dh.weight)

    # Per area: mm yr-1 (2 km2 catchment: 1 Mt = 500 mm)
    ma = runoff_signatures(dh, per_area=True)
    assert_allclose(ma.reference_magnitude[:2],
                    m.reference_magnitude[:2] * 500)
    assert ma.reference_magnitude.attrs['units'] == 'mm yr-1'

    # Another period: the peak is before it (already passed)
    m2 = runoff_signatures(dh, period=(2060, 2100), window=5)
    assert_allclose(m2.peak_water_year[:2], 2062)
    assert m2.peak_water_at_edge[:2].all()
    with pytest.raises(InvalidParamsError):
        runoff_signatures(dh, period=(1950, 2000))
    with pytest.raises(InvalidParamsError):
        runoff_signatures(dh, window=10)


class TestDynamic:

    def test_dynamic_prior(self, hef_gdir):
        prior = dynamic_prior(hef_gdir)
        assert prior['params'] == list(DYNAMIC_PARAMS)
        assert_allclose(prior['x_centre'][3:], [0, 0])
        assert_allclose(prior['x_min'][3:], [-1, -2])
        assert_allclose(prior['x_max'][3:], [1, 2])
        assert prior['glen_a_ref'] == cfg.PARAMS['inversion_glen_a']
        # melt_f and prcp_fac in log10: the log10 of the linear prior
        lin = dynamic_prior(hef_gdir, ['melt_f', 'prcp_fac'])
        assert_allclose(prior['x_centre'][:2], np.log10(lin['x_centre']))
        assert_allclose(prior['x_min'][:2], np.log10(lin['x_min']))
        assert_allclose(prior['x_max'][:2], np.log10(lin['x_max']))
        assert 'melt_f' not in prior['centre']
        assert 'log10_melt_f' not in lin['centre']
        assert_allclose(mb_param_values(prior['centre'])['melt_f'],
                        lin['centre']['melt_f'])
        with pytest.raises(InvalidParamsError):
            dynamic_prior(hef_gdir, ['melt_f', 'log10_melt_f'])

        prior = dynamic_prior(hef_gdir,
                              ['initial_state_temp_offset', 'melt_f'],
                              prior_centre={'initial_state_temp_offset': -1,
                                            'melt_f': 6},
                              prior_bounds={
                                  'initial_state_temp_offset': (-4, 1)})
        assert_allclose(prior['x_centre'], [-1, 6])
        assert_allclose(prior['x_min'], [-4, hef_gdir.settings['melt_f_min']])
        assert prior['centre']['log10_glen_a_factor'] == 0

        with pytest.raises(InvalidParamsError):
            dynamic_prior(hef_gdir, ['glen_a'])
        with pytest.raises(InvalidParamsError):
            dynamic_prior(hef_gdir, prior_bounds={
                'initial_state_temp_offset': (1, 2)})

        # The CLIMATE_PARAMS: not in the default prior (the particles keep
        # the values of the settings)
        prior = dynamic_prior(hef_gdir)
        for p in CLIMATE_PARAMS:
            assert p not in prior['centre']
        prior = dynamic_prior(hef_gdir, list(DYNAMIC_PARAMS) +
                              list(CLIMATE_PARAMS),
                              prior_bounds={'temp_melt': (-1.5, 0.5)},
                              prior_centre={'temp_melt': -0.5})
        assert_allclose(prior['x_centre'][-2:], [0, -0.5])
        assert_allclose(prior['x_min'][-2:], [-3, -1.5])
        assert_allclose(prior['x_max'][-2:], [3, 0.5])
        prior = dynamic_prior(hef_gdir, ['temp_melt'])
        assert_allclose(prior['x_centre'], hef_gdir.settings['temp_melt'])
        assert_allclose(prior['x_max'] - prior['x_min'], 2)

    def test_area_error(self, hef_gdir):
        fls = hef_gdir.read_store('model_flowlines')
        step = terminus_step_km2(fls)
        assert 0 < step < 0.2
        assert terminus_step_km2(fls, n_last=1) <= step
        assert_allclose(area_error_km2(8, 0), 0.4)
        assert_allclose(area_error_km2(8, 0.2), np.sqrt(0.4 ** 2 + 0.01))

    def test_run_dynamic_particle(self, hef_gdir):
        gdir = hef_gdir
        glen_a_ref = cfg.PARAMS['inversion_glen_a']
        out = {}
        for name, kw in [('ref', {}),
                         ('cold', dict(initial_state_temp_offset=-1)),
                         ('warm', dict(initial_state_temp_offset=1)),
                         ('soft', dict(log10_glen_a_factor=0.5))]:
            out[name] = run_dynamic_particle(gdir, _params(gdir, **kw),
                                             f'_test_{name}',
                                             glen_a_ref=glen_a_ref,
                                             **RUN_KWARGS)
            assert out[name]['status'] == 'ok'
            c = model_counterparts(out[name], rgi_area_m2=gdir.rgi_area_m2,
                                   **OBS_KWARGS)
            assert np.all(np.isfinite(list(c.values())))
        assert gdir.settings_filesuffix == ''
        assert not [f for f in os.listdir(gdir.dir) if '_test_' in f]

        r = out['ref']
        # Initial state period (10 years) + historical run (21 values)
        assert_allclose(r['time'], np.arange(1970, 2001))
        assert len(r['volume_m3']) == 31
        assert_allclose(r['volume_m3'][0] * 1e-9, r['volume_inversion_km3'])
        assert_allclose(r['volume_m3'][10] * 1e-9,
                        r['volume_initial_state_km3'])
        assert 'hydro' not in r
        # The model's values of the observations. The MB is the mass change
        # per RGI area (1990-2000)
        c = model_counterparts(r, rgi_area_m2=gdir.rgi_area_m2, **OBS_KWARGS)
        dm = r['mass_kg'][-1] - r['mass_kg'][-11]
        assert_allclose(c['dmdtda'], dm / gdir.rgi_area_m2 / 10)
        assert_allclose(c['volume'], r['volume_m3'][-1] * 1e-9)
        assert_allclose(c['area'], r['area_min_h_m2'][-1] * 1e-6)
        # Mean thickness (m): volume / total area (>= area_min_h)
        assert 30 < c['thickness'] < 200
        assert c['thickness'] <= c['volume'] * 1e9 / (c['area'] * 1e6)
        assert 0.3 < r['volume_inversion_km3'] < 1
        with pytest.raises(InvalidParamsError):
            model_counterparts(r, rgi_area_m2=gdir.rgi_area_m2,
                               state_year=2005, mb_period=(1990, 2000))
        # Initial state: colder is bigger
        v = 'volume_initial_state_km3'
        assert (out['cold'][v] > r[v] >
                out['warm'][v])
        # Softer ice is thinner
        assert out['soft']['volume_inversion_km3'] < r['volume_inversion_km3']

        # No initial state period: the historical run starts from the inversion
        r0 = run_dynamic_particle(gdir, _params(gdir), '_test_noinit',
                                  glen_a_ref=glen_a_ref,
                                  **{**RUN_KWARGS, 'initial_state_years': 0})
        assert_allclose(r0['volume_initial_state_km3'],
                        r0['volume_inversion_km3'])
        assert len(r0['volume_m3']) == 21
        assert_allclose(r0['time'], np.arange(1980, 2001))

        # Rejection before the dynamical runs
        rej = run_dynamic_particle(gdir, _params(gdir), '_test_rej',
                                   glen_a_ref=glen_a_ref,
                                   volume_bounds=(10, 20), **RUN_KWARGS)
        assert rej['status'] == 'rejected'
        assert np.all(np.isnan(rej['volume_m3']))
        c = model_counterparts(rej, rgi_area_m2=gdir.rgi_area_m2,
                               **OBS_KWARGS)
        assert np.all(np.isnan(list(c.values())))
        assert np.isnan(rej['volume_initial_state_km3'])
        assert_allclose(rej['volume_inversion_km3'],
                        r['volume_inversion_km3'])
        assert not [f for f in os.listdir(gdir.dir) if '_test_' in f]

        with pytest.raises(InvalidParamsError):
            run_dynamic_particle(gdir, _params(gdir), '',
                                 glen_a_ref=glen_a_ref, **RUN_KWARGS)

        # A glacier which disappears before state_year: a valid run, but no
        # value for the observations
        dis = run_dynamic_particle(gdir, _params(gdir, temp_bias=8.),
                                   '_test_dis', glen_a_ref=glen_a_ref,
                                   **RUN_KWARGS)
        assert dis['status'] == 'ok'
        assert dis['volume_m3'][-1] == 0
        c = model_counterparts(dis, rgi_area_m2=gdir.rgi_area_m2,
                               **OBS_KWARGS)
        assert np.all(np.isnan(list(c.values())))
        assert not [f for f in os.listdir(gdir.dir) if '_test_' in f]

    def test_run_dynamic_particle_climate_params(self, hef_gdir):
        gdir = hef_gdir
        glen_a_ref = cfg.PARAMS['inversion_glen_a']
        s = gdir.settings
        # The particle's settings
        p = _params(gdir, phase_shift=1., temp_melt=0.)
        data = mb_settings(gdir, p)
        assert_allclose(data['temp_all_solid'], s['temp_all_solid'] + 1)
        assert_allclose(data['temp_all_liq'], s['temp_all_liq'] + 1)
        assert data['temp_melt'] == 0.
        assert 'temp_melt' not in mb_settings(gdir, _params(gdir))

        def run(name, **kw):
            out = run_dynamic_particle(gdir, _params(gdir, **kw),
                                       f'_test_{name}', glen_a_ref=glen_a_ref,
                                       **RUN_KWARGS)
            assert out['status'] == 'ok'
            return out

        ref = run('cref')
        # The values of the settings: the same glacier as without them
        same = run('csame', phase_shift=0., temp_melt=s['temp_melt'])
        assert_allclose(same['volume_m3'], ref['volume_m3'])
        # More snow (higher rain/snow thresholds) or less melt (higher melt
        # threshold): a larger glacier at the end of the run
        snow = run('csnow', phase_shift=1.)
        cold = run('cmelt', temp_melt=s['temp_melt'] + 1)
        assert snow['volume_m3'][-1] > ref['volume_m3'][-1]
        assert cold['volume_m3'][-1] > ref['volume_m3'][-1]
        # Only the particle's settings change
        assert gdir.settings['temp_melt'] == s['temp_melt']
        assert gdir.settings_filesuffix == ''
        assert not [f for f in os.listdir(gdir.dir) if '_test_' in f]

    def test_run_dynamic_particle_hydro(self, hef_gdir):
        gdir = hef_gdir
        glen_a_ref = cfg.PARAMS['inversion_glen_a']
        p = _params(gdir, initial_state_temp_offset=-0.5,
                    log10_glen_a_factor=0.3)
        r = run_dynamic_particle(gdir, p, '_test_mem', glen_a_ref=glen_a_ref,
                                 **RUN_KWARGS)
        h = run_dynamic_particle(gdir, p, '_test_hyd', glen_a_ref=glen_a_ref,
                                 hydro=True, ref_area_yr=1990, **RUN_KWARGS)
        assert h['status'] == 'ok'
        assert gdir.settings_filesuffix == ''
        assert not [f for f in os.listdir(gdir.dir) if '_test_' in f]
        # Same glacier as the run in memory
        assert_allclose(h['time'], r['time'])
        for v in ['volume_m3', 'area_min_h_m2', 'mass_kg']:
            assert_allclose(h[v], r[v])
        # Hydro output: NaN in the initial state period and the last year,
        # monthly sums are annual
        hy = h['hydro']
        assert np.all(np.isnan(hy['melt_on_glacier'][:10]))
        assert np.isnan(hy['melt_on_glacier'][-1])
        assert np.all(hy['melt_on_glacier'][10:-1] > 0)
        assert_allclose(hy['melt_on_glacier_monthly'][10:-1].sum(axis=1),
                        hy['melt_on_glacier'][10:-1])
        # Catchment: the glacier area of 1990 (index 20), larger where the
        # glacier is larger than in 1990 (OGGM's definition)
        area = hy['on_area'][10:-1] + hy['off_area'][10:-1]
        assert hy['off_area'][20] == 0
        assert np.all(area >= area[10] * (1 - 1e-9))

        with pytest.raises(InvalidParamsError):
            run_dynamic_particle(gdir, p, '_test_hyd', glen_a_ref=glen_a_ref,
                                 hydro=True, ref_area_yr=2010, **RUN_KWARGS)

    def test_projection(self, hef_gdir):
        # A "projection" with the historical climate as GCM data: the same
        # glacier as the historical run alone (almost: the restart of the
        # model in 1990 changes its adaptive time steps a little)
        gdir = hef_gdir
        glen_a_ref = cfg.PARAMS['inversion_glen_a']
        gcm = gdir.get_filepath('gcm_data', filesuffix='_test_gcm')
        shutil.copyfile(gdir.get_filepath('climate_historical'), gcm)
        try:
            p = _params(gdir, initial_state_temp_offset=-0.5)
            kw = dict(glen_a_ref=glen_a_ref, ref_area_yr=1985, **RUN_KWARGS)
            ref = run_dynamic_particle(gdir, p, '_test_ref', hydro=True, **kw)
            kw['end_year'] = 1990
            for hydro in [False, True]:
                r = run_dynamic_particle(gdir, p, '_test_proj', hydro=hydro,
                                         gcm_filesuffix='_test_gcm',
                                         projection_end_year=2000, **kw)
                assert r['status'] == 'ok'
                assert_allclose(r['time'], ref['time'])
                for v in ['volume_m3', 'area_min_h_m2', 'mass_kg']:
                    assert_allclose(r[v], ref[v], rtol=1e-4)
                if hydro:
                    # (the off-glacier variables are small, their relative
                    # differences larger)
                    def total(h, vs):
                        return sum(h[v] for v in vs)
                    for vs in [RUNOFF_VARIABLES, ['melt_on_glacier'],
                               ['on_area', 'off_area']]:
                        assert_allclose(total(r['hydro'], vs),
                                        total(ref['hydro'], vs), rtol=1e-3)
                    monthly = [f'{v}_monthly' for v in RUNOFF_VARIABLES]
                    assert_allclose(total(r['hydro'], monthly),
                                    total(ref['hydro'], monthly), rtol=1e-2)
            assert not [f for f in os.listdir(gdir.dir) if '_test_' in f
                        and 'gcm_data' not in f]
            with pytest.raises(InvalidParamsError):
                run_dynamic_particle(gdir, p, '_test_proj',
                                     gcm_filesuffix='_test_gcm', **kw)
        finally:
            os.remove(gcm)

    def test_particle_pool(self, hef_gdir):
        # The same runs in this process and in a pool of processes
        gdir = hef_gdir
        params = [_params(gdir, initial_state_temp_offset=x)
                  for x in [-1, 0, 1]]
        suffixes = [f'_test_pool{k}' for k in range(3)]
        kw = dict(glen_a_ref=cfg.PARAMS['inversion_glen_a'], **RUN_KWARGS)
        with ParticlePool() as pool:
            serial = pool.run(gdir, params, suffixes, **kw)
        with ParticlePool(n_workers=2) as pool:
            parallel = pool.run(gdir, params, suffixes, **kw)
        for a, b in zip(serial, parallel):
            assert b['status'] == 'ok'
            assert_allclose(a['volume_m3'], b['volume_m3'])
        assert serial[0]['volume_m3'][10] > serial[2]['volume_m3'][10]
        assert not [f for f in os.listdir(gdir.dir) if '_test_' in f]

    def test_dynamic_observations(self, hef_gdir):
        gdir = hef_gdir
        kw = dict(state_year=2000, ref_mb_period='1990-01-01_2000-01-01',
                  ref_mb=-700, ref_mb_err=500, ref_volume=0.6,
                  ref_volume_err=0.2)
        obs = dynamic_observations(gdir, **kw)
        assert obs.names == ['dmdtda', 'area', 'thickness']
        assert obs.mb_years == (1990, 2000)
        h = 0.6 / gdir.rgi_area_km2 * 1e3
        assert_allclose(obs.values, [-700, gdir.rgi_area_km2, h])
        assert_allclose(obs.errors[[0, 2]], [100, 0.2 * h])
        assert obs.errors[1] > 0.05 * gdir.rgi_area_km2
        assert list(obs.table().index) == obs.names
        # Rejection bounds, as a volume: 5 sigma of 20% -> 0 to 2 x volume
        assert_allclose(obs.volume_bounds(5), (0, 1.2))
        assert obs.volume_bounds(None) is None

        obs = dynamic_observations(gdir, volume_target='volume',
                                   volume_rel_err=None, **kw)
        assert obs.names[2] == 'volume'
        assert_allclose(obs.values[2], 0.6)
        assert_allclose(obs.errors[2], 0.5 * 0.2)
        assert_allclose(obs.volume_bounds(2), (0.4, 0.8))
        with pytest.raises(InvalidParamsError):
            dynamic_observations(gdir, volume_target='mass', **kw)

        # A choice of observations, in the given order ('mb' is 'dmdtda')
        full = dynamic_observations(gdir, **kw)
        obs = dynamic_observations(gdir, obs_names=['thickness', 'mb'], **kw)
        assert obs.names == ['thickness', 'dmdtda']
        assert_allclose(obs.values, full.values[[2, 0]])
        assert_allclose(obs.errors, full.errors[[2, 0]])
        assert_allclose(obs.volume_bounds(5), (0, 1.2))
        assert 'area_err' not in obs.settings
        # Only the data of the chosen observations are read: no IceBoost
        # table without thickness or volume
        kw_nov = {k: v for k, v in kw.items()
                  if k not in ('ref_volume', 'ref_volume_err')}
        obs = dynamic_observations(gdir, obs_names=['mb'],
                                   volume_file_path='/nonexistent.parquet',
                                   **kw_nov)
        assert obs.names == ['dmdtda']
        assert_allclose(obs.values, [-700])
        assert_allclose(obs.errors, [100])
        assert obs.volume_bounds(5) is None
        assert set(obs.settings) == {'mb_err_factor'}
        obs = dynamic_observations(gdir, obs_names='area', **kw_nov)
        assert obs.names == ['area']
        assert_allclose(obs.errors, full.errors[[1]])
        assert obs.volume_bounds(5) is None
        # Invalid choices, and an observation without a positive error
        for names in [[], ['mass'], ['thickness', 'volume']]:
            with pytest.raises(InvalidParamsError):
                dynamic_observations(gdir, obs_names=names, **kw)
        with pytest.raises(InvalidParamsError):
            dynamic_observations(gdir, obs_names=['mb'],
                                 **{**kw, 'ref_mb_err': 0})
        with pytest.raises(InvalidParamsError):
            dynamic_observations(gdir, obs_names=['mb'],
                                 **{**kw, 'mb_err_factor': np.nan})

    @pytest.mark.slow
    def test_dynamic_equifinality_adapbs(self, hef_gdir):
        gdir = hef_gdir
        kwargs = dict(state_year=2000, spinup_years=20, initial_state_years=10,
                      ref_mb_period='1990-01-01_2000-01-01',
                      ref_mb=-700, ref_mb_err=500, mb_err_factor=0.2,
                      ref_volume=0.6, ref_volume_err=0.2,
                      n_particles=30, max_iterations=2, seed=0)
        ds = dynamic_equifinality_adapbs(gdir, **kwargs)
        assert ds.attrs['calibrate_params'] == list(DYNAMIC_PARAMS)
        assert_allclose(ds.melt_f, 10 ** ds.log10_melt_f)
        assert_allclose(ds.posterior_prcp_fac,
                        10 ** ds.posterior_log10_prcp_fac)
        assert_allclose(ds.weight.sum(), 1)
        assert ds.sizes['time'] == 31
        assert ds.time[0] == 1970
        # Default: mean thickness, error 20%
        assert list(ds.obs.values) == ['dmdtda', 'area', 'thickness']
        h = 0.6 / gdir.rgi_area_km2 * 1e3
        assert_allclose(ds.ref_obs, [-700, gdir.rgi_area_km2, h])
        assert_allclose(ds.ref_obs_err[[0, 2]], [100, 0.2 * h])
        assert ds.ref_obs_err[1] > 0.05 * gdir.rgi_area_km2
        for k, p in enumerate(ds.attrs['calibrate_params']):
            assert ds[p].min() >= ds.attrs['prior_min'][k]
            assert ds[p].max() <= ds.attrs['prior_max'][k]
        assert_allclose(ds.glen_a, cfg.PARAMS['inversion_glen_a'] *
                        10 ** ds.log10_glen_a_factor)
        ok = ds.status == 'ok'
        assert ok.sum() > 20
        assert np.all(np.isfinite(ds.pred[ok]))
        assert not [f for f in os.listdir(gdir.dir) if 'adapbs' in f]

        # Hydro rerun of a few resampled particles
        idx, w = select_particles(ds, n_resample=4, seed=0)
        dh = dynamic_hydro_rerun(gdir, ds, idx, w, ref_area_yr=1990)
        assert list(dh.particle.values) == list(idx)
        assert_allclose(dh.weight.sum(), 1)
        assert np.all(dh.status == 'ok')
        assert_allclose(dh.volume_km3,
                        ds.volume_km3.sel(particle=idx).isel(time=slice(10,
                                                                        None)))
        assert_allclose(dh.melt_f, ds.melt_f.sel(particle=idx))
        m = runoff_metrics(dh, period=(1985, 2000))
        assert np.all(m.runoff > 0)
        assert np.all((m.glacier_melt_share > 0) &
                      (m.glacier_melt_share < 1))
        assert not [f for f in os.listdir(gdir.dir) if 'adapbs' in f]

        # Same with a pool of processes, fewer parameters, and the volume
        # with half the error of ref_volume_err (given as Observations)
        obs_kw = {k: kwargs.pop(k) for k in ['ref_mb_period', 'ref_mb',
                                             'ref_mb_err', 'mb_err_factor',
                                             'ref_volume', 'ref_volume_err']}
        obs = dynamic_observations(gdir, volume_target='volume',
                                   volume_rel_err=None,
                                   state_year=kwargs.pop('state_year'),
                                   **obs_kw)
        ds2 = dynamic_equifinality_adapbs(
            gdir, observations=obs,
            calibrate_params=['melt_f', 'initial_state_temp_offset'],
            n_workers=2, **kwargs)
        assert list(ds2.obs.values) == ['dmdtda', 'area', 'volume']
        assert_allclose(ds2.ref_obs[2], 0.6)
        assert_allclose(ds2.ref_obs_err[2], 0.5 * 0.2)
        assert ds2.attrs['calibrate_params'] == ['melt_f',
                                                 'initial_state_temp_offset']
        assert_allclose(ds2.glen_a, cfg.PARAMS['inversion_glen_a'])
        assert (ds2.status == 'ok').sum() > 20
        assert not [f for f in os.listdir(gdir.dir) if 'adapbs' in f]

        # The CLIMATE_PARAMS vary too (in a pool of processes), and their
        # values go to the hydro rerun
        ds3 = dynamic_equifinality_adapbs(
            gdir, observations=obs,
            calibrate_params=['melt_f', 'phase_shift', 'temp_melt'],
            prior_bounds={'temp_melt': (-1.5, 0.5)},
            prior_centre={'temp_melt': -0.5}, n_workers=2, **kwargs)
        assert ds3.attrs['calibrate_params'] == ['melt_f', 'phase_shift',
                                                 'temp_melt']
        assert ds3.temp_melt.min() >= -1.5 and ds3.temp_melt.max() <= 0.5
        assert ds3.phase_shift.min() >= -3 and ds3.phase_shift.max() <= 3
        assert ds3.temp_melt.std() > 0 and ds3.phase_shift.std() > 0
        assert (ds3.status == 'ok').sum() > 20
        idx, w = select_particles(ds3, n_resample=3, seed=0)
        dh3 = dynamic_hydro_rerun(gdir, ds3, idx, w, ref_area_yr=1990)
        assert np.all(dh3.status == 'ok')
        assert_allclose(dh3.temp_melt, ds3.temp_melt.sel(particle=idx))
        assert_allclose(dh3.phase_shift, ds3.phase_shift.sel(particle=idx))
        assert_allclose(dh3.volume_km3,
                        ds3.volume_km3.sel(particle=idx).isel(
                            time=slice(10, None)))
        assert not [f for f in os.listdir(gdir.dir) if 'adapbs' in f]

        kwargs.update(obs_kw, state_year=2000)
        # Only the MB: no early rejection (no volume observation)
        ds4 = dynamic_equifinality_adapbs(
            gdir, obs_names=['mb'], calibrate_params=['melt_f', 'prcp_fac'],
            **kwargs)
        assert list(ds4.obs.values) == ['dmdtda']
        assert_allclose(ds4.ref_obs, [-700])
        assert ds4.pred.shape[-1] == 1
        assert np.isnan(ds4.attrs['reject_sigma'])
        assert not (ds4.status == 'rejected').any()
        assert (ds4.status == 'ok').sum() > 20
        assert_allclose(ds4.weight.sum(), 1)

        with pytest.raises(InvalidParamsError):
            dynamic_equifinality_adapbs(gdir,
                                        **{**kwargs, 'initial_state_years': 0})
        with pytest.raises(InvalidParamsError):
            dynamic_equifinality_adapbs(gdir, volume_target='mass', **kwargs)
        with pytest.raises(InvalidParamsError):
            # The climate ends in 2002
            dynamic_equifinality_adapbs(gdir, **{**kwargs, 'state_year': 2004})
        with pytest.raises(InvalidParamsError):
            # Observations and their arguments
            dynamic_equifinality_adapbs(gdir, observations=obs, **kwargs)
