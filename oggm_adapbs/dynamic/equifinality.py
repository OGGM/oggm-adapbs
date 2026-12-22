"""Step 3: the plausible parameter sets of a glacier, with AdaPBS.

This puts the other modules together:

- the prior of the parameters (:py:func:`dynamic_prior`);
- the observations
  (:py:func:`oggm_adapbs.dynamic.observations.dynamic_observations`);
- the forward model of AdaPBS: for a batch of parameter sets, run the model
  (:py:func:`oggm_adapbs.dynamic.run.run_dynamic_particle`, in parallel) and
  compute the model's value of each observation
  (:py:func:`oggm_adapbs.dynamic.observations.model_counterparts`);
- AdaPBS itself (:py:func:`oggm_adapbs.adapbs.run_adapbs`), which weights the
  parameter sets by how well they match the observations.

This is :py:func:`dynamic_equifinality_adapbs`. Its output keeps all the runs
and their weights. Then :py:func:`select_particles` chooses the plausible
runs, and :py:func:`dynamic_hydro_rerun` runs them again with OGGM's
hydrological output.

Please cite the AdaPBS and MuSA papers (see :py:mod:`oggm_adapbs.adapbs`).
"""
import ast
import logging
import time

import numpy as np
import xarray as xr

from oggm import cfg, entity_task
from oggm.exceptions import InvalidParamsError
from oggm.core.massbalance import calving_mb

from oggm_adapbs.adapbs import run_adapbs, glogit
from oggm_adapbs.massbalance import MB_PARAMS, mb_prior
from oggm_adapbs.dynamic.run import (LOG_MB_PARAMS, DYNAMIC_PARAMS,
                                     ALL_DYNAMIC_PARAMS, HYDRO_VARIABLES,
                                     RUNOFF_VARIABLES, MIN_ICE_THICK_FOR_AREA,
                                     ParticlePool, check_climate_period,
                                     historical_climate_end_year,
                                     period_years)
from oggm_adapbs.dynamic.observations import dynamic_observations

log = logging.getLogger(__name__)


def dynamic_prior(gdir, calibrate_params=DYNAMIC_PARAMS, *,
                  prior_centre=None,
                  prior_bounds=None,
                  temp_bias_file_path=None,
                  prcp_fac_range=2.,
                  temp_bias_range=3.,
                  glen_a_range=1.,
                  initial_state_temp_range=2.,
                  phase_shift_range=3.,
                  temp_melt_range=1.):
    """The default prior of :py:func:`dynamic_equifinality_adapbs`.

    The MB parameters as in :py:func:`oggm_adapbs.massbalance.mb_prior`
    (log10_melt_f and log10_prcp_fac: the log10 of its centres and bounds),
    and:

    - log10_glen_a_factor: centre 0 (OGGM's default
      ``cfg.PARAMS['inversion_glen_a']``, not the regionally calibrated value
      of the glacier settings), bounds +- glen_a_range (default: A / 10 to
      A * 10)
    - initial_state_temp_offset: centre 0, bounds +-
      initial_state_temp_range (K)
    - only if they vary or are in ``prior_centre`` (otherwise the particles
      keep the values of the settings): phase_shift, centre 0, bounds +-
      phase_shift_range (K); temp_melt, centre the one of the settings,
      bounds +- temp_melt_range (C)

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory
    calibrate_params : list of str
        the parameters which vary (any of ``ALL_DYNAMIC_PARAMS``, but not
        e.g. melt_f and log10_melt_f together)
    prior_centre : dict, optional
        override the centre of some parameters (in log10 for the log10
        parameters)
    prior_bounds : dict, optional
        override the bounds of some parameters (in log10 for the log10
        parameters)
    temp_bias_file_path : str, optional
        temperature bias file, for the centre of the temp_bias prior
    prcp_fac_range, temp_bias_range : float
        see :py:func:`oggm_adapbs.massbalance.mb_prior`
    glen_a_range : float
        range of the log10_glen_a_factor bounds around the centre
    initial_state_temp_range : float
        range of the initial_state_temp_offset bounds around the centre (K)
    phase_shift_range : float
        range of the phase_shift bounds around the centre (K)
    temp_melt_range : float
        range of the temp_melt bounds around the centre (C)

    Returns
    -------
    a dict as :py:func:`oggm_adapbs.massbalance.mb_prior`, plus
    ``glen_a_ref`` (the A of log10_glen_a_factor = 0). ``centre`` has one
    form of melt_f and prcp_fac: the linear one if it varies, else the
    log10 one.
    """
    calibrate_params = list(calibrate_params)
    for p in calibrate_params:
        if p not in ALL_DYNAMIC_PARAMS:
            raise InvalidParamsError(f'Unknown parameter: {p}. Use one of '
                                     f'{ALL_DYNAMIC_PARAMS}.')
    for lp, p in LOG_MB_PARAMS.items():
        if lp in calibrate_params and p in calibrate_params:
            raise InvalidParamsError(f'{p} and {lp} cannot both vary.')
    prior_centre = dict(prior_centre or {})
    prior_bounds = dict(prior_bounds or {})

    mb = mb_prior(gdir, MB_PARAMS,
                  prior_centre={k: v for k, v in prior_centre.items()
                                if k in MB_PARAMS},
                  prior_bounds={k: v for k, v in prior_bounds.items()
                                if k in MB_PARAMS},
                  temp_bias_file_path=temp_bias_file_path,
                  prcp_fac_range=prcp_fac_range,
                  temp_bias_range=temp_bias_range)
    centre = dict(mb['centre'])
    bounds = {p: (mb['x_min'][k], mb['x_max'][k])
              for k, p in enumerate(MB_PARAMS)}
    for lp, p in LOG_MB_PARAMS.items():
        centre[lp] = float(np.log10(centre[p]))
        bounds[lp] = tuple(float(b) for b in np.log10(bounds[p]))

    centre['log10_glen_a_factor'] = 0.
    centre['initial_state_temp_offset'] = 0.
    for k, v in prior_centre.items():
        if k not in MB_PARAMS:
            centre[k] = float(v)
    bounds['log10_glen_a_factor'] = (centre['log10_glen_a_factor'] -
                                     glen_a_range,
                                     centre['log10_glen_a_factor'] +
                                     glen_a_range)
    c = centre['initial_state_temp_offset']
    bounds['initial_state_temp_offset'] = (c - initial_state_temp_range,
                                           c + initial_state_temp_range)
    # The CLIMATE_PARAMS: only if they vary or are given, so that the
    # particles keep the values of the settings otherwise
    climate_defaults = {'phase_shift': (0., phase_shift_range),
                        'temp_melt': (float(gdir.settings['temp_melt']),
                                      temp_melt_range)}
    for p, (c, r) in climate_defaults.items():
        if p in calibrate_params or p in prior_centre:
            centre.setdefault(p, c)
            bounds[p] = (centre[p] - r, centre[p] + r)
    for k, v in prior_bounds.items():
        if k not in MB_PARAMS:
            bounds[k] = v
    # One form of melt_f and prcp_fac for the particles
    for lp, p in LOG_MB_PARAMS.items():
        drop = lp if p in calibrate_params else p
        centre.pop(drop)
        bounds.pop(drop)

    x_min = np.array([bounds[p][0] for p in calibrate_params], dtype=float)
    x_max = np.array([bounds[p][1] for p in calibrate_params], dtype=float)
    x_c = np.array([centre[p] for p in calibrate_params], dtype=float)
    if np.any(x_c <= x_min) or np.any(x_c >= x_max):
        raise InvalidParamsError(f'Prior centre {x_c} not within the bounds '
                                 f'{x_min}, {x_max}.')
    return dict(params=calibrate_params, centre=centre,
                x_centre=x_c, x_min=x_min, x_max=x_max,
                glen_a_ref=float(cfg.PARAMS['inversion_glen_a']))


@entity_task(log)
def dynamic_equifinality_adapbs(gdir, *,
                                observations=None,
                                settings_filesuffix='',
                                state_year=None,
                                spinup_years=30,
                                initial_state_years=20,
                                reject_sigma=5.,
                                calibrate_params=DYNAMIC_PARAMS,
                                prior_centre=None,
                                prior_bounds=None,
                                prior_sd=1.,
                                temp_bias_file_path=None,
                                n_particles=200,
                                max_iterations=10,
                                neff_threshold=0.3,
                                seed=None,
                                n_workers=None,
                                **observations_kwargs):
    """The plausible parameter sets of one glacier, with AdaPBS (experimental).

    The MB parameters, Glen A and the initial state of the dynamic spinup
    vary together, and AdaPBS weights each parameter set by how well its
    glacier matches the observations (see :py:mod:`oggm_adapbs.dynamic` for
    the purpose and :py:mod:`oggm_adapbs.dynamic.run` for the model): by
    default the geodetic MB, the area (``area_min_h``, ice thicker than 2 m)
    and the mean thickness (volume / total area) at ``state_year``; any of
    them with ``obs_names`` (see
    :py:func:`oggm_adapbs.dynamic.observations.dynamic_observations`). Nothing
    is written to the glacier directory (the particles' files are deleted).

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory (with inversion and model flowlines, e.g. a
        preprocessed level 3 directory)
    observations : Observations, optional
        the observations
        (:py:class:`oggm_adapbs.dynamic.observations.Observations`).
        Default: made by
        :py:func:`oggm_adapbs.dynamic.observations.dynamic_observations`
        with ``observations_kwargs``
    settings_filesuffix : str
        the settings (and inversion flowlines) to start from
    state_year : int, optional
        the year of the area and volume observations, and of the inversion.
        Default: RGI date + 1 (or the one of ``observations``)
    spinup_years : int
        length of the historical run before state_year
    initial_state_years : int
        length of the initial state period (constant climate) before the
        historical run. 0: none, the historical run starts from the inverted
        glacier (then initial_state_temp_offset cannot vary)
    reject_sigma : float or None
        reject particles whose inverted volume (or volume / ref_area) is
        further than reject_sigma errors from the target, before the
        dynamical runs (they get a zero weight). None, or no volume or
        thickness observation: no rejection
    calibrate_params : list of str
        the parameters which vary (any of ``ALL_DYNAMIC_PARAMS``). The others
        stay at their prior centre
    prior_centre, prior_bounds : dict, optional
        see :py:func:`dynamic_prior`
    prior_sd : float or dict
        prior standard deviation in normal space
    temp_bias_file_path : str, optional
        temperature bias file, for the centre of the temp_bias prior
    n_particles : int
        particles per AdaPBS iteration
    max_iterations : int
        maximum number of AdaPBS iterations
    neff_threshold : float
        AdaPBS adapts while Neff / n_particles is below this
    seed : int, optional
        random seed
    n_workers : int, optional
        run the particles in a pool of this many processes. Default (None or
        1): in this process (use that when OGGM's multiprocessing runs
        several glaciers in parallel)
    **observations_kwargs
        the arguments of
        :py:func:`oggm_adapbs.dynamic.observations.dynamic_observations`
        (e.g. ``mb_err_factor``, ``volume_rel_err``), if ``observations``
        is not given

    Returns
    -------
    an xarray Dataset with all the particles (dimension ``particle``):
    parameter values, Glen A, posterior ``weight``, predictions (``pred``),
    inverted volume, volume at the start of the historical run, volume, area
    and mass time series (dimension ``time``, starting
    ``initial_state_years`` before the historical run), status and run time;
    equally weighted resampled particles (``posterior_*``); per iteration
    diagnostics; prior and observations in the attributes.
    """
    # Checks
    if calving_mb(gdir) != 0:
        raise NotImplementedError('Calving glaciers are not implemented.')
    calibrate_params = list(calibrate_params)
    if (initial_state_years == 0 and
            'initial_state_temp_offset' in calibrate_params):
        raise InvalidParamsError('initial_state_temp_offset cannot vary '
                                 'without an initial state period.')

    # Observations
    if observations is None:
        observations = dynamic_observations(
            gdir, state_year=state_year,
            settings_filesuffix=settings_filesuffix, **observations_kwargs)
    elif observations_kwargs:
        raise InvalidParamsError('Give either observations or their '
                                 f'arguments, not both: {observations_kwargs}')
    elif state_year is not None and state_year != observations.state_year:
        raise InvalidParamsError('state_year differs from the one of the '
                                 'observations.')
    obs = observations
    state_year = obs.state_year

    # Prior
    prior = dynamic_prior(gdir, calibrate_params, prior_centre=prior_centre,
                          prior_bounds=prior_bounds,
                          temp_bias_file_path=temp_bias_file_path)
    x_c, x_min, x_max = prior['x_centre'], prior['x_min'], prior['x_max']
    if isinstance(prior_sd, dict):
        prior_sd = np.array([prior_sd[p] for p in calibrate_params],
                            dtype=float)

    # The model runs: from state_year - spinup_years to the end of the MB
    # period (or state_year)
    y0, y1 = obs.mb_years
    run_kwargs = dict(state_year=state_year, spinup_years=spinup_years,
                      initial_state_years=initial_state_years,
                      end_year=max(state_year, y1), mb_years=(y0, y1),
                      glen_a_ref=prior['glen_a_ref'],
                      settings_filesuffix=settings_filesuffix)
    check_climate_period(gdir, state_year - spinup_years,
                         run_kwargs['end_year'], settings_filesuffix)
    volume_bounds = obs.volume_bounds(reject_sigma)

    # The forward model of AdaPBS: run the model for each parameter set,
    # then compute the model's value of each observation
    def forward(theta, iteration):
        t0 = time.time()
        params = [{**prior['centre'], **dict(zip(calibrate_params, th))}
                  for th in theta]
        suffixes = [f'_adapbs_dyn_it{iteration}_p{k}'
                    for k in range(len(theta))]
        outs = pool.run(gdir, params, suffixes, volume_bounds=volume_bounds,
                        **run_kwargs)
        pred = np.array([obs.predict(o, gdir.rgi_area_m2) for o in outs])
        status = np.array([o['status'] for o in outs], dtype=object)
        # No glacier at state_year: no prediction (NaN), i.e. no weight
        status[(status == 'ok') & np.isnan(pred).all(axis=1)] = 'disappeared'
        n_rej = int((status == 'rejected').sum())
        n_dis = int((status == 'disappeared').sum())
        n_err = int((~np.isin(status, ['ok', 'rejected', 'disappeared'])
                     ).sum())
        log.info(f'{gdir.rgi_id} AdaPBS iteration {iteration + 1}: '
                 f'{len(theta)} runs in {time.time() - t0:.0f} s, '
                 f'{n_rej} rejected, {n_dis} disappeared, {n_err} failed')
        return pred, _run_extras(outs, status)

    with ParticlePool(n_workers) as pool:
        res = run_adapbs(forward, obs.values, obs.errors, x_min, x_max,
                         prior_mean=glogit(x_c, x_min, x_max),
                         prior_sd=prior_sd, n_particles=n_particles,
                         max_iterations=max_iterations,
                         neff_threshold=neff_threshold,
                         rng=np.random.default_rng(seed))

    ds = _adapbs_dataset(res, obs, prior, calibrate_params, run_kwargs)
    prior_sd = np.broadcast_to(prior_sd, x_c.shape).astype(float)
    ds.attrs.update(rgi_id=gdir.rgi_id,
                    prior_sd=prior_sd,
                    reject_sigma=np.nan if volume_bounds is None
                    else reject_sigma,
                    n_particles=n_particles, max_iterations=max_iterations,
                    neff_threshold=neff_threshold)
    return ds


def _run_extras(outs, status):
    """What AdaPBS keeps of each run, besides the predictions."""
    return {'volume_inversion_km3': np.array([o['volume_inversion_km3']
                                              for o in outs]),
            'volume_initial_state_km3': np.array(
                [o['volume_initial_state_km3'] for o in outs]),
            'volume_km3': np.array([o['volume_m3']
                                    for o in outs]) * 1e-9,
            'area_km2': np.array([o['area_min_h_m2']
                                  for o in outs]) * 1e-6,
            'mass_kg': np.array([o['mass_kg'] for o in outs]),
            'status': status.astype(str),
            'run_time': np.array([o['run_time'] for o in outs])}


def _adapbs_dataset(res, obs, prior, calibrate_params, run_kwargs):
    """The output of :py:func:`dynamic_equifinality_adapbs` as a Dataset."""
    ex = res['extras']
    ys = run_kwargs['state_year'] - run_kwargs['spinup_years']
    ds = xr.Dataset(coords={'particle': np.arange(len(res['weights'])),
                            'resampled': np.arange(
                                len(res['posterior_theta'])),
                            'obs': obs.names,
                            'time': np.arange(
                                ys - run_kwargs['initial_state_years'],
                                run_kwargs['end_year'] + 1)})
    for k, p in enumerate(calibrate_params):
        ds[p] = ('particle', res['theta'][:, k])
        ds[f'posterior_{p}'] = ('resampled', res['posterior_theta'][:, k])
    for lp, p in LOG_MB_PARAMS.items():
        if lp in calibrate_params:
            # The values themselves, for convenience
            ds[p] = 10 ** ds[lp]
            ds[f'posterior_{p}'] = 10 ** ds[f'posterior_{lp}']
            ds[p].attrs['description'] = f'10 ** {lp}'
    lgf = (ds['log10_glen_a_factor'].values
           if 'log10_glen_a_factor' in calibrate_params
           else prior['centre']['log10_glen_a_factor'])
    ds['glen_a'] = ('particle', np.broadcast_to(
        prior['glen_a_ref'] * 10 ** np.asarray(lgf), ds.particle.shape))
    ds['weight'] = ('particle', res['weights'])
    ds['iteration'] = ('particle', res['iteration'])
    ds['pred'] = (('particle', 'obs'), res['pred'])
    ds['ref_obs'] = ('obs', obs.values)
    ds['ref_obs_err'] = ('obs', obs.errors)
    ds['volume_inversion_km3'] = ('particle', ex['volume_inversion_km3'])
    ds['volume_initial_state_km3'] = ('particle',
                                      ex['volume_initial_state_km3'])
    ds['volume_km3'] = (('particle', 'time'), ex['volume_km3'])
    ds['area_km2'] = (('particle', 'time'), ex['area_km2'])
    ds['mass_kg'] = (('particle', 'time'), ex['mass_kg'])
    ds['mass_kg'].attrs['description'] = ('glacier mass: the annual specific '
                                          'MB (per RGI area) is its '
                                          'difference / gdir.rgi_area_m2')
    ds['status'] = ('particle', ex['status'])
    ds['run_time'] = ('particle', ex['run_time'])
    ds['area_km2'].attrs['description'] = (f'area of the ice thicker than '
                                           f'{MIN_ICE_THICK_FOR_AREA} m')
    ds['pred'].attrs['units'] = ('dmdtda: kg m-2 yr-1, area: km2, '
                                 'volume: km3, thickness: m')
    diag = res['diagnostics'].set_index('iteration')
    for c in diag.columns:
        ds[f'adapbs_{c}'] = ('adapbs_iteration', diag[c].values)
    ds = ds.assign_coords(adapbs_iteration=diag.index.values)
    ds.attrs.update(calibrate_params=calibrate_params,
                    prior_centre=prior['x_centre'],
                    prior_min=prior['x_min'], prior_max=prior['x_max'],
                    fixed_params=str({p: v for p, v
                                      in prior['centre'].items()
                                      if p not in calibrate_params}),
                    glen_a_ref=prior['glen_a_ref'],
                    state_year=run_kwargs['state_year'],
                    spinup_years=run_kwargs['spinup_years'],
                    initial_state_years=run_kwargs['initial_state_years'],
                    end_year=run_kwargs['end_year'],
                    ref_mb_period=obs.mb_period,
                    settings_filesuffix=run_kwargs['settings_filesuffix'],
                    **obs.settings,
                    log_evidence=res['log_evidence'])
    return ds


def save_netcdf(ds, path, float64_vars=('weight',)):
    """Save a Dataset of this module, compressed as OGGM's compiled outputs.

    The floating point variables are saved as float32 with zlib compression
    (level 5), except ``float64_vars`` (the weights: some are tiny, and their
    sums matter). The hydro reruns are several times smaller this way.

    Parameters
    ----------
    ds : xarray.Dataset
        e.g. the output of :py:func:`dynamic_equifinality_adapbs` or
        :py:func:`dynamic_hydro_rerun`
    path : str
        the netCDF file to write
    float64_vars : list of str
        variables kept in float64 (compressed as well)
    """
    enc = {}
    for v in ds.data_vars:
        if not np.issubdtype(ds[v].dtype, np.floating):
            continue
        enc[v] = {'zlib': True, 'complevel': 5}
        if v not in float64_vars:
            enc[v]['dtype'] = 'float32'
    ds.to_netcdf(path, encoding=enc)


def select_particles(ds, weight_fraction=0.999, n_resample=None, seed=None):
    """Choose the particles to rerun (e.g. with hydrological output).

    AdaPBS keeps all its runs, most of them with a negligible weight. Two
    ways to choose the plausible ones:

    - by default, the particles which hold ``weight_fraction`` of the total
      weight (the largest weights first). They keep their weights
      (renormalised): no information is lost, but the weights are unequal;
    - with ``n_resample``: draw this many particles at random with the
      posterior weights. A particle drawn several times is rerun once; its
      weight is the number of draws / n_resample. Equally weighted samples
      are convenient for GLUE-style analyses, and this is cheaper, but adds
      sampling noise.

    Parameters
    ----------
    ds : xarray.Dataset
        output of :py:func:`dynamic_equifinality_adapbs`
    weight_fraction : float
        fraction of the total weight to keep (default selection)
    n_resample : int, optional
        number of draws (the second selection)
    seed : int, optional
        random seed of the draws

    Returns
    -------
    (indices, weights): the particle indices (into ``ds.particle``) and
    their weights (sum 1)
    """
    w = np.nan_to_num(ds['weight'].values)
    if n_resample is not None:
        rng = np.random.default_rng(seed)
        draws = rng.choice(len(w), n_resample, p=w / w.sum())
        idx, counts = np.unique(draws, return_counts=True)
        return idx, counts / n_resample
    order = np.argsort(-w)
    n = int(np.searchsorted(np.cumsum(w[order]) / w.sum(), weight_fraction))
    idx = np.sort(order[:min(n + 1, len(w))])
    return idx, w[idx] / w[idx].sum()


def particle_params(ds, particles):
    """The parameter sets of some particles of an AdaPBS run, to run them
    again (a list of dicts: the parameters which varied, and the fixed
    ones)."""
    calibrate_params = list(np.atleast_1d(ds.attrs['calibrate_params']))
    fixed = ast.literal_eval(ds.attrs['fixed_params'])
    return [{**fixed, **{p: float(ds[p].values[i]) for p in calibrate_params}}
            for i in particles]


def run_settings(ds):
    """The settings of the runs of an AdaPBS run (the arguments of
    :py:func:`oggm_adapbs.dynamic.run.run_dynamic_particle`), to run its
    particles again in the same way."""
    a = ds.attrs
    y0, y1 = period_years(a['ref_mb_period'])
    state_year = int(a['state_year'])
    # end_year: not in the files made before 2026-11-23
    return dict(state_year=state_year,
                spinup_years=int(a['spinup_years']),
                initial_state_years=int(a['initial_state_years']),
                end_year=int(a.get('end_year', max(state_year, y1))),
                mb_years=(y0, y1),
                glen_a_ref=float(a['glen_a_ref']),
                settings_filesuffix=a.get('settings_filesuffix', ''))


def dynamic_hydro_rerun(gdir, ds, particles=None, weights=None, *,
                        ref_area_yr=2000,
                        end_year=None,
                        gcm_filesuffix=None,
                        projection_end_year=2101,
                        n_workers=None):
    """Rerun particles of :py:func:`dynamic_equifinality_adapbs` with
    OGGM's hydrological output (monthly), and optionally a projection.

    The AdaPBS runs keep no hydrological output: computing it for every run
    would cost about 2.5 times more, mostly for runs with a negligible weight.
    Instead, we rerun the plausible particles (see :py:func:`select_particles`)
    with :py:func:`oggm_adapbs.dynamic.run.run_dynamic_particle` and
    ``hydro=True``. The glaciers are the same as in the AdaPBS run.

    By default the runs end where the AdaPBS runs ended (the end of the MB
    period, or the state year). With ``end_year``, the historical run goes on
    until this year, beyond the observations (e.g. 2026 for the runoff until
    2025). With ``gcm_filesuffix``, the historical run goes on until the end of
    the historical climate data (e.g. 2026 with ERA5 until 2025), then the
    projection runs with the GCM climate until ``projection_end_year``.

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory of the AdaPBS run (same settings)
    ds : xarray.Dataset
        output of :py:func:`dynamic_equifinality_adapbs`
    particles : array of int, optional
        indices of the particles to rerun. Default: see
        :py:func:`select_particles`
    weights : array of float, optional
        their weights (default: their AdaPBS weights, renormalised)
    ref_area_yr : int
        the year of the glacier area which defines the catchment of the
        runoff (default 2000, see
        :py:func:`oggm_adapbs.dynamic.run.run_dynamic_particle`)
    end_year : int, optional
        the end of the historical run (January 1: 2026 for the runoff until
        2025, the last year being NaN). Not earlier than the end of the
        AdaPBS runs, and not with gcm_filesuffix. Default: the end of the
        AdaPBS runs
    gcm_filesuffix : str, optional
        the projection climate (see
        :py:func:`oggm_adapbs.dynamic.run.process_era5_corrected_gcm`)
    projection_end_year : int
        with gcm_filesuffix: the end of the projection (January 1, default
        2101: the year 2100 is the last with hydrological output)
    n_workers : int, optional
        number of processes (as in :py:func:`dynamic_equifinality_adapbs`)

    Returns
    -------
    an xarray Dataset with dimensions ``particle`` (the indices of ``ds``),
    ``time`` (calendar years of the historical run, and of the projection)
    and ``month`` (calendar months): the parameters, ``weight``, annual ``volume_km3`` and
    ``area_km2``, the ``HYDRO_VARIABLES`` (annual and ``_monthly``), the
    ``runoff`` (annual and monthly, kg) and the ``status`` of the runs.
    """
    if particles is None:
        particles, weights = select_particles(ds)
    particles = np.asarray(particles)
    if weights is None:
        weights = np.nan_to_num(ds['weight'].values[particles])
        weights = weights / weights.sum()
    if ds.attrs['rgi_id'] != gdir.rgi_id:
        raise InvalidParamsError(f'ds is for {ds.attrs["rgi_id"]}, not '
                                 f'{gdir.rgi_id}.')

    run_kwargs = run_settings(ds)
    if end_year is not None:
        if gcm_filesuffix is not None:
            raise InvalidParamsError('Give end_year or gcm_filesuffix, not '
                                     'both: with a GCM, the historical run '
                                     'ends with the historical climate data.')
        if end_year < run_kwargs['end_year']:
            raise InvalidParamsError(f'end_year ({end_year}) is before the end '
                                     f'of the AdaPBS runs '
                                     f'({run_kwargs["end_year"]}).')
        check_climate_period(gdir, run_kwargs['state_year']
                             - run_kwargs['spinup_years'], end_year,
                             run_kwargs['settings_filesuffix'])
        run_kwargs['end_year'] = end_year
    if gcm_filesuffix is not None:
        run_kwargs['end_year'] = historical_climate_end_year(
            gdir, run_kwargs['settings_filesuffix'])
        check_climate_period(gdir, run_kwargs['end_year'],
                             projection_end_year,
                             run_kwargs['settings_filesuffix'],
                             filename='gcm_data',
                             input_filesuffix=gcm_filesuffix)
        run_kwargs.update(gcm_filesuffix=gcm_filesuffix,
                          projection_end_year=projection_end_year)
    t0 = time.time()
    with ParticlePool(n_workers) as pool:
        outs = pool.run(gdir, particle_params(ds, particles),
                        [f'_adapbs_hydro_p{i}' for i in particles],
                        hydro=True, ref_area_yr=ref_area_yr, **run_kwargs)
    status = np.array([o['status'] for o in outs])
    log.info(f'{gdir.rgi_id} hydro rerun: {len(outs)} runs in '
             f'{time.time() - t0:.0f} s, {int((status != "ok").sum())} '
             f'failed')

    # The historical run only (without the initial state period)
    hist = slice(run_kwargs['initial_state_years'], None)
    out = xr.Dataset(coords={'particle': particles,
                             'time': outs[0]['time'][hist],
                             'month': np.arange(1, 13)})
    for p in ALL_DYNAMIC_PARAMS:
        if p in ds:
            out[p] = ('particle', ds[p].values[particles])
    out['weight'] = ('particle', np.asarray(weights, dtype=float))
    out['volume_km3'] = (('particle', 'time'),
                         np.array([o['volume_m3'][hist] for o in outs]) * 1e-9)
    out['area_km2'] = (('particle', 'time'),
                       np.array([o['area_min_h_m2'][hist] for o in outs])
                       * 1e-6)
    for v in outs[0]['hydro']:
        dims = (('particle', 'time', 'month') if v.endswith('_monthly')
                else ('particle', 'time'))
        out[v] = (dims, np.array([o['hydro'][v][hist] for o in outs]))
    out['runoff'] = sum(out[v] for v in RUNOFF_VARIABLES)
    out['runoff_monthly'] = sum(out[f'{v}_monthly'] for v in RUNOFF_VARIABLES)
    for v in ['runoff', 'runoff_monthly'] + [
            v for v in out.data_vars if v.split('_monthly')[0] in
            HYDRO_VARIABLES and 'area' not in v]:
        out[v].attrs['units'] = ('kg month-1' if v.endswith('_monthly')
                                 else 'kg yr-1')
    out['runoff'].attrs['description'] = (
        'melt and liquid precipitation on and off the glacier, over the '
        f'glacier area of {ref_area_yr} (larger in years when the glacier '
        'is larger; the last year is NaN)')
    out['status'] = ('particle', status.astype(str))
    out.attrs.update(rgi_id=gdir.rgi_id, ref_area_yr=ref_area_yr,
                     end_year=run_kwargs['end_year'],
                     calibrate_params=list(np.atleast_1d(
                         ds.attrs['calibrate_params'])),
                     **{k: ds.attrs[k] for k in ['state_year', 'spinup_years',
                                                 'initial_state_years',
                                                 'ref_mb_period']})
    if gcm_filesuffix is not None:
        out.attrs.update(gcm_filesuffix=gcm_filesuffix,
                         historical_end_year=run_kwargs['end_year'],
                         projection_end_year=projection_end_year)
    return out
