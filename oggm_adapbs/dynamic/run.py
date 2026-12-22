"""Step 1: run the model for one parameter set (a "particle").

This module knows nothing about observations or AdaPBS: it runs OGGM for a
given set of parameters and returns what the glacier did. The comparison with
observations is in :py:mod:`oggm_adapbs.dynamic.observations`, and AdaPBS in
:py:mod:`oggm_adapbs.dynamic.equifinality`.

One run (:py:func:`run_dynamic_particle`) does OGGM's usual three steps, with
the particle's parameters:

1. it inverts the ice thickness at the RGI date, with the particle's MB
   parameters (for the shape of the MB profile) and its own Glen A (no
   sliding);
2. it makes a glacier state for the start of the historical run (the
   "initial state period"): the inverted glacier runs for
   ``initial_state_years`` in a constant climate (the mean climate of the
   spinup period) with its temperature bias plus an offset
   (``initial_state_temp_offset``), as in OGGM's dynamic spinup (where this
   temperature bias is found by minimisation instead). The offset makes the
   starting glacier larger or smaller. This is not a reconstruction of the
   past glacier, which present geometry and past climate cannot determine
   (Eis et al., 2019, https://doi.org/10.5194/tc-13-3317-2019; Eis et al.,
   2021, https://doi.org/10.3389/feart.2021.595755): it stands for our
   ignorance of the past state;
3. it runs with the historical climate from ``state_year - spinup_years`` to
   ``end_year``, in memory (fast), or with OGGM's hydrological output
   (``hydro=True``, about 2.5 times slower).

The parameters (``DYNAMIC_PARAMS``): log10_melt_f and log10_prcp_fac
(multiplicative factors vary in log10 space; melt_f and prcp_fac themselves
are possible too), temp_bias, log10_glen_a_factor (A = ``glen_a_ref`` * 10 **
log10_glen_a_factor, used for the inversion and the dynamics) and
initial_state_temp_offset (K, added to temp_bias during the initial state
period only).

Two optional parameters of the MB model (``CLIMATE_PARAMS``, not varied by
default): ``phase_shift`` (K, added to both rain/snow
thresholds ``temp_all_solid`` and ``temp_all_liq`` of the settings) and
``temp_melt`` (C, the temperature above which melt occurs). Like the other
MB parameters, they are written to the particle's own settings file, so
they apply to its inversion, initial state period, historical run and
projection only. A particle without them keeps the values of the settings.

:py:class:`ParticlePool` runs many particles in parallel.
"""
import copy
import glob
import logging
import multiprocessing as mp
import os
import time
import warnings
from functools import partial

import numpy as np
import xarray as xr
import yaml

from oggm import cfg
from oggm.exceptions import InvalidParamsError
from oggm.core.massbalance import (MonthlyTIModel, ConstantMassBalance,
                                   MultipleFlowlineMassBalance,
                                   apparent_mb_from_any_mb)
from oggm.core.inversion import (prepare_for_inversion,
                                 mass_conservation_inversion,
                                 filter_inversion_output)
from oggm.core.flowline import (init_present_time_glacier,
                                decide_evolution_model, run_with_hydro,
                                run_from_climate_data)

from oggm_adapbs.massbalance import MB_PARAMS

# The parameters which vary. melt_f and prcp_fac are multiplicative factors,
# as Glen's A: by default they vary in log10 space (log10_melt_f,
# log10_prcp_fac), so that e.g. half and twice a value are equally far from it
LOG_MB_PARAMS = {'log10_melt_f': 'melt_f', 'log10_prcp_fac': 'prcp_fac'}
DYNAMIC_PARAMS = ('log10_melt_f', 'log10_prcp_fac', 'temp_bias',
                  'log10_glen_a_factor', 'initial_state_temp_offset')
# Optional parameters of the MB model (see mb_settings): the shift of the
# rain/snow thresholds (K) and the melt threshold temperature (C)
CLIMATE_PARAMS = ('phase_shift', 'temp_melt')
# Also possible: melt_f and prcp_fac themselves instead of their log10, and
# the CLIMATE_PARAMS
ALL_DYNAMIC_PARAMS = DYNAMIC_PARAMS + ('melt_f', 'prcp_fac') + CLIMATE_PARAMS

# What OGGM stores for each year of a run (OGGM's names and units), and the
# thickness threshold of the area (``area_min_h_m2``)
DIAGNOSTIC_VARIABLES = ['volume', 'area', 'area_min_h', 'mass']
SERIES_VARIABLES = ['volume_m3', 'area_m2', 'area_min_h_m2', 'mass_kg']
MIN_ICE_THICK_FOR_AREA = 2.

# OGGM's hydrological output (run_with_hydro), with hydro=True: the glacier
# and off-glacier areas of the catchment (m2), and the water fluxes in kg per
# year (or per month). Runoff is the sum of RUNOFF_VARIABLES.
HYDRO_VARIABLES = ['on_area', 'off_area',
                   'melt_on_glacier', 'melt_off_glacier',
                   'liq_prcp_on_glacier', 'liq_prcp_off_glacier',
                   'snowfall_on_glacier', 'snowfall_off_glacier']
RUNOFF_VARIABLES = ['melt_on_glacier', 'melt_off_glacier',
                    'liq_prcp_on_glacier', 'liq_prcp_off_glacier']


def mb_param_values(params):
    """melt_f, prcp_fac and temp_bias of a particle (from their log10 if
    the particle has them)."""
    out = {}
    for p in MB_PARAMS:
        lp = f'log10_{p}'
        out[p] = float(10 ** params[lp]) if lp in params else float(params[p])
    return out


def mb_settings(gdir, params, settings_filesuffix=''):
    """The settings of the MB model which a particle writes to its own
    settings file: melt_f, prcp_fac and temp_bias, and the
    ``CLIMATE_PARAMS`` if the particle has them.

    ``phase_shift`` is added to the ``temp_all_solid`` and ``temp_all_liq``
    of the parent settings (``settings_filesuffix``); ``temp_melt``
    replaces the one of the settings.
    """
    data = mb_param_values(params)
    if 'phase_shift' in params:
        base = gdir.read_settings(['temp_all_solid', 'temp_all_liq'],
                                  filesuffix=settings_filesuffix)
        shift = float(params['phase_shift'])
        data['temp_all_solid'] = float(base['temp_all_solid']) + shift
        data['temp_all_liq'] = float(base['temp_all_liq']) + shift
    if 'temp_melt' in params:
        data['temp_melt'] = float(params['temp_melt'])
    return data


def period_years(period):
    """'2000-01-01_2020-01-01' -> (2000, 2020)"""
    return tuple(int(p.split('-')[0]) for p in period.split('_'))


def check_climate_period(gdir, ys, ye, settings_filesuffix='',
                         filename='climate_historical', input_filesuffix=''):
    """Raise an error if the climate data do not cover the years ys to ye
    - 1 (a run to ye needs the MB of the years before)."""
    mb_mod = MonthlyTIModel(gdir, filename=filename,
                            input_filesuffix=input_filesuffix,
                            settings_filesuffix=settings_filesuffix,
                            check_calib_params=False)
    if ys < mb_mod.ys or ye - 1 > mb_mod.ye:
        raise InvalidParamsError(f'The runs need climate data ({filename}'
                                 f'{input_filesuffix}) from {ys} to '
                                 f'{ye - 1}, available: {mb_mod.ys} to '
                                 f'{mb_mod.ye}.')


def historical_climate_end_year(gdir, settings_filesuffix=''):
    """The year after the last full year of the historical climate data (a
    run can end on January 1 of this year)."""
    mb_mod = MonthlyTIModel(gdir, settings_filesuffix=settings_filesuffix,
                            check_calib_params=False)
    return int(mb_mod.ye) + 1


# Climate projections of GlacierMIP4: 8 CMIP6 GCMs bias-corrected to ERA5
# by Claire Wilson (quantile delta mapping, reference period 1980-2019),
# monthly, global, 0.25 degree, from 2000 (see README.txt in this folder).
# Files: [GCM]/[GCM]_[SSP]_r1i1p1f1_[tas|pr]_era5corrected.nc
ERA5_CORRECTED_GCM_URL = ('https://cluster.klima.uni-bremen.de/~oggm/cmip6/'
                          'era5_biascorr/compressed/')


def process_era5_corrected_gcm(gdir, gcm, ssp, *, y0=2015, y1=2100,
                               gcm_dir=None):
    """Prepare a climate projection of GlacierMIP4 for this glacier.

    The GCM data are already bias-corrected to ERA5: they are used as they
    are (no further bias correction by OGGM), from the year after the end of
    the ERA5 data, as in OGGM's GlacierMIP4 runs. They must go with ERA5
    glacier directories.

    The files are global and large (several GB per variable): OGGM
    downloads them once to its download cache, unless they are in
    ``gcm_dir``.

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory
    gcm : str
        e.g. 'MRI-ESM2-0' (one of ACCESS-ESM1-5, BCC-CSM2-MR, CESM2-WACCM,
        IPSL-CM6A-LR, MIROC6, MPI-ESM1-2-HR, MRI-ESM2-0, NorESM2-MM)
    ssp : str
        e.g. 'ssp370' (ssp126, ssp370, ssp585 for all GCMs; ssp534-over for
        some)
    y0, y1 : int
        the years to keep (y1 included)
    gcm_dir : str, optional
        a local folder with the files, in the same structure as on the
        server (``<gcm_dir>/<gcm>/<gcm>_<ssp>_r1i1p1f1_tas_era5corrected.nc``).
        Default: download them (``ERA5_CORRECTED_GCM_URL``)

    Returns
    -------
    the file suffix of the projection (``climate_input_filesuffix`` of the
    ``gcm_data`` file), e.g. '_MRI-ESM2-0_ssp370'
    """
    from oggm.shop.gcm_climate import process_cmip_data
    from oggm.utils import file_downloader
    name = f'{gcm}/{gcm}_{ssp}_r1i1p1f1_'
    if gcm_dir is None:
        fpath_temp = file_downloader(ERA5_CORRECTED_GCM_URL + name +
                                     'tas_era5corrected.nc')
        fpath_precip = file_downloader(ERA5_CORRECTED_GCM_URL + name +
                                       'pr_era5corrected.nc')
    else:
        fpath_temp = os.path.join(gcm_dir, name + 'tas_era5corrected.nc')
        fpath_precip = os.path.join(gcm_dir, name + 'pr_era5corrected.nc')
    for f in [fpath_temp, fpath_precip]:
        if f is None or not os.path.exists(f):
            raise InvalidParamsError(f'GCM file not found: {f} ({gcm}, '
                                     f'{ssp})')
    suffix = f'_{gcm}_{ssp}'
    process_cmip_data(gdir, fpath_temp=fpath_temp, fpath_precip=fpath_precip,
                      y0=y0, y1=y1, output_filesuffix=suffix,
                      apply_bias_correction=False)
    return suffix


def _particle_files(gdir, filesuffix):
    return glob.glob(os.path.join(gdir.dir, f'*{filesuffix}.*'))


class _QuietLogger:
    """Silence an OGGM logger for a while (OGGM's run tasks warn when the
    run starts before the RGI date, which is what we want here)."""

    def __init__(self, name, level=logging.ERROR):
        self.logger = logging.getLogger(name)
        self.level = level

    def __enter__(self):
        self.orig = self.logger.level
        self.logger.setLevel(self.level)

    def __exit__(self, *args):
        self.logger.setLevel(self.orig)


def _inversion_and_initial_state(gdir, params, s, *, state_year, spinup_years,
                                 initial_state_years, mb_years, glen_a_ref,
                                 settings_filesuffix='', volume_bounds=None,
                                 extra_settings=None):
    """Steps 1 and 2 of a run: inversion and initial state period.

    Writes the particle's settings and inversion files (suffix ``s``) and
    sets ``gdir.settings_filesuffix`` to ``s``: the caller resets it and
    deletes the files.

    Returns a dict with ``fls`` (the glacier at the start of the historical
    run), ``glen_a``, ``evolution_model``, ``model_kwargs``, ``ds_init``
    (diagnostics of the initial state period, or None),
    ``volume_inversion_km3``, ``volume_initial_state_km3`` and ``rejected``
    (the inverted volume is outside ``volume_bounds``: nothing else is done).
    """
    ys = state_year - spinup_years
    glen_a = glen_a_ref * 10 ** params['log10_glen_a_factor']
    task_kwargs = dict(settings_filesuffix=s, add_to_log_file=False)
    mbp = mb_param_values(params)
    data = {**mb_settings(gdir, params, settings_filesuffix),
            'store_diagnostic_variables': DIAGNOSTIC_VARIABLES,
            'min_ice_thick_for_area': MIN_ICE_THICK_FOR_AREA}
    data.update(extra_settings or {})
    gdir.create_new_settings(s, data=data,
                             parent_filesuffix=settings_filesuffix,
                             ignore_existing=True, overwrite=True)
    out = dict(fls=None, glen_a=glen_a, ds_init=None,
               volume_initial_state_km3=np.nan, rejected=False)

    # 1. Inversion at the RGI date with this particle's parameters. The MB
    # profile for the inversion is the mean of mb_years.
    fls_inv = gdir.read_store('inversion_flowlines',
                              filesuffix=settings_filesuffix)
    mb_inv = MultipleFlowlineMassBalance(
        gdir, settings_filesuffix=s, fls=fls_inv,
        mb_model_class=MonthlyTIModel, check_calib_params=False)
    apparent_mb_from_any_mb(gdir, input_filesuffix=settings_filesuffix,
                            output_filesuffix=s, mb_model=mb_inv,
                            mb_years=mb_years, **task_kwargs)
    prepare_for_inversion(gdir, input_filesuffix=s,
                          output_filesuffix=s, **task_kwargs)
    mass_conservation_inversion(gdir, input_filesuffix=s,
                                output_filesuffix=s, glen_a=glen_a,
                                fs=0., **task_kwargs)
    filter_inversion_output(gdir, input_filesuffix=s,
                            output_filesuffix=s, **task_kwargs)
    init_present_time_glacier(gdir, input_filesuffix=s,
                              output_filesuffix=s, **task_kwargs)
    fls = gdir.read_store('model_flowlines', filesuffix=s)
    v_inv = sum(fl.volume_m3 for fl in fls) * 1e-9
    out['volume_inversion_km3'] = v_inv
    if volume_bounds is not None and not (volume_bounds[0] <= v_inv
                                          <= volume_bounds[1]):
        out['rejected'] = True
        return out

    gdir.settings_filesuffix = s
    evolution_model = decide_evolution_model(gdir)
    model_kwargs = dict(glen_a=glen_a, fs=0., gdir=gdir,
                        settings_filesuffix=s)

    # 2. Initial state period: a constant climate (the mean of the spinup
    # period, as in OGGM's run_dynamic_spinup) with an offset on the
    # temperature bias makes the glacier at the start of the historical run
    if initial_state_years > 0:
        yc = (ys + state_year) / 2
        mb_init = MultipleFlowlineMassBalance(
            gdir, settings_filesuffix=s, fls=fls,
            mb_model_class=partial(ConstantMassBalance,
                                   mb_model_class=MonthlyTIModel),
            y0=yc, halfsize=state_year - yc, check_calib_params=False)
        mb_init.temp_bias = (mbp['temp_bias'] +
                             params['initial_state_temp_offset'])
        # (the constant climate does not depend on the year: the initial
        # state years are just before the historical run)
        model = evolution_model(copy.deepcopy(fls), mb_model=mb_init,
                                y0=ys - initial_state_years, **model_kwargs)
        ds_init = model.run_until_and_store(ys, diag_path=None,
                                            geom_path=False,
                                            fl_diag_path=False)
        if isinstance(ds_init, tuple):
            ds_init = ds_init[0]
        out['ds_init'] = ds_init
        fls = model.fls
    out['volume_initial_state_km3'] = sum(fl.volume_m3 for fl in fls) * 1e-9
    out.update(fls=fls, evolution_model=evolution_model,
               model_kwargs=model_kwargs)
    return out


def run_dynamic_particle(gdir, params, filesuffix, *,
                         state_year,
                         spinup_years,
                         initial_state_years,
                         end_year,
                         glen_a_ref,
                         mb_years=None,
                         hydro=False,
                         ref_area_yr=2000,
                         gcm_filesuffix=None,
                         projection_end_year=None,
                         volume_bounds=None,
                         settings_filesuffix='',
                         keep_files=False):
    """One run of the model (one particle, i.e. one parameter set).

    Inversion, initial state period and historical run (see
    :py:mod:`oggm_adapbs.dynamic.run`), and optionally a projection with
    the climate of a GCM after the historical run. The particle writes its
    own settings and inversion files (with ``filesuffix``), so that several
    particles can run in parallel on the same glacier directory, and deletes
    them at the end. Without ``hydro``, the model runs are kept in memory.

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory
    params : dict
        values of all ``DYNAMIC_PARAMS`` (or melt_f / prcp_fac instead of
        their log10), and optionally of the ``CLIMATE_PARAMS``
        (``phase_shift``, ``temp_melt``; default: the values of the
        settings)
    filesuffix : str
        unique suffix of the particle's files (not empty)
    state_year : int
        the year the glacier is inverted for (in practice: the RGI date + 1,
        the year of the area and volume observations)
    spinup_years : int
        the historical run starts in ``state_year - spinup_years``; the
        constant climate of the initial state period is the mean of these
        years
    initial_state_years : int
        length of the initial state period (0: none, the historical run
        starts from the inverted glacier)
    end_year : int
        the historical run ends on January 1 of this year
    glen_a_ref : float
        the A of log10_glen_a_factor = 0
    mb_years : (int, int), optional
        the MB profile of the inversion is the mean MB of these years
        (start, end excluded). Default: the geodetic MB period of the
        settings, as in OGGM
    hydro : bool
        run the historical period with OGGM's hydrological output (monthly;
        ``run_with_hydro``, about 2.5 times slower, writes files which are
        deleted at the end). The glacier is the same as without.
    ref_area_yr : int
        with hydro: the year of the glacier area which defines the
        catchment of the runoff (also for the projection). Runoff is
        OGGM's: melt and liquid precipitation, on and off the glacier, over
        a fixed catchment, by default the glacier area of 2000 (not the
        largest area of the run, which depends on the particle's initial
        state). In OGGM, the catchment of each elevation band is the
        largest of its reference area and its glacier area: in years when
        the glacier is larger than in ``ref_area_yr`` (often before), the
        catchment is a little larger too.
    gcm_filesuffix : str, optional
        run a projection after the historical run, from ``end_year`` to
        ``projection_end_year``, with this GCM climate (the
        ``climate_input_filesuffix`` of the ``gcm_data`` file, e.g. made by
        :py:func:`process_era5_corrected_gcm`). Set ``end_year`` to the end
        of the historical climate data (see
        :py:func:`historical_climate_end_year`)
    projection_end_year : int, optional
        the projection ends on January 1 of this year (required with
        gcm_filesuffix)
    volume_bounds : (float, float), optional
        if the inverted volume (km3) is outside these bounds, stop after the
        inversion (status 'rejected'): a cheap way to skip runs which cannot
        match a volume observation
    settings_filesuffix : str
        the settings the particle's settings inherit from
    keep_files : bool
        keep the particle's files (for debugging)

    Returns
    -------
    a dict with:

    - ``time``: the years of the time series, from the start of the
      initial state period (``initial_state_years`` before the historical
      run: these years have no calendar meaning, the climate is constant) to
      ``end_year`` (or ``projection_end_year``);
    - ``volume_m3``, ``area_m2``, ``area_min_h_m2`` (the area of the ice
      thicker than 2 m) and ``mass_kg`` (ice mass): OGGM's diagnostics on
      January 1 of each year (NaN if the run failed or was rejected);
    - ``volume_inversion_km3`` and ``volume_initial_state_km3`` (at the end
      of the initial state period, i.e. at the start of the historical run);
    - with ``hydro``: ``hydro``, a dict of the ``HYDRO_VARIABLES`` (annual)
      and the ``_monthly`` versions of the fluxes (12 calendar months), in kg
      per year or month, on the same ``time`` (NaN in the initial state
      period and in the last year);
    - ``status`` ('ok', 'rejected', or the error message) and ``run_time``
      (s).
    """
    if not filesuffix:
        raise InvalidParamsError('A particle needs a filesuffix.')
    t0 = time.time()
    ys = state_year - spinup_years
    if mb_years is None:
        mb_years = period_years(gdir.settings['geodetic_mb_period'])
    if hydro and not ys <= ref_area_yr < end_year:
        raise InvalidParamsError(f'ref_area_yr ({ref_area_yr}) must be within '
                                 f'the historical run ({ys}-{end_year}).')
    if gcm_filesuffix is not None and projection_end_year is None:
        raise InvalidParamsError('projection_end_year is required with '
                                 'gcm_filesuffix.')
    last_year = end_year if gcm_filesuffix is None else projection_end_year
    years = np.arange(ys - initial_state_years, last_year + 1)
    nt = len(years)
    out = dict(time=years,
               **{v: np.full(nt, np.nan) for v in SERIES_VARIABLES},
               volume_inversion_km3=np.nan, volume_initial_state_km3=np.nan,
               status='ok')
    if hydro:
        out['hydro'] = {**{v: np.full(nt, np.nan) for v in HYDRO_VARIABLES},
                        **{f'{v}_monthly': np.full((nt, 12), np.nan)
                           for v in HYDRO_VARIABLES if 'area' not in v}}
    extra_settings = None
    if hydro:
        extra_settings = {'store_model_geometry': True,
                          'store_diagnostic_variables':
                              DIAGNOSTIC_VARIABLES + HYDRO_VARIABLES}
    s = filesuffix
    orig_suffix = gdir.settings_filesuffix
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            # Steps 1 and 2
            st = _inversion_and_initial_state(
                gdir, params, s, state_year=state_year,
                spinup_years=spinup_years,
                initial_state_years=initial_state_years,
                mb_years=mb_years, glen_a_ref=glen_a_ref,
                settings_filesuffix=settings_filesuffix,
                volume_bounds=volume_bounds, extra_settings=extra_settings)
            out['volume_inversion_km3'] = st['volume_inversion_km3']
            if st['rejected']:
                out['status'] = 'rejected'
                return out
            out['volume_initial_state_km3'] = st['volume_initial_state_km3']

            # 3. Historical run
            fls = st['fls']
            mb_hist = MultipleFlowlineMassBalance(
                gdir, settings_filesuffix=s, fls=fls,
                mb_model_class=MonthlyTIModel, check_calib_params=False)
            run_kw = dict(glen_a=st['glen_a'], fs=0.)
            if hydro:
                ds = _run_hydro(gdir, s, init_model_fls=fls,
                                mb_model=mb_hist, ys=ys, ye=end_year,
                                ref_area_yr=ref_area_yr, **run_kw)
            else:
                model = st['evolution_model'](fls, mb_model=mb_hist, y0=ys,
                                              **st['model_kwargs'])
                ds = _run_in_memory(model, end_year)

            # 4. Projection: the GCM climate, from the glacier at the end
            # of the historical run
            ds_proj = None
            if gcm_filesuffix is not None:
                mb_proj = MultipleFlowlineMassBalance(
                    gdir, settings_filesuffix=s, fls=fls,
                    mb_model_class=MonthlyTIModel, check_calib_params=False,
                    filename='gcm_data', input_filesuffix=gcm_filesuffix)
                if hydro:
                    # From the geometry file of the historical run, with the
                    # same catchment (as OGGM's projections)
                    ds_proj = _run_hydro(gdir, '_proj' + s,
                                         settings_filesuffix=s,
                                         init_model_filesuffix=s,
                                         init_model_yr=end_year,
                                         ref_geometry_filesuffix=s,
                                         mb_model=mb_proj, ys=end_year,
                                         ye=projection_end_year,
                                         ref_area_yr=ref_area_yr, **run_kw)
                else:
                    model = st['evolution_model'](
                        model.fls, mb_model=mb_proj, y0=end_year,
                        **st['model_kwargs'])
                    ds_proj = _run_in_memory(model, projection_end_year)

        # The time series: initial state period, historical run, projection
        # (the last year of a period is the first of the next one)
        n_init = initial_state_years
        for v in SERIES_VARIABLES:
            parts = [ds[v].values]
            if st['ds_init'] is not None:
                parts.insert(0, st['ds_init'][v].values[:-1])
            if ds_proj is not None:
                parts[-1] = parts[-1][:-1]
                parts.append(ds_proj[v].values)
            out[v] = np.concatenate(parts)
        if hydro:
            # The fluxes of a year are in the run which starts that year
            n_hist = end_year - ys + (0 if ds_proj is not None else 1)
            for v in out['hydro']:
                out['hydro'][v][n_init:n_init + n_hist] = ds[v].values[:n_hist]
                if ds_proj is not None:
                    out['hydro'][v][n_init + n_hist:] = ds_proj[v].values
    except Exception as e:  # domain overflow, numerical errors...
        out['status'] = f'{type(e).__name__}: {e}'[:200]
    finally:
        gdir.settings_filesuffix = orig_suffix
        if not keep_files:
            for f in _particle_files(gdir, s):
                os.remove(f)
        out['run_time'] = time.time() - t0
    return out


def _run_in_memory(model, ye):
    """Run a model until ye and return its diagnostics (no files)."""
    ds = model.run_until_and_store(ye, diag_path=None, geom_path=False,
                                   fl_diag_path=False)
    return ds[0] if isinstance(ds, tuple) else ds


def _run_hydro(gdir, output_filesuffix, settings_filesuffix=None, **kwargs):
    """OGGM's run_with_hydro (monthly hydro output), and its diagnostics.

    The output files end with the particle's suffix (deleted at the end).
    """
    if settings_filesuffix is None:
        settings_filesuffix = output_filesuffix
    with _QuietLogger('oggm.core.flowline'):
        run_with_hydro(gdir, settings_filesuffix=settings_filesuffix,
                       run_task=run_from_climate_data,
                       store_monthly_hydro=True,
                       output_filesuffix=output_filesuffix,
                       add_to_log_file=False, **kwargs)
    fpath = gdir.get_filepath('model_diagnostics',
                              filesuffix=output_filesuffix)
    with xr.open_dataset(fpath) as ds:
        return ds.load()


def _init_worker(cfg_contents):
    cfg.unpack_config(cfg_contents)
    # OGGM reads the settings files again at each run: the C parser of yaml
    # (same results) makes the runs about 20% faster
    if hasattr(yaml, 'CSafeLoader'):
        yaml.safe_load = partial(yaml.load, Loader=yaml.CSafeLoader)
    logging.getLogger('oggm').setLevel(logging.ERROR)
    warnings.simplefilter('ignore', category=RuntimeWarning)
    # Preprocessed directories have pickle files: one warning per worker
    warnings.filterwarnings('ignore', message='Store data not found')


def _run_job(args):
    gdir, params, filesuffix, kwargs = args
    return run_dynamic_particle(gdir, params, filesuffix, **kwargs)


class ParticlePool:
    """Run many particles of one glacier, in parallel or not.

    Use it as a context manager, so that the processes are stopped at the
    end::

        with ParticlePool(n_workers=6) as pool:
            outs = pool.run(gdir, list_of_params, list_of_suffixes,
                            **run_kwargs)

    Starting the processes costs a few seconds (each imports OGGM): keep the
    pool open for several batches (e.g. the AdaPBS iterations).

    Parameters
    ----------
    n_workers : int, optional
        number of processes. None or 1: run in this process (use that when
        OGGM's multiprocessing runs several glaciers in parallel: OGGM's
        processes cannot start processes of their own)
    """

    def __init__(self, n_workers=None):
        self.n_workers = n_workers
        self.pool = None
        if n_workers is not None and n_workers > 1:
            # The workers get OGGM's configuration of this process, without
            # its cache of data files (read again if needed): with the temp
            # bias table (1.6 MB) the workers start one by one, 1 s each
            cfg_contents = {**cfg.pack_config(), 'DATA': {}}
            self.pool = mp.get_context('spawn').Pool(
                n_workers, initializer=_init_worker,
                initargs=(cfg_contents,))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def run(self, gdir, params, filesuffixes, **run_kwargs):
        """Run :py:func:`run_dynamic_particle` for each parameter set.

        Parameters
        ----------
        gdir : :py:class:`oggm.GlacierDirectory`
            the glacier directory
        params : list of dict
            the parameter sets
        filesuffixes : list of str
            one unique file suffix per parameter set
        **run_kwargs
            the other arguments of :py:func:`run_dynamic_particle`

        Returns
        -------
        the list of outputs of :py:func:`run_dynamic_particle`, in the
        order of ``params``
        """
        jobs = [(gdir, p, s, run_kwargs) for p, s in zip(params, filesuffixes,
                                                         strict=True)]
        if self.pool is None:
            return [_run_job(j) for j in jobs]
        chunksize = max(1, len(jobs) // (4 * self.n_workers))
        return self.pool.map(_run_job, jobs, chunksize=chunksize)
