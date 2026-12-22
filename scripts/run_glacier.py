"""The plausible runs of one glacier with AdaPBS, then their runoff.

The command line version of the notebooks ``dynamic_equifinality.ipynb``,
``dynamic_runoff_sensitivity.ipynb`` and ``dynamic_projections.ipynb``, for
many glaciers or on a cluster (see ``scripts/README.md``). The defaults are
the settings of the notebooks.

Example, on a laptop with 6 processes:

    python scripts/run_glacier.py RGI60-11.00719 --working-dir wd \\
        --output-dir out --n-workers 6

It writes, in the output directory:

- ``<rgi_id>_adapbs.nc``: all the AdaPBS runs and their weights
  (:py:func:`oggm_adapbs.dynamic.dynamic_equifinality_adapbs`);
- ``<rgi_id>_hydro.nc``: the plausible runs rerun with OGGM's hydrological
  output (:py:func:`oggm_adapbs.dynamic.dynamic_hydro_rerun`), unless
  ``--no-hydro``;
- with ``--gcm``, for each scenario of ``--ssps``:
  ``<rgi_id>_hydro_<gcm>_<ssp>.nc``, the same plausible runs projected with
  the climate of a GCM of GlacierMIP4 (bias-corrected to ERA5) until 2100.
- ``<rgi_id>_log.json``: settings, run times and the status of each step.
"""
import argparse
import json
import os
import sys
import time
import traceback
import warnings

BASE_URL = ('https://cluster.klima.uni-bremen.de/~oggm/gdirs/oggm_v1.7/2026.11/'
            'default_dx/elev_bands_lambda4/era5_iceboost/')
TB_FILE = ('https://cluster.klima.uni-bremen.de/~oggm/gdirs/oggm_v1.7/2026.11/'
           'default_dx/elev_bands_lambda4/_temp_bias/era5/temp_bias_rgi62.csv')


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description='Plausible runs of one glacier with AdaPBS, then their '
                    'runoff.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('rgi_id', help='RGI id of the glacier (RGI6)')
    p.add_argument('--working-dir', required=True,
                   help='OGGM working directory (one per run happening at '
                        'the same time)')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--n-workers', type=int, default=1,
                   help='processes running the particles in parallel')
    # Data
    p.add_argument('--base-url', default=BASE_URL,
                   help='preprocessed directories (level 3)')
    p.add_argument('--prepro-border', type=int, default=160)
    p.add_argument('--temp-bias-file', default=TB_FILE)
    p.add_argument('--trapezoid-lambdas', type=float, default=4,
                   help='the trapezoid_lambdas the preprocessed directories '
                        'were made with (OGGM does not store it in them)')
    # The model runs
    p.add_argument('--spinup-years', type=int, default=30,
                   help='historical run before the RGI date (years)')
    p.add_argument('--initial-state-years', type=int, default=20,
                   help='initial state period (0: none)')
    # Observations and their errors
    # (a new observation: add it to dynamic.observations and here)
    p.add_argument('--observations', nargs='+',
                   default=['mb', 'area', 'thickness'],
                   choices=['mb', 'area', 'thickness', 'volume'],
                   help='the observations AdaPBS compares the runs with, any '
                        'combination of: the geodetic MB, the RGI area, and '
                        'the IceBoost mean thickness or volume (the same '
                        'data, so not both). Each comes with its error '
                        '(options below)')
    p.add_argument('--mb-err-factor', type=float, default=0.2,
                   help='factor on the geodetic MB error')
    p.add_argument('--area-err', type=float, default=0.05,
                   help='error of the RGI area, relative (the error also '
                        'has a term for the terminus grid point, see '
                        '--area-k)')
    p.add_argument('--area-k', type=float, default=0.25,
                   help='weight of the squared terminus step in the area '
                        'variance (0.25: half a grid point)')
    p.add_argument('--volume-rel-err', type=float, default=0.2,
                   help='error of the mean thickness (or volume), '
                        'relative, the same for all glaciers')
    p.add_argument('--volume-err-factor', type=float, default=None,
                   help='instead of --volume-rel-err: the error of the mean '
                        'thickness (or volume) is this factor times the '
                        'relative IceBoost error of the glacier')
    # Prior: wide, nearly uniform (logit-normal centred mid-range)
    p.add_argument('--prior-sd', type=float, default=1.4)
    p.add_argument('--temp-bias-range', type=float, default=10,
                   help='temp_bias bounds: informed value +- this (K)')
    p.add_argument('--glen-a-range', type=float, default=1,
                   help='log10 A factor bounds: +- this')
    p.add_argument('--melt-f-min', type=float, default=None,
                   help='melt_f lower bound (kg m-2 day-1 K-1). None: '
                        'melt_f_min of the OGGM settings')
    p.add_argument('--melt-f-max', type=float, default=None,
                   help='melt_f upper bound. None: melt_f_max of the OGGM '
                        'settings')
    p.add_argument('--prcp-fac-min', type=float, default=0.5)
    p.add_argument('--prcp-fac-max', type=float, default=5)
    p.add_argument('--offset-min', type=float, default=-3,
                   help='initial state offset, lower bound (K)')
    p.add_argument('--offset-max', type=float, default=2,
                   help='initial state offset, upper bound (K)')
    p.add_argument('--climate-params', nargs='*', default=[],
                   choices=['phase_shift', 'temp_melt'],
                   help='also vary these MB parameters (default: none, the '
                        'values of the settings)')
    p.add_argument('--phase-shift-min', type=float, default=-3,
                   help='shift of the rain/snow thresholds, lower bound (K)')
    p.add_argument('--phase-shift-max', type=float, default=3)
    p.add_argument('--temp-melt-min', type=float, default=-1.5,
                   help='melt threshold temperature, lower bound (C)')
    p.add_argument('--temp-melt-max', type=float, default=0.5)
    # AdaPBS
    p.add_argument('--n-particles', type=int, default=500)
    p.add_argument('--max-iterations', type=int, default=20)
    p.add_argument('--neff-threshold', type=float, default=0.3,
                   help='AdaPBS adapts while Neff / n-particles is below '
                        'this')
    p.add_argument('--seed', type=int, default=0)
    # Hydro rerun
    p.add_argument('--no-hydro', action='store_true',
                   help='skip the hydro rerun')
    p.add_argument('--weight-fraction', type=float, default=0.999,
                   help='rerun the particles holding this fraction of the '
                        'weight')
    p.add_argument('--ref-area-yr', type=int, default=2000,
                   help='year of the glacier area defining the catchment')
    p.add_argument('--hydro-end-year', type=int, default=None,
                   help='end of the hydro rerun (January 1, e.g. 2026 for '
                        'the runoff until 2025), beyond the observations. '
                        'None: the end of the AdaPBS runs (the end of the '
                        'MB period)')
    # Projections
    p.add_argument('--gcm', default=None,
                   help='project the plausible runs with this GCM of '
                        'GlacierMIP4, bias-corrected to ERA5 (e.g. '
                        'MRI-ESM2-0). None: no projection')
    p.add_argument('--ssps', nargs='+', default=['ssp126', 'ssp370', 'ssp585'],
                   help='the scenarios of the projections')
    p.add_argument('--projection-end-year', type=int, default=2101,
                   help='end of the projections (January 1)')
    p.add_argument('--gcm-dir', default=None,
                   help='a local folder with the GCM files (same structure '
                        'as on the server). None: download them (several '
                        'GB per GCM and scenario)')
    return p.parse_args(argv)


def init_gdir(rgi_id, args):
    """Open the glacier directory from disk if it exists (initialising it
    from the URL again would overwrite it), else from the preprocessed
    directories."""
    from oggm import workflow
    from oggm.cfg import PATHS
    path = os.path.join(PATHS['working_dir'], 'per_glacier', rgi_id[:8],
                        rgi_id[:11], rgi_id)
    if os.path.isdir(path):
        return workflow.init_glacier_directories([rgi_id])[0]
    return workflow.init_glacier_directories(
        [rgi_id], from_prepro_level=3, prepro_border=args.prepro_border,
        prepro_base_url=args.base_url)[0]


def wide_prior(gdir, args):
    """The bounds and centres of the wide prior of the notebooks: melt_f
    between melt_f_min and melt_f_max (default: OGGM's bounds), prcp_fac
    between prcp_fac_min and prcp_fac_max (both in log10), the informed
    temp_bias +- temp_bias_range, A from 0.1 to 10 times the default
    (glen_a_range), the initial state offset between offset_min and
    offset_max, and the --climate-params which vary between their min and
    max. The centres are mid-range."""
    import numpy as np
    from oggm_adapbs.dynamic import dynamic_prior
    tb = dynamic_prior(gdir, temp_bias_file_path=args.temp_bias_file
                       )['centre']['temp_bias']
    s = gdir.settings
    melt_f_min = (s['melt_f_min'] if args.melt_f_min is None
                  else args.melt_f_min)
    melt_f_max = (s['melt_f_max'] if args.melt_f_max is None
                  else args.melt_f_max)
    bounds = {'log10_melt_f': tuple(np.log10([melt_f_min, melt_f_max])),
              'log10_prcp_fac': tuple(np.log10([args.prcp_fac_min,
                                                args.prcp_fac_max])),
              'temp_bias': (tb - args.temp_bias_range,
                            tb + args.temp_bias_range),
              'log10_glen_a_factor': (-args.glen_a_range, args.glen_a_range),
              'initial_state_temp_offset': (args.offset_min,
                                            args.offset_max)}
    # Only the ones which vary: the others keep the values of the settings
    climate = {'phase_shift': (args.phase_shift_min, args.phase_shift_max),
               'temp_melt': (args.temp_melt_min, args.temp_melt_max)}
    bounds.update({p: climate[p] for p in args.climate_params})
    centre ={p: (lo + hi) / 2 for p, (lo, hi) in bounds.items()}
    return centre, bounds


def progress_logger():
    """Progress messages on stdout, with the time: those of this script
    (the steps of the run) and those of oggm_adapbs (each AdaPBS iteration
    with its Neff, the hydro rerun). OGGM's own messages stay at the level
    of cfg.initialize."""
    import logging
    logger = logging.getLogger('oggm_adapbs')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not any(getattr(h, 'run_glacier', False) for h in logger.handlers):
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter('%(asctime)s  %(message)s',
                                         '%Y-%m-%d %H:%M:%S'))
        h.run_glacier = True
        logger.addHandler(h)
    return logging.getLogger('oggm_adapbs.run_glacier')


def adapbs_summary(ds):
    """Lines summarising an AdaPBS run: the runs by status, the final
    Neff, and the weighted fit to each observation (in errors)."""
    import numpy as np
    status = ds['status'].values.astype(str)
    n_ok = int((status == 'ok').sum())
    n_rej = int((status == 'rejected').sum())
    n_dis = int((status == 'disappeared').sum())
    n_err = len(status) - n_ok - n_rej - n_dis
    w = np.nan_to_num(ds['weight'].values)
    neff = 1 / np.sum(w ** 2) if w.sum() > 0 else 0.
    n_new = ds.attrs['n_particles']
    lines = [f'{len(status)} runs in {ds.sizes["adapbs_iteration"]} '
             f'iterations: {n_ok} ok, {n_rej} rejected (inverted volume), '
             f'{n_dis} disappeared, {n_err} failed (errors)',
             f'final Neff={neff:.1f} (Neff/Ne={neff / n_new:.3f}), '
             f'log evidence={ds.attrs["log_evidence"]:.2f}']
    pred = np.nan_to_num(ds['pred'].values)
    for k, name in enumerate(ds['obs'].values):
        m = float(np.sum(w * pred[:, k]) / w.sum())
        o, e = float(ds['ref_obs'][k]), float(ds['ref_obs_err'][k])
        lines.append(f'{name}: weighted mean {m:.4g}, observation {o:.4g} '
                     f'+- {e:.3g} ({(m - o) / e:+.2f} errors)')
    return lines


def main(argv=None):
    args = parse_args(argv)
    from oggm import cfg
    from oggm_adapbs.dynamic import (DYNAMIC_PARAMS,
                                     dynamic_equifinality_adapbs,
                                     select_particles, dynamic_hydro_rerun,
                                     process_era5_corrected_gcm, save_netcdf)
    rgi_id = args.rgi_id
    os.makedirs(args.output_dir, exist_ok=True)
    out = os.path.join(args.output_dir, rgi_id)
    log = dict(rgi_id=rgi_id, settings=vars(args), status='started')

    def write_log():
        with open(f'{out}_log.json', 'w') as f:
            json.dump(log, f, indent=1, default=str)

    cfg.initialize(logging_level='WARNING')
    cfg.PATHS['working_dir'] = args.working_dir
    cfg.PARAMS['trapezoid_lambdas'] = args.trapezoid_lambdas
    warnings.filterwarnings('ignore', message='Store data not found')
    say = progress_logger()
    t_start = time.time()
    try:
        t0 = time.time()
        gdir = init_gdir(rgi_id, args)
        centre, bounds = wide_prior(gdir, args)
        params = list(DYNAMIC_PARAMS) + list(args.climate_params)
        if args.initial_state_years == 0:
            params.remove('initial_state_temp_offset')
        say.info(f'=== {rgi_id}: AdaPBS, {len(params)} parameters '
                 f'({", ".join(params)}), {args.n_particles} particles x up '
                 f'to {args.max_iterations} iterations (stops at Neff/Ne '
                 f'{args.neff_threshold:g}), {args.n_workers} processes, '
                 f'observations: {", ".join(args.observations)}')
        ds = dynamic_equifinality_adapbs(
            gdir, spinup_years=args.spinup_years,
            initial_state_years=args.initial_state_years,
            mb_err_factor=args.mb_err_factor,
            area_err=args.area_err, area_k=args.area_k,
            obs_names=args.observations,
            volume_rel_err=(args.volume_rel_err
                            if args.volume_err_factor is None else None),
            volume_err_factor=(1. if args.volume_err_factor is None
                               else args.volume_err_factor),
            calibrate_params=params, prior_centre=centre,
            prior_bounds=bounds, prior_sd=args.prior_sd,
            temp_bias_file_path=args.temp_bias_file,
            n_particles=args.n_particles,
            max_iterations=args.max_iterations,
            neff_threshold=args.neff_threshold, seed=args.seed,
            n_workers=args.n_workers)
        ds.attrs['wall_time_s'] = time.time() - t0
        say.info(f'=== AdaPBS done in {ds.attrs["wall_time_s"] / 60:.1f} '
                 'min')
        for line in adapbs_summary(ds):
            say.info(f'    {line}')
        save_netcdf(ds, f'{out}_adapbs.nc')
        log.update(adapbs_runs=ds.sizes['particle'],
                   adapbs_iterations=ds.sizes['adapbs_iteration'],
                   adapbs_wall_time_s=ds.attrs['wall_time_s'],
                   log_evidence=ds.attrs['log_evidence'],
                   status='adapbs done')
        write_log()

        idx, w = select_particles(ds, weight_fraction=args.weight_fraction)
        if not args.no_hydro:
            t0 = time.time()
            say.info(f'=== Hydro rerun: {len(idx)} particles (holding '
                     f'{args.weight_fraction:.1%} of the weight), catchment '
                     f'area of {args.ref_area_yr}')
            dh = dynamic_hydro_rerun(gdir, ds, idx, w,
                                     ref_area_yr=args.ref_area_yr,
                                     end_year=args.hydro_end_year,
                                     n_workers=args.n_workers)
            dh.attrs['wall_time_s'] = time.time() - t0
            say.info(f'=== Hydro rerun done in '
                     f'{dh.attrs["wall_time_s"] / 60:.1f} min, '
                     f'{int((dh.status != "ok").sum())} failed')
            save_netcdf(dh, f'{out}_hydro.nc')

            log.update(hydro_runs=len(idx),
                       hydro_failed=int((dh.status != 'ok').sum()),
                       hydro_wall_time_s=dh.attrs['wall_time_s'],
                       status='hydro done')
            write_log()

        # Projections: the same plausible runs, with the climate of a GCM
        # after the end of the historical climate data
        for ssp in (args.ssps if args.gcm else []):
            t0 = time.time()
            say.info(f'=== Projection {args.gcm} {ssp}: {len(idx)} particles '
                     f'until {args.projection_end_year}')
            suffix = process_era5_corrected_gcm(gdir, args.gcm, ssp,
                                                gcm_dir=args.gcm_dir)
            dp = dynamic_hydro_rerun(
                gdir, ds, idx, w, ref_area_yr=args.ref_area_yr,
                gcm_filesuffix=suffix,
                projection_end_year=args.projection_end_year,
                n_workers=args.n_workers)
            dp.attrs['wall_time_s'] = time.time() - t0
            save_netcdf(dp, f'{out}_hydro_{args.gcm}_{ssp}.nc')

            log[f'projection_{args.gcm}_{ssp}'] = dict(
                runs=len(idx), failed=int((dp.status != 'ok').sum()),
                wall_time_s=dp.attrs['wall_time_s'])
            write_log()
            say.info(f'=== Projection {args.gcm} {ssp} done in '
                     f'{dp.attrs["wall_time_s"] / 60:.1f} min, '
                     f'{int((dp.status != "ok").sum())} failed')
        log['status'] = 'ok'
    except Exception:
        log['status'] = 'error'
        log['error'] = traceback.format_exc()
        write_log()
        say.error(f'=== {rgi_id}: FAILED after '
                  f'{(time.time() - t_start) / 60:.1f} min (traceback below '
                  f'and in {out}_log.json)')
        raise
    write_log()
    say.info(f'=== {rgi_id}: done in {(time.time() - t_start) / 60:.1f} min')


if __name__ == '__main__':  # needed: the particles run in new processes
    sys.exit(main())
