"""Step 2a: the observations, and the model's value of each of them.

Two parts:

- :py:func:`dynamic_observations` reads the observations of a glacier and
  their errors (the ``sigma`` AdaPBS uses), any of: the geodetic MB
  (Hugonnet et al., 2021), the RGI area and the IceBoost v2 mean thickness
  (volume / area) or volume, at ``state_year`` (the RGI date + 1, i.e. the
  end of the RGI year). It returns an :py:class:`Observations` object.
- :py:func:`model_counterparts` computes, from the output of one run of
  :py:func:`oggm_adapbs.dynamic.run.run_dynamic_particle`, the model's value
  of each observation (the "prediction" of the run). It is cheap: it uses the
  time series every run returns.

AdaPBS compares the predictions with the observations: its likelihood is
Gaussian, with the ``sigma`` of each observation. To use another
observation: compute its model value in :py:func:`model_counterparts`
(from the run's time series), and add its value and error to the
:py:class:`Observations`.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from oggm.utils import get_geodetic_mb_dataframe, file_downloader
from oggm.exceptions import InvalidParamsError

from oggm_adapbs.dynamic.run import MIN_ICE_THICK_FOR_AREA, period_years

# IceBoost v2 tables with the volume errors (vol_err_km3). The tables OGGM
# uses for the inversion (oggm.workflow.ICEBOOST_V2_FILES, v20260701) have the
# same volumes but no errors.
ICEBOOST_URL = ('https://cluster.klima.uni-bremen.de/~oggm/ice_thickness/'
                'iceboost_v2/')
ICEBOOST_FILES = {'6': 'iceboost_compiled_rgi60_v20260705.parquet',
                  '7G': 'iceboost_compiled_rgi70G_v20260705.parquet',
                  '7C': 'iceboostv2_compiled_rgi70C_v20260705.parquet'}

# The observations a run can be compared with (see model_counterparts)
PARTICLE_OBS = ['dmdtda', 'area', 'volume', 'thickness']
OBS_UNITS = {'dmdtda': 'kg m-2 yr-1', 'area': 'km2', 'volume': 'km3',
             'thickness': 'm'}
# Other names accepted for the observations
OBS_ALIASES = {'mb': 'dmdtda'}


def check_obs_names(obs_names):
    """The observation names, checked: at least one, each from
    ``PARTICLE_OBS`` (or ``OBS_ALIASES``), not both thickness and volume
    (the same data). Duplicates are dropped; the order is kept."""
    if isinstance(obs_names, str):
        obs_names = [obs_names]
    names = []
    for n in obs_names:
        n = OBS_ALIASES.get(n, n)
        if n not in PARTICLE_OBS:
            raise InvalidParamsError(
                f'Unknown observation: {n} (choose from {PARTICLE_OBS} or '
                f'{list(OBS_ALIASES)})')
        if n not in names:
            names.append(n)
    if not names:
        raise InvalidParamsError('At least one observation is needed.')
    if 'thickness' in names and 'volume' in names:
        raise InvalidParamsError('Choose thickness or volume, not both: they '
                                 'are the same data.')
    return names


def iceboost_volume(gdir, file_path=None, return_area=False):
    """IceBoost v2 volume of a glacier and its error (km3).

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory
    file_path : str, optional
        a table (parquet or csv, path or URL) indexed by RGI id, with
        ``vol_km3`` and ``vol_err_km3`` columns (and ``area_km2`` for
        return_area). Default: the IceBoost v2 table of the glacier's RGI
        version.
    return_area : bool
        also return the glacier area of the table (km2)

    Returns
    -------
    (volume, error) in km3, and the area in km2 if return_area
    """
    if file_path is None:
        v = gdir.rgi_version
        key = '6' if v[0] == '6' else v[0] + v[-1]
        if key not in ICEBOOST_FILES:
            raise InvalidParamsError(f'No IceBoost table for RGI version {v}.')
        file_path = ICEBOOST_URL + ICEBOOST_FILES[key]
    if '://' in str(file_path):
        file_path = file_downloader(file_path)
    if str(file_path).endswith('.parquet'):
        df = pd.read_parquet(file_path)
    else:
        df = pd.read_csv(file_path, index_col=0)
    cols = ['vol_km3', 'vol_err_km3'] + (['area_km2'] if return_area else [])
    for c in cols:
        if c not in df.columns:
            raise InvalidParamsError(f'The volume table has no {c} column: '
                                     f'{file_path}')
    if gdir.rgi_id not in df.index:
        raise InvalidParamsError(f'{gdir.rgi_id} not in {file_path}.')
    row = df.loc[gdir.rgi_id]
    out = (float(row['vol_km3']), float(row['vol_err_km3']))
    if return_area:
        out += (float(row['area_km2']),)
    return out


def geodetic_mb(gdir, period, file_path=None):
    """The geodetic MB of a glacier and its error (kg m-2 yr-1).

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory
    period : str
        e.g. '2000-01-01_2020-01-01'
    file_path : str, optional
        custom geodetic MB file (see utils.get_geodetic_mb_dataframe)
    """
    df = get_geodetic_mb_dataframe(file_path=file_path,
                                   rgi_version=gdir.rgi_version
                                   ).loc[[gdir.rgi_id]]
    df = df.loc[df['period'] == period]
    if len(df) != 1:
        raise InvalidParamsError(f'{gdir.rgi_id}: no geodetic MB for '
                                 f'period {period}.')
    # m w.e. yr-1 -> kg m-2 yr-1
    return df['dmdtda'].iloc[0] * 1000, df['err_dmdtda'].iloc[0] * 1000


def terminus_step_km2(fls, n_last=5, min_h=MIN_ICE_THICK_FOR_AREA):
    """The area of one grid point at the terminus (km2).

    The model area changes one grid point at a time, so it cannot match an
    area target more closely than that. This is the largest area among the
    last ``n_last`` grid points thicker than ``min_h`` of the main (last)
    flowline.

    Parameters
    ----------
    fls : list of flowlines
        model flowlines (e.g. ``gdir.read_store('model_flowlines')``)
    n_last : int
        number of grid points at the terminus to consider
    min_h : float
        thickness threshold (m), as for the model area (``area_min_h``)
    """
    fl = fls[-1]
    a = fl.bin_area_m2[fl.thick > min_h] * 1e-6
    return float(a[-n_last:].max()) if len(a) else 0.


def area_error_km2(area_km2, step_km2, area_err=0.05, area_k=0.25):
    """Error (1 sigma) of the area target (km2).

    sigma^2 = (area_err * area)^2 + area_k * step^2: a relative error (outline
    and date uncertainty) and a discretisation term (``terminus_step_km2``).
    With area_k = 0.25, the discretisation sigma is half a grid point.
    """
    return float(np.sqrt((area_err * area_km2) ** 2 + area_k * step_km2 ** 2))


def model_counterparts(out, *, state_year, mb_period, rgi_area_m2):
    """The model's value of each observation, for one run.

    Parameters
    ----------
    out : dict
        the output of :py:func:`oggm_adapbs.dynamic.run.run_dynamic_particle`
    state_year : int
        the year of the area, volume and thickness
    mb_period : (int, int)
        the years of the MB (start, end: the mass change between January 1
        of these years)
    rgi_area_m2 : float
        the area which the MB is computed for (the RGI area, as in the
        geodetic MB data)

    Returns
    -------
    a dict with (``PARTICLE_OBS``):

    - ``dmdtda``: the specific MB over mb_period (kg m-2 yr-1): mass change
      / rgi_area_m2 / number of years;
    - ``area``: the area of the ice thicker than 2 m (km2), at state_year;
    - ``volume``: the volume (km3) at state_year;
    - ``thickness``: the mean thickness (m): volume / total area (all the
      ice), at state_year.

    All values are NaN if the run failed, or if there is no glacier at
    state_year (a glacier which disappears later is fine).
    """
    y0, y1 = mb_period
    t = list(out['time'])
    if state_year not in t or y0 not in t or y1 not in t:
        raise InvalidParamsError(f'The run ({t[0]}-{t[-1]}) does not cover '
                                 f'the years of the observations.')
    i, i0, i1 = t.index(state_year), t.index(y0), t.index(y1)
    vol = float(out['volume_m3'][i])
    area = float(out['area_m2'][i])
    if not area > 0:  # also NaN
        return {k: np.nan for k in PARTICLE_OBS}
    dm = float(out['mass_kg'][i1] - out['mass_kg'][i0])
    return {'dmdtda': dm / rgi_area_m2 / (y1 - y0),
            'area': float(out['area_min_h_m2'][i]) * 1e-6,
            'volume': vol * 1e-9,
            'thickness': vol / area}


@dataclass
class Observations:
    """The observations of a glacier and their errors.

    Made by :py:func:`dynamic_observations`. ``obs.table()`` shows them.

    Attributes
    ----------
    names : list of str
        the observations (from ``PARTICLE_OBS``)
    values, errors : array
        their values and errors (1 sigma, as used by AdaPBS)
    state_year : int
        the year of the area and volume (or thickness)
    mb_period : str
        the period of the geodetic MB, e.g. '2000-01-01_2020-01-01'
    ref_area_km2 : float
        the area target (to convert a thickness to a volume)
    settings : dict
        how the errors were made (saved with the AdaPBS output)
    """
    names: list
    values: np.ndarray
    errors: np.ndarray
    state_year: int
    mb_period: str
    ref_area_km2: float
    settings: dict = field(default_factory=dict)

    @property
    def mb_years(self):
        """The MB period as years, e.g. (2000, 2020)."""
        return period_years(self.mb_period)

    def table(self):
        """The observations as a DataFrame."""
        return pd.DataFrame({'value': self.values, 'sigma': self.errors,
                             'units': [OBS_UNITS[n] for n in self.names]},
                            index=self.names)

    def predict(self, out, rgi_area_m2):
        """The model's values of these observations for one run (an array,
        in the order of ``names``; see :py:func:`model_counterparts`)."""
        c = model_counterparts(out, state_year=self.state_year,
                               mb_period=self.mb_years,
                               rgi_area_m2=rgi_area_m2)
        return np.array([c[n] for n in self.names])

    def volume_bounds(self, n_sigma):
        """The volume (km3) further than n_sigma errors from the volume (or
        thickness) observation, for the early rejection of runs
        (``volume_bounds`` of
        :py:func:`oggm_adapbs.dynamic.run.run_dynamic_particle`).

        For the thickness, the bounds are converted to a volume with the area
        target (approximately: the model area is not exactly the target).
        None if n_sigma is None, or without a volume or thickness
        observation.
        """
        if n_sigma is None or not ({'volume', 'thickness'} & set(self.names)):
            return None
        if 'volume' in self.names:
            k, to_volume = self.names.index('volume'), 1.  # km3
        else:
            k = self.names.index('thickness')
            to_volume = self.ref_area_km2 * 1e-3  # m -> km3
        v, e = self.values[k], self.errors[k]
        return ((v - n_sigma * e) * to_volume, (v + n_sigma * e) * to_volume)


def dynamic_observations(gdir, *,
                         state_year=None,
                         settings_filesuffix='',
                         ref_mb_period=None,
                         ref_mb=None,
                         ref_mb_err=None,
                         mb_file_path=None,
                         mb_err_factor=0.2,
                         ref_area=None,
                         area_err=0.05,
                         area_k=0.25,
                         volume_target='thickness',
                         ref_volume=None,
                         ref_volume_err=None,
                         volume_file_path=None,
                         volume_rel_err=0.2,
                         volume_err_factor=0.5,
                         obs_names=None):
    """The observations of a glacier and their errors.

    Any of: the geodetic MB (per RGI area), the area (ice thicker than
    2 m) and the mean thickness or the volume at ``state_year``. By default
    all three (MB, area, mean thickness). Only the data of the chosen
    observations are read (e.g. no IceBoost without thickness or volume).

    Parameters
    ----------
    gdir : :py:class:`oggm.GlacierDirectory`
        the glacier directory
    obs_names : list of str, optional
        the observations to use: one or more of 'dmdtda' (or 'mb'), 'area',
        'thickness', 'volume' (not both of the last two). Each must have a
        finite value and a finite, positive error. Default: 'dmdtda',
        'area' and ``volume_target``
    state_year : int, optional
        the year of the area and volume targets. Default: RGI date + 1
    settings_filesuffix : str
        the settings (and model flowlines, for the area error) to use
    ref_mb_period : str, default: the glacier's ``geodetic_mb_period``
        the geodetic MB period (full years)
    ref_mb, ref_mb_err : float, optional
        use this MB (kg m-2 yr-1, per RGI area) and its error instead of the
        geodetic MB file
    mb_file_path : str, optional
        custom geodetic MB file (see utils.get_geodetic_mb_dataframe)
    mb_err_factor : float
        factor on the MB error (default 0.2: Hugonnet's errors are too large
        for one glacier)
    ref_area : float, optional
        area target (km2). Default: the RGI area
    area_err, area_k : float
        the area error, see :py:func:`area_error_km2`
    volume_target : str
        'thickness' (default): the mean thickness, IceBoost volume / IceBoost
        area against model volume / model area (all the ice). Less dependent
        on the glacier size, and not as correlated with the area target as
        the volume. 'volume': the volume. Only used if ``obs_names`` is
        not given (else: 'thickness' or 'volume' in ``obs_names``)
    ref_volume, ref_volume_err : float, optional
        use this volume and error (km3) instead of IceBoost. The thickness
        is then ref_volume / ref_area.
    volume_file_path : str, optional
        volume table, see :py:func:`iceboost_volume`
    volume_rel_err : float or None
        the error of the volume (or thickness) target, as a fraction of it
        (default 0.2, the same for all glaciers: a pragmatic choice). None:
        the relative IceBoost error of the glacier (or ref_volume_err /
        ref_volume) times ``volume_err_factor`` instead. The IceBoost error is
        not an accuracy measure: it is the spread of IceBoost under perturbed
        inputs, summed as if fully correlated (an upper bound, Maffezzoli et
        al. 2026), and smallest in steep terrain
    volume_err_factor : float
        factor on the relative IceBoost error, if volume_rel_err is None

    Returns
    -------
    an :py:class:`Observations`
    """
    if obs_names is None:
        if volume_target not in ('thickness', 'volume'):
            raise InvalidParamsError(
                f'Unknown volume_target: {volume_target}')
        obs_names = ['dmdtda', 'area', volume_target]
    names = check_obs_names(obs_names)
    if state_year is None:
        state_year = gdir.rgi_date + 1
    state_year = int(state_year)
    # The MB period is needed even without the MB observation: the runs go
    # to its end
    if ref_mb_period is None:
        ref_mb_period = gdir.settings['geodetic_mb_period']
    if ref_area is None:
        ref_area = gdir.rgi_area_km2
    values, errors, settings = {}, {}, {}

    # Geodetic MB
    if 'dmdtda' in names:
        if ref_mb is None:
            ref_mb, ref_mb_err = geodetic_mb(gdir, ref_mb_period,
                                             file_path=mb_file_path)
        elif ref_mb_err is None:
            raise InvalidParamsError('ref_mb_err is required with ref_mb.')
        values['dmdtda'] = ref_mb
        errors['dmdtda'] = ref_mb_err * mb_err_factor
        settings.update(mb_err_factor=mb_err_factor)

    # Area
    if 'area' in names:
        fls = gdir.read_store('model_flowlines',
                              filesuffix=settings_filesuffix)
        step = terminus_step_km2(fls)
        values['area'] = ref_area
        errors['area'] = area_error_km2(ref_area, step, area_err=area_err,
                                        area_k=area_k)
        settings.update(area_step_km2=step, area_err=area_err, area_k=area_k)

    # Volume or mean thickness
    vt = [n for n in names if n in ('thickness', 'volume')]
    if vt:
        vt = vt[0]
        if ref_volume is None:
            ref_volume, ref_volume_err, vol_area = iceboost_volume(
                gdir, volume_file_path, return_area=True)
        elif ref_volume_err is None and volume_rel_err is None:
            raise InvalidParamsError('ref_volume_err or volume_rel_err is '
                                     'required with ref_volume.')
        else:
            vol_area = ref_area
        if vt == 'volume':
            ref_v = ref_volume  # km3
        else:
            ref_v = ref_volume / vol_area * 1e3  # km3 / km2 -> m
        if volume_rel_err is not None:
            sigma_v = volume_rel_err * ref_v
        else:
            sigma_v = ref_volume_err / ref_volume * ref_v * volume_err_factor
        values[vt], errors[vt] = ref_v, sigma_v
        settings.update(volume_target=vt,
                        volume_rel_err=np.nan if volume_rel_err is None
                        else volume_rel_err,
                        volume_err_factor=volume_err_factor)

    # Each observation needs a value and an error (AdaPBS's sigma)
    for n in names:
        v, e = values[n], errors[n]
        if not np.isfinite(v):
            raise InvalidParamsError(f'{gdir.rgi_id}: no value for the '
                                     f'observation {n}.')
        if not (np.isfinite(e) and e > 0):
            raise InvalidParamsError(f'{gdir.rgi_id}: the error of the '
                                     f'observation {n} must be finite and '
                                     f'positive (got {e}).')
    return Observations(
        names=names,
        values=np.array([values[n] for n in names], dtype=float),
        errors=np.array([errors[n] for n in names], dtype=float),
        state_year=state_year, mb_period=ref_mb_period,
        ref_area_km2=ref_area, settings=settings)
