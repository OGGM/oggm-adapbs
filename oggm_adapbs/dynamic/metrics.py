"""Step 2b: metrics of the runs which need no observations.

These metrics summarise what the plausible runs do (e.g. their runoff), for
a sensitivity analysis. They work on a Dataset of many runs, with dimensions
``particle`` and ``time`` (calendar years), and ``month`` for monthly
variables: for example the output of
:py:func:`oggm_adapbs.dynamic.equifinality.dynamic_hydro_rerun`. Other
dimensions (e.g. climate scenarios) are kept.

- :py:func:`runoff_metrics`: mean runoff, seasonal cycle, summer fraction,
  peak month and share of glacier melt over a period;
- :py:func:`runoff_signatures`: the hydrological signatures of Aguayo et al.
  (2024, https://doi.org/10.5194/tc-18-5383-2024, Table 1) which need no
  second period: reference magnitude, peak water year, peak water magnitude,
  peak water duration and inter-annual variability. They are meant for
  projections (peak water), but work on any annual series.
"""
import numpy as np

from oggm.exceptions import InvalidParamsError

from oggm_adapbs.dynamic.run import ALL_DYNAMIC_PARAMS


def _particle_info(dh):
    """The parameters and weights of the runs, to start a metrics Dataset."""
    return dh[[p for p in ALL_DYNAMIC_PARAMS if p in dh] + ['weight']].copy()


def _select_period(da, period):
    """The years period[0] to period[1] - 1 of da, all of them."""
    sel = da.sel(time=slice(period[0], period[1] - 1))
    if sel.sizes['time'] != period[1] - period[0]:
        raise InvalidParamsError(f'The runs do not cover {period}.')
    return sel


def runoff_metrics(dh, period=(2000, 2020)):
    """Simple runoff metrics of the hydro reruns, per particle.

    Means over the calendar years ``period[0]`` to ``period[1] - 1``
    (default 2000-2019, the period of the geodetic MB):

    - ``runoff``: mean annual runoff (Mt yr-1, i.e. million m3 of water per
      year);
    - ``runoff_monthly``: mean runoff of each calendar month (Mt month-1),
      the seasonal cycle;
    - ``summer_fraction``: the fraction of the annual runoff in July, August
      and September;
    - ``peak_month``: the month with the largest mean runoff;
    - ``glacier_melt_share``: melt on the glacier (snow and ice) / runoff.

    Parameters
    ----------
    dh : xarray.Dataset
        output of
        :py:func:`oggm_adapbs.dynamic.equifinality.dynamic_hydro_rerun`
    period : (int, int)
        start and end year (the end year is excluded)

    Returns
    -------
    an xarray Dataset (dimension ``particle``, and ``month`` for the
    seasonal cycle), with the parameters and weights of ``dh``
    """
    sel = _select_period(dh, period)
    out = _particle_info(dh)
    out['runoff'] = sel['runoff'].mean('time') * 1e-9
    out['runoff'].attrs['units'] = 'Mt yr-1'
    clim = sel['runoff_monthly'].mean('time') * 1e-9
    out['runoff_monthly'] = clim
    out['runoff_monthly'].attrs['units'] = 'Mt month-1'
    out['summer_fraction'] = (clim.sel(month=[7, 8, 9]).sum('month') /
                              clim.sum('month'))
    out['peak_month'] = clim.idxmax('month')
    out['glacier_melt_share'] = (sel['melt_on_glacier'].sum('time') /
                                 sel['runoff'].sum('time'))
    out.attrs.update(dh.attrs)
    out.attrs['period'] = f'{period[0]}-{period[1] - 1}'
    return out


def runoff_signatures(dh, variable='runoff', *,
                      ref_period=(1980, 2016),
                      period=None,
                      window=11,
                      threshold=0.9,
                      per_area=False):
    """Hydrological signatures of annual runoff, per particle.

    The first five signatures of Aguayo et al. (2024, Table 1), with the
    periods as arguments:

    - ``reference_magnitude``: the mean over ``ref_period``;
    - ``peak_water_year``: the year of the largest value of the
      ``window``-year centred moving average (11 years, as Huss and Hock,
      2018);
    - ``peak_water_magnitude``: the moving average in the peak water year;
    - ``peak_water_duration``: the number of years in which the moving
      average is above ``threshold`` (90%) of the peak water magnitude;
    - ``interannual_variability``: the standard deviation (ddof=1) of the
      annual values minus their moving average (the detrended series).

    and ``peak_water_at_edge``: True if the peak water year is the first or
    the last year of the moving average (``window // 2`` years from the ends
    of the period). The peak is then perhaps outside the period: before it
    (already passed) or after it (not yet reached), and the peak water
    signatures are those of the period's edge, not of a peak.

    Choices made here where Aguayo et al. (2024) leave room (to discuss):
    the peak water magnitude and duration use the moving average, not the
    annual values; the duration counts all years above the threshold, not
    only consecutive ones.

    Parameters
    ----------
    dh : xarray.Dataset
        runs with an annual ``variable`` (kg yr-1) on dimensions
        ``particle`` and ``time``, e.g. the output of
        :py:func:`oggm_adapbs.dynamic.equifinality.dynamic_hydro_rerun`
    variable : str
        the variable, e.g. 'runoff' or 'melt_on_glacier'
    ref_period : (int, int)
        the period of the reference magnitude (end year excluded; default
        1980-2015, Aguayo et al.)
    period : (int, int), optional
        the period of the other signatures (end year excluded). Default:
        all the years of ``dh``, without the last years if they are missing
        for all the runs (the last year of OGGM's hydrological output is
        NaN)
    window : int
        length of the moving average (years, odd)
    threshold : float
        fraction of the peak water magnitude for the duration
    per_area : bool
        divide by the catchment area (the glacier area of ``ref_area_yr``,
        ``on_area`` + ``off_area``): the values are then in mm yr-1 (kg m-2
        yr-1), as in Aguayo et al., instead of Mt yr-1

    Returns
    -------
    an xarray Dataset (dimension ``particle``, and the other dimensions of
    ``dh`` except ``time``), with the parameters and weights of ``dh``
    """
    if window % 2 != 1:
        raise InvalidParamsError('window must be odd.')
    x = dh[variable]
    if per_area:
        area = (dh['on_area'] + dh['off_area']).sel(
            time=dh.attrs['ref_area_yr'])
        x = x / area
        units = 'mm yr-1'
    else:
        x = x * 1e-9
        units = 'Mt yr-1'

    out = _particle_info(dh)
    out['reference_magnitude'] = _select_period(x, ref_period).mean('time')

    if period is None:
        valid = x.notnull().any([d for d in x.dims if d != 'time'])
        years = x.time.values[valid.values]
        period = (int(years[0]), int(years[-1]) + 1)
    x = _select_period(x, period)
    smooth = x.rolling(time=window, center=True).mean()
    # idxmax fails on runs which are all NaN (failed runs): mask them
    ok = smooth.notnull().any('time')
    year = smooth.fillna(-np.inf).idxmax('time')
    magnitude = smooth.max('time')
    out['peak_water_year'] = year.where(ok)
    out['peak_water_magnitude'] = magnitude
    out['peak_water_duration'] = ((smooth > threshold * magnitude)
                                  .sum('time').where(ok))
    out['interannual_variability'] = (x - smooth).std('time', ddof=1)
    first = period[0] + window // 2
    last = period[1] - 1 - window // 2
    out['peak_water_at_edge'] = ((year == first) | (year == last)) & ok

    for v in ['reference_magnitude', 'peak_water_magnitude',
              'interannual_variability']:
        out[v].attrs['units'] = units
    out['peak_water_duration'].attrs['units'] = 'years'
    out.attrs.update(dh.attrs)
    out.attrs.update(variable=variable,
                     ref_period=f'{ref_period[0]}-{ref_period[1] - 1}',
                     period=f'{period[0]}-{period[1] - 1}',
                     window=window, threshold=threshold)
    return out
