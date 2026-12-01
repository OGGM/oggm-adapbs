"""Equifinality of OGGM's dynamical runs, explored with AdaPBS (experimental).

The question: how many different parameter sets of OGGM are consistent with
the observations we have, and how different are the glaciers (and their
runoff) they produce?

OGGM prepares a glacier for a simulation in three steps, each with its own
parameters: the MB calibration (``melt_f``, ``prcp_fac``, ``temp_bias``), the
ice thickness inversion (Glen's A) and the dynamic spinup, which needs a
glacier state at the start of the historical run. Here, we let all these
parameters vary at once and keep the parameter sets whose glacier matches
three observations: the geodetic MB (Hugonnet et al., 2021), the RGI area and
the IceBoost v2 mean thickness (volume / area) or volume, at ``state_year``
(the RGI date + 1, i.e. the end of the RGI year).

This is the idea of GLUE (keep the "plausible" or "behavioural" runs), which
can be done with a Latin hypercube sample of the parameters and a threshold
on the misfit. AdaPBS does the same job more efficiently: with a wide,
nearly uniform prior, its posterior weights say how plausible each parameter
set is, and its iterations avoid spending runs where the model cannot fit the
observations. Parameters which the observations do not constrain are
expected: they are what we want to find.

How the code is organised
-------------------------

Three steps, one module each (the names below are all available from
``oggm_adapbs.dynamic``):

1. **Run the model** for one parameter set (a "particle"):
   :py:mod:`oggm_adapbs.dynamic.run`. ``run_dynamic_particle(gdir, params,
   ...)`` returns the time series of the glacier (volume, area, mass, and
   with ``hydro=True`` OGGM's hydrological output), optionally with a
   projection after the historical run (GCM climate of GlacierMIP4:
   ``process_era5_corrected_gcm``). It knows nothing about observations.
   ``ParticlePool`` runs many particles in parallel.
2. **Compute numbers from a run**:

   a. :py:mod:`oggm_adapbs.dynamic.observations`: the observations and their
      errors (``dynamic_observations``), and the model's value of each
      observation for one run (``model_counterparts``), which AdaPBS
      compares with the observations;
   b. :py:mod:`oggm_adapbs.dynamic.metrics`: metrics which need no
      observations, computed on many runs at once (``runoff_metrics``,
      ``runoff_signatures``), for the sensitivity analysis.
3. **Find the plausible parameter sets**:
   :py:mod:`oggm_adapbs.dynamic.equifinality`.
   ``dynamic_equifinality_adapbs`` gives AdaPBS a forward model which runs
   the model (1) for a batch of parameter sets and returns the model's
   values of the observations (2a). Then ``select_particles`` chooses the
   plausible runs and ``dynamic_hydro_rerun`` runs them again with the
   hydrological output, for the metrics (2b).

Any other sampling method (e.g. a Latin hypercube and a threshold on the
misfit) can use steps 1 and 2 in the same way.

Please cite the AdaPBS and MuSA papers (see :py:mod:`oggm_adapbs.adapbs`).
"""
from oggm_adapbs.dynamic.run import (  # noqa: F401
    LOG_MB_PARAMS, DYNAMIC_PARAMS, CLIMATE_PARAMS, ALL_DYNAMIC_PARAMS,
    DIAGNOSTIC_VARIABLES, SERIES_VARIABLES, MIN_ICE_THICK_FOR_AREA,
    HYDRO_VARIABLES, RUNOFF_VARIABLES, ERA5_CORRECTED_GCM_URL,
    mb_param_values, mb_settings, period_years,
    check_climate_period, historical_climate_end_year,
    process_era5_corrected_gcm, run_dynamic_particle, ParticlePool)
from oggm_adapbs.dynamic.observations import (  # noqa: F401
    ICEBOOST_URL, ICEBOOST_FILES, PARTICLE_OBS, OBS_ALIASES, iceboost_volume,
    geodetic_mb, terminus_step_km2, area_error_km2, model_counterparts,
    Observations, check_obs_names, dynamic_observations)
from oggm_adapbs.dynamic.metrics import (  # noqa: F401
    runoff_metrics, runoff_signatures)
from oggm_adapbs.dynamic.equifinality import (  # noqa: F401
    dynamic_prior, dynamic_equifinality_adapbs, save_netcdf,
    select_particles, particle_params, run_settings, dynamic_hydro_rerun)
