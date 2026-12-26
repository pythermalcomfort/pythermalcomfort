from typing import Literal

import numpy as np

from pythermalcomfort._internal.adaptive_cooling_effect import adaptive_cooling_effect
from pythermalcomfort._internal.ashrae55 import _check_ashrae55_compliance
from pythermalcomfort._internal.validation import _as_flag, _valid_range
from pythermalcomfort.classes_input import ASHRAEInputs, NumericInput
from pythermalcomfort.classes_return import AdaptiveASHRAE
from pythermalcomfort.environment import operative_tmp
from pythermalcomfort.utilities import Units, units_converter

SLOPE: float = 0.31
INTERCEPT: float = 17.8


def adaptive_ashrae(
    tdb: NumericInput,
    tr: NumericInput,
    t_running_mean: NumericInput,
    v: NumericInput,
    units: Literal["SI", "IP"] = Units.SI.value,
    limit_inputs: bool = True,
    round_output: bool = True,
) -> AdaptiveASHRAE:
    """Calculate the adaptive thermal comfort based on ASHRAE 55.

    The adaptive
    model relates indoor design temperatures or acceptable temperature ranges
    to outdoor meteorological or climatological parameters. The adaptive model
    can only be used in occupant-controlled naturally conditioned spaces that
    meet all the following criteria:

    * There is no mechanical cooling or heating system in operation.
    * Occupants have a metabolic rate between 1.0 and 1.5 met.
    * Occupants are free to adapt their clothing within a range as wide as 0.5 and 1.0 clo.
    * The prevailing mean (running mean) outdoor temperature is between 10 and 33.5 °C.

    Parameters
    ----------
    tdb : float or list of floats
        Dry bulb air temperature, default in [°C] or [°F] if `units` = 'IP'.
    tr : float or list of floats
        Mean radiant temperature, default in [°C] or [°F] if `units` = 'IP'.
    t_running_mean : float or list of floats
        Running mean temperature, default in [°C] or [°F] if `units` = 'IP'.

        .. note::
            The running mean temperature can be calculated using the function :py:meth:`pythermalcomfort.environment.running_mean_outdoor_temperature`.

    v : float or list of floats
        Air speed, default in [m/s] or [fps] if `units` = 'IP'.
    units : str, optional
        Units system, 'SI' or 'IP'. Defaults to 'SI'.
    limit_inputs : bool, optional
        If True, returns nan for inputs outside standard limits. Defaults to True.

        .. note::
            The limits are 10 <= tdb [°C] <= 40, 10 <= tr [°C] <= 40,
            0 <= v [m/s] <= 2, and 10 <= t_running_mean [°C] <= 33.5. The `tdb` and
            `tr` limits and the 2 m/s `v` limit are the sensor measurement ranges of
            ASHRAE 55-2023 Table 7-1. The `t_running_mean` limit is the range of the adaptive method listed
            above.

    round_output : bool, optional
        If True, rounds the five reported temperatures to one decimal place, after the
        conversion to °F when ``units='IP'``. The comfort bounds and the acceptability
        flags are always calculated from unrounded values, so ``round_output`` never
        changes ``acceptability_80`` or ``acceptability_90``. Defaults to True.

    Returns
    -------
    AdaptiveASHRAE
        A dataclass containing the results. See :py:class:`~pythermalcomfort.classes_return.AdaptiveASHRAE` for more details.

    Examples
    --------
    .. code-block:: python

        from pythermalcomfort.models import adaptive_ashrae

        results = adaptive_ashrae(tdb=25, tr=25, t_running_mean=20, v=0.1)
        print(results)
        # -----------------------
        #      AdaptiveASHRAE
        # -----------------------
        # tmp_cmf          : 24.0
        # tmp_cmf_80_low   : 20.5
        # tmp_cmf_80_up    : 27.5
        # tmp_cmf_90_low   : 21.5
        # tmp_cmf_90_up    : 26.5
        # acceptability_80 : 1.00
        # acceptability_90 : 1.00

        print(results.acceptability_80)  # or use print(results["acceptability_80"])
        # 1.0
        # The conditions you entered are considered to be comfortable for 80% of the occupants.

        # You can also pass arrays as input to the function
        results = adaptive_ashrae(tdb=[25, 26], tr=25, t_running_mean=20, v=0.1)
        print(results.tmp_cmf, results.acceptability_80)
        # [24. 24.] [1. 1.]

        # For users who want to use the IP system
        results = adaptive_ashrae(tdb=77, tr=77, t_running_mean=68, v=0.3, units="IP")
        print(results.tmp_cmf, results.tmp_cmf_80_low, results.tmp_cmf_80_up)
        # 75.2 68.9 81.5

        results = adaptive_ashrae(tdb=25, tr=25, t_running_mean=9, v=0.1)
        print(results.tmp_cmf, results.acceptability_80)
        # nan nan
        # The adaptive thermal comfort model can only be used if the running mean
        # temperature is between 10 °C and 33.5 °C.
    """
    # Validate inputs using the ASHRAEInputs class
    ASHRAEInputs(
        tdb=tdb,
        tr=tr,
        t_running_mean=t_running_mean,
        v=v,
        units=units,
        round_output=round_output,
    )

    tdb = np.asarray(tdb)
    tr = np.asarray(tr)
    t_running_mean = np.asarray(t_running_mean)
    v = np.asarray(v)
    standard = "ashrae"

    if units.upper() == Units.IP.value:
        tdb, tr, t_running_mean, v = units_converter(
            tdb=tdb,
            tr=tr,
            tmp_running_mean=t_running_mean,
            v=v,
        )

    to = operative_tmp(tdb=tdb, tr=tr, v=v, standard=standard)

    ce = adaptive_cooling_effect(v, to)

    t_cmf = SLOPE * t_running_mean + INTERCEPT

    # A NaN in tdb, tr or v gives NaN for every output of that point, also when
    # limit_inputs is False (#574).
    nan_input = np.isnan(to) | np.isnan(v)
    if np.any(nan_input):
        t_cmf = np.where(nan_input, np.nan, t_cmf)

    if limit_inputs:
        tdb_valid, tr_valid, v_valid = _check_ashrae55_compliance(
            tdb=tdb,
            tr=tr,
            v=v,
        )
        trm_valid = _valid_range(t_running_mean, (10.0, 33.5))
        all_valid = ~(
            np.isnan(tdb_valid)
            | np.isnan(tr_valid)
            | np.isnan(v_valid)
            | np.isnan(trm_valid)
        )
        t_cmf = np.where(all_valid, t_cmf, np.nan)

    tmp_cmf_80_low = t_cmf - 3.5
    tmp_cmf_90_low = t_cmf - 2.5
    tmp_cmf_80_up = t_cmf + 3.5 + ce
    tmp_cmf_90_up = t_cmf + 2.5 + ce

    # NaN where the inputs are outside the applicability limits (t_cmf is NaN) or
    # where an input is NaN. The cooling effect treats a NaN v as still air, so v is
    # checked directly.
    valid = ~(np.isnan(t_cmf) | np.isnan(to) | np.isnan(ce) | np.isnan(v))
    acceptability_80 = _as_flag(
        (tmp_cmf_80_low <= to) & (to <= tmp_cmf_80_up), valid=valid
    )
    acceptability_90 = _as_flag(
        (tmp_cmf_90_low <= to) & (to <= tmp_cmf_90_up), valid=valid
    )

    if units.upper() == Units.IP.value:
        (
            t_cmf,
            tmp_cmf_80_low,
            tmp_cmf_80_up,
            tmp_cmf_90_low,
            tmp_cmf_90_up,
        ) = units_converter(
            from_units=Units.SI.value,
            tmp_cmf=t_cmf,
            tmp_cmf_80_low=tmp_cmf_80_low,
            tmp_cmf_80_up=tmp_cmf_80_up,
            tmp_cmf_90_low=tmp_cmf_90_low,
            tmp_cmf_90_up=tmp_cmf_90_up,
        )

    # round only the reported temperatures, so round_output never changes acceptability
    if round_output:
        t_cmf = np.around(t_cmf, 1)
        tmp_cmf_80_low = np.around(tmp_cmf_80_low, 1)
        tmp_cmf_80_up = np.around(tmp_cmf_80_up, 1)
        tmp_cmf_90_low = np.around(tmp_cmf_90_low, 1)
        tmp_cmf_90_up = np.around(tmp_cmf_90_up, 1)

    return AdaptiveASHRAE(
        tmp_cmf=t_cmf,
        tmp_cmf_80_low=tmp_cmf_80_low,
        tmp_cmf_80_up=tmp_cmf_80_up,
        tmp_cmf_90_low=tmp_cmf_90_low,
        tmp_cmf_90_up=tmp_cmf_90_up,
        acceptability_80=acceptability_80,
        acceptability_90=acceptability_90,
    )
