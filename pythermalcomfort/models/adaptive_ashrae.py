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

    Notes
    -----
    At elevated air speed the upper limits are raised by a cooling effect of 1.2 °C
    for 0.6 <= v < 0.9 m/s, 1.8 °C for 0.9 <= v < 1.2 m/s and 2.2 °C for v >= 1.2 m/s.
    The cooling effect is added to a band's upper limit only where both of the
    following hold:

    * the operative temperature of the room is 25 °C or more, and
    * that band's upper limit without the cooling effect (``tmp_cmf + 3.5`` for the
      80 % band, ``tmp_cmf + 2.5`` for the 90 % band) is 25 °C or more.

    The 80 % upper limit therefore steps up at a running mean temperature of
    3.7 / 0.31 = 11.9 °C and the 90 % upper limit at 4.7 / 0.31 = 15.2 °C, which is
    where :py:class:`~pythermalcomfort.plots.matplotlib.AdaptivePlot` draws the
    steps. Between those two temperatures only the 80 % upper limit is raised.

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

        # At elevated air speed the cooling effect raises only the upper limits that
        # are 25 °C or more without it: here the 80 % limit (25.3 °C), not the 90 %
        # limit (24.3 °C).
        results = adaptive_ashrae(tdb=26, tr=26, t_running_mean=13, v=0.6)
        print(results.tmp_cmf_80_up, results.tmp_cmf_90_up)
        # 26.5 24.3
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
    # The cooling effect raises a band's upper limit only where that band's own base
    # upper limit is 25 °C or more, on top of the room gate (to >= 25 °C) that
    # adaptive_cooling_effect applies. This is where AdaptivePlot draws the step (#486).
    tmp_cmf_80_up = t_cmf + 3.5
    tmp_cmf_90_up = t_cmf + 2.5
    tmp_cmf_80_up = tmp_cmf_80_up + np.where(tmp_cmf_80_up >= 25.0, ce, 0.0)
    tmp_cmf_90_up = tmp_cmf_90_up + np.where(tmp_cmf_90_up >= 25.0, ce, 0.0)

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
