from __future__ import annotations

from collections.abc import Callable
from typing import cast

import numpy as np
from numba import float64, vectorize
from numpy.typing import NDArray

from pythermalcomfort._internal.validation import (
    HEAT_INDEX_RISK_CATEGORIES,
    _valid_range,
)
from pythermalcomfort.classes_input import HIInputs, NumericInput
from pythermalcomfort.classes_return import HI


def heat_index_rothfusz(
    tdb: NumericInput,
    rh: NumericInput,
    round_output: bool = True,
    limit_inputs: bool = True,
) -> HI:
    """Calculate the Heat Index (HI) in accordance with the Rothfusz (1990) model
    [Rothfusz1990]_.

    The equation is a multiple regression in air temperature and relative humidity that
    Rothfusz (1990) fitted to the apparent temperature table of Steadman (1979)
    [Steadman1979]_. It is not a physiological model, and it extrapolates when the
    inputs are beyond the range of that table. See the Notes for how this function
    differs from the procedure of the US National Weather Service (NWS).

    Parameters
    ----------
    tdb : float or list of floats
        Dry bulb air temperature, [°C].
    rh : float or list of floats
        Relative humidity, [%].
    round_output : bool, optional
        If True, rounds output value. If False, it does not round it. Defaults to True.
        Stress categories are always determined from the unrounded heat index.
    limit_inputs : bool, optional
        If True, limits the inputs to the standard applicability limits. Defaults to True.

        .. note::
            By default, if the inputs are outside the standard applicability limits the
            function returns NaN. If False returns heat index
            values even if input values are outside the applicability limits of the model.

            The applicability limit is tdb >= 27°C. This check on the air temperature
            is a simplification of the NWS rule, which is based on the heat index
            itself. See the Notes.

    Returns
    -------
    HI
        A dataclass containing the Heat Index. See :py:class:`~pythermalcomfort.classes_return.HI` for more details.
        To access the `hi` value, use the `hi` attribute of the returned `HI` instance, e.g., `result.hi`.

    Examples
    --------
    .. code-block:: python

        from pythermalcomfort.models import heat_index_rothfusz

        result = heat_index_rothfusz(tdb=29, rh=50)
        print(result.hi)  # 29.7
        print(result.stress_category)  # "caution"

    Notes
    -----
    This function differs from the `heat index procedure of the NWS
    <https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml>`_ in three ways.

    - **Where the regression applies.** The NWS first computes a simpler estimate of
      the heat index, averaged with the air temperature, and uses the Rothfusz
      regression only if that estimate is 80°F (26.7°C) or higher. Below that it
      reports the simpler estimate. This function
      checks the air temperature instead. With ``limit_inputs=True`` it returns NaN
      when ``tdb`` is below 27°C and the regression value otherwise. Near the
      threshold the two rules disagree in both directions. In warm and very humid air
      this function returns NaN where the NWS would use the regression, e.g.
      ``tdb=26.5`` and ``rh=100``. In warm and very dry air it returns the regression
      value where the NWS would use the simpler estimate, e.g. ``tdb=27`` and
      ``rh=5``. The simpler estimate is not implemented.
    - **Humidity adjustments.** The NWS subtracts an adjustment from the regression
      value when the relative humidity is below 13% and the air temperature is
      between 80 and 112°F (26.7 and 44.4°C), and adds one when the relative humidity
      is above 85% and the air temperature is between 80 and 87°F (26.7 and 30.6°C).
      This function applies neither. In those conditions it returns the unadjusted
      regression value.
    - **Upper limit.** The NWS states that the regression is not valid for
      temperatures and humidities beyond the range of the data that Steadman
      considered. This function has no upper limit and does not warn. For example,
      ``tdb=45`` and ``rh=80`` returns 115.6°C.

    The docs compare this function with
    :py:func:`~pythermalcomfort.models.heat_index_lu.heat_index_lu` and
    :py:func:`~pythermalcomfort.models.heat_index_schoen.heat_index_schoen`, see
    :ref:`heat-index-comparison`.
    """
    # Validate inputs using the HIInputs class
    HIInputs(
        tdb=tdb,
        rh=rh,
        round_output=round_output,
        limit_inputs=limit_inputs,
    )

    tdb = np.asarray(tdb)
    rh = np.asarray(rh)

    hi = _rothfusz_heat_index_optimized(tdb, rh)

    # heat index should only be calculated for temperatures at or above 27 °C
    if limit_inputs:
        tdb_valid = _valid_range(tdb, (27.0, np.inf))
        hi_valid = np.where(~np.isnan(tdb_valid), hi, np.nan)
    else:
        hi_valid = hi

    stress_category = HEAT_INDEX_RISK_CATEGORIES.map(hi_valid)

    if round_output:
        hi_valid = np.around(hi_valid, 1)

    return HI(hi=hi_valid, stress_category=stress_category)


@cast(
    Callable[
        [Callable[[float, float], float]],
        Callable[
            [
                float | NDArray[np.float64],
                float | NDArray[np.float64],
            ],
            np.float64 | NDArray[np.float64],
        ],
    ],
    vectorize(
        [
            float64(float64, float64),
        ],
        cache=True,
    ),
)
def _rothfusz_heat_index_optimized(tdb: float, rh: float) -> float:
    return (
        -8.784695
        + 1.61139411 * tdb
        + 2.338549 * rh
        - 0.14611605 * tdb * rh
        - 1.2308094e-2 * tdb**2
        - 1.6424828e-2 * rh**2
        + 2.211732e-3 * tdb**2 * rh
        + 7.2546e-4 * tdb * rh**2
        - 3.582e-6 * tdb**2 * rh**2
    )
