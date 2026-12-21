from __future__ import annotations

import numpy as np

from pythermalcomfort.classes_input import NumericInput, WCTInputs
from pythermalcomfort.classes_return import WCT


def wind_chill_temperature(
    tdb: NumericInput,
    v: NumericInput,
    round_output: bool = True,
) -> WCT:
    """Calculate the Wind Chill Temperature (`WCT`_).

    The function uses Equation 3.1b of the report FCM-R19-2003 of the US Office of the
    Federal Coordinator for Meteorology (OFCM), "Report on Wind Chill Temperature and
    Extreme Heat Indices" (2003). This is the Wind Chill Temperature Index that the US
    National Weather Service (NWS) implemented on November 1, 2001. According to the
    `NWS`_, "The Wind Chill Temperature is defined only for temperatures at or below
    50°F and wind speeds above 3 mph", which is about 10 °C and 4.8 km/h.

    .. warning::
        The function does not check that the inputs are inside this range, and it
        also returns a value for inputs outside it. For example,
        ``wind_chill_temperature(tdb=30, v=0).wct`` is 31.8.

    We validated the implementation of this model by comparing the results with the Wind Chill
    Temperature Calculator on `Calculator.net`_

    .. _WCT: https://en.wikipedia.org/wiki/Wind_chill#North_American_and_United_Kingdom_wind_chill_index
    .. _NWS: https://www.weather.gov/safety/cold-wind-chill-chart
    .. _Calculator.net: https://www.calculator.net/wind-chill-calculator.html

    Parameters
    ----------
    tdb : float or list of floats
        Dry bulb air temperature, [°C].
    v : float or list of floats
        Wind speed 10m above ground level, [km/h].
    round_output : bool, optional
        If True, rounds output value. If False, it does not round it. Defaults to True.

    Returns
    -------
    WCT
        A dataclass containing the Wind Chill Temperature. See :py:class:`~pythermalcomfort.classes_return.WCT` for more details.
        To access the `wct` value, use the `wct` attribute of the returned `WCT` instance, e.g., `result.wct`.

    Examples
    --------
    .. code-block:: python

        from pythermalcomfort.models import wind_chill_temperature

        result = wind_chill_temperature(tdb=-5, v=5.5)
        print(result.wct)  # -7.5

        result = wind_chill_temperature(tdb=[-5, -10], v=[5.5, 10], round_output=True)
        print(result.wct)  # [-7.5, -15.3]
    """
    # Validate inputs using the WCTInputs class
    WCTInputs(
        tdb=tdb,
        v=v,
        round_output=round_output,
    )

    tdb = np.asarray(tdb)
    v = np.asarray(v)

    _wct = 13.12 + 0.6215 * tdb - 11.37 * v**0.16 + 0.3965 * tdb * v**0.16

    if round_output:
        _wct = np.around(_wct, 1)

    return WCT(wct=_wct)
