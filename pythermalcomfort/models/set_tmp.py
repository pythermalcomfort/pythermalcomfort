from __future__ import annotations

import warnings

import numpy as np

from pythermalcomfort.classes_input import NumericInput, SETInputs
from pythermalcomfort.classes_return import SET
from pythermalcomfort.models.two_nodes_gagge import two_nodes_gagge
from pythermalcomfort.utilities import Postures


def set_tmp(
    tdb: NumericInput,
    tr: NumericInput,
    v: NumericInput,
    rh: NumericInput,
    met: NumericInput,
    clo: NumericInput,
    wme: NumericInput = 0.0,
    body_surface_area: NumericInput = 1.8258,
    p_atm: NumericInput = 101325,
    position: str = Postures.standing.value,
    limit_inputs: bool | None = None,
    round_output: bool = True,
    calculate_ce: bool = False,
) -> SET:
    """Calculate the Standard Effective Temperature (SET).

    The SET is the
    temperature of a hypothetical isothermal environment at 50% (rh), <0.1 m/s
    (20 fpm) average air speed (v), and tr = tdb, in which the total heat loss
    from the skin of an imaginary occupant wearing clothing, standardized for
    the activity concerned is the same as that from a person in the actual
    environment with actual clothing and activity level. [Gagge1986]_

    Parameters
    ----------
    tdb : float or list of floats
        Dry bulb air temperature, [°C].
    tr : float or list of floats
        Mean radiant temperature, [°C].
    v : float or list of floats
        Air speed, [m/s].
    rh : float or list of floats
        Relative humidity, [%].
    met : float or list of floats
        Metabolic rate, [met].
    clo : float or list of floats
        Clothing insulation, [clo].
    wme : float or list of floats, optional
        External work, [met]. Defaults to 0.
    body_surface_area : float or list of floats, optional
        Body surface area, default value 1.8258 [m2]

        .. note::
            The body surface area can be calculated using the function
            :py:meth:`pythermalcomfort.utilities.body_surface_area`.

    p_atm : float or list of floats, optional
        Atmospheric pressure, default value 101325 [Pa]
    position : str, optional
        Select either "sitting" or "standing". Defaults to "standing".
    limit_inputs : bool, optional
        Deprecated, and has no effect. Passing it emits a ``DeprecationWarning``. It
        will be removed in version 4.11 or 5.0, whichever is released first.

        .. note::
            In version 4.8.1 and earlier, ``limit_inputs=True`` (the default)
            returned NaN outside 10 <= tdb [°C] <= 40, 10 <= tr [°C] <= 40,
            0 <= v [m/s] <= 2, 1 <= met [met] <= 4 and 0 <= clo [clo] <= 1.5. These ranges are the sensor
            measurement ranges of ASHRAE 55 Table 7-1 and the scope of that standard,
            not limits of the SET model, so they were removed (`#580
            <https://github.com/pythermalcomfort/pythermalcomfort/issues/580>`_).
    round_output : bool, optional
        If True, rounds output value. If False, it does not round it. Defaults to True.

    Returns
    -------
    SET
        A dataclass containing the Standard Effective Temperature. See :py:class:`~pythermalcomfort.classes_return.SET` for more details.
        To access the `set` value, use the corresponding attribute of the returned `SET` instance, e.g., `result.set`.

    Notes
    -----
    SET comes from the two-node model of Gagge et al. (1986) [Gagge1986]_, which the
    authors presented for hot or cold, dry or humid environments, at rest and during
    exercise. This function does not restrict inputs to the ASHRAE 55 ranges, so it
    can be used outdoors. For outdoor use:

    * `tr` must include absorbed short-wave solar radiation, because the model has no
      separate solar input. Derive it from a globe temperature with
      :py:func:`pythermalcomfort.environment.mean_radiant_tmp`, or estimate it with a
      radiation model.
    * The model simulates 60 minutes of exposure, starting from a thermally neutral
      person. SET describes the state after that hour, not after a longer exposure.
    * The model has no upper limit on body temperature. Under extreme heat loads it
      returns core temperatures that no person would survive, for example 47.8 °C at
      ``tdb=50, tr=90, v=0.1, rh=90, met=4, clo=0.5``. Check `t_core` from
      :py:func:`pythermalcomfort.models.two_nodes_gagge.two_nodes_gagge` before
      interpreting SET in such conditions.

    This exposure time is fixed, indoors and outdoors alike. The model advances the
    heat balance of the skin and of the core in one-minute time steps up to minute 60
    (the step counter starts at 1, so the temperatures are updated 59 times), and
    calculates SET at the end of that 1-hour exposure. It does not check that the
    result has converged, so SET is not a steady-state value unless the body reaches a
    steady state within the hour (`#179
    <https://github.com/pythermalcomfort/pythermalcomfort/issues/179>`_). For example,
    ``set_tmp(tdb=45, tr=45, v=1.1, rh=20, met=3, clo=0.2)`` gives a SET of 34.8 °C,
    while the core temperature of the simulated person is still rising from one step
    to the next.

    Examples
    --------
    .. code-block:: python

        from pythermalcomfort.models import set_tmp

        result = set_tmp(tdb=25, tr=25, v=0.1, rh=50, met=1.2, clo=0.5)
        print(result.set)  # 24.3

        result = set_tmp(tdb=[25, 25], tr=25, v=0.1, rh=50, met=1.2, clo=0.5)
        print(result.set)  # [24.3, 24.3]
    """
    if limit_inputs is not None:
        warnings.warn(
            "The 'limit_inputs' argument of set_tmp is deprecated and has no effect. "
            "set_tmp no longer returns NaN outside the ASHRAE 55 ranges, because they "
            "are not limits of the SET model (see issue #580). Remove the argument "
            "from your call: it will be removed in version 4.11 or 5.0, whichever "
            "is released first.",
            DeprecationWarning,
            stacklevel=2,
        )

    tdb = np.asarray(tdb)
    tr = np.asarray(tr)
    v = np.asarray(v)
    rh = np.asarray(rh)
    met = np.asarray(met)
    clo = np.asarray(clo)
    wme = np.asarray(wme)

    # Validate inputs using the SETInputs class
    SETInputs(
        tdb=tdb,
        tr=tr,
        v=v,
        rh=rh,
        met=met,
        clo=clo,
        wme=wme,
        body_surface_area=body_surface_area,
        p_atm=p_atm,
        position=position,
    )

    set_array = two_nodes_gagge(
        tdb=tdb,
        tr=tr,
        v=v,
        rh=rh,
        met=met,
        clo=clo,
        wme=wme,
        body_surface_area=body_surface_area,
        p_atm=p_atm,
        position=position,
        calculate_ce=calculate_ce,
        round_output=False,
    ).set

    if round_output:
        set_array = np.around(set_array, 1)

    return SET(set=set_array)
