from __future__ import annotations

import numpy as np

from pythermalcomfort.classes_input import MeanRadiantTmpSurfacesInputs, NumericInput
from pythermalcomfort.classes_return import MeanRadiantTmpSurfaces
from pythermalcomfort.utilities import Units, c_to_k, units_converter


def mean_radiant_tmp_surfaces(
    t_surfaces: NumericInput,
    view_factors: NumericInput,
    units: str = Units.SI.value,
    round_output: bool = True,
) -> MeanRadiantTmpSurfaces:
    """Calculate the mean radiant temperature from the temperatures of the surrounding
    surfaces and the view factors between the person and each surface [7726ISO1998]_.

    The mean radiant temperature is the uniform temperature of an imaginary enclosure
    in which a person would exchange the same amount of radiant heat as in the actual
    enclosure. When the surfaces of the enclosure are treated as black, it
    is given by:

    .. math::
        \\bar{T}_r^4 = \\sum_{i=1}^{N} F_{p-i} \\, T_i^4

    where:

    - :math:`\\bar{T}_r` is the mean radiant temperature, [K]
    - :math:`T_i` is the temperature of surface :math:`i`, [K]
    - :math:`F_{p-i}` is the view factor (angle factor) between the person and
      surface :math:`i`
    - :math:`N` is the number of surfaces, whose view factors sum to 1

    .. note::
        The equation treats every surface as a black body, so it ignores the radiation
        that the surfaces reflect. This is a common assumption for the surfaces of a
        room, because most building materials have a high emissivity. It does not hold
        for surfaces with a low emissivity, such as polished metal.
        The function does not calculate the view factors and does not account for
        solar radiation. See :py:func:`~pythermalcomfort.models.solar_gain.solar_gain`
        for the effect of solar radiation on a person, and
        :py:func:`~pythermalcomfort.environment.mean_radiant_tmp` to estimate the mean
        radiant temperature from a globe temperature measurement.

    Parameters
    ----------
    t_surfaces : list of floats or list of lists of floats
        Temperature of each surface, [°C] in [°F] if `units` = 'IP'. Pass one value
        per surface to calculate one mean radiant temperature. To calculate several
        points at once, pass a two-dimensional input with one row per point and one
        column per surface.
    view_factors : list of floats or list of lists of floats
        View factor between the person and each surface, in the same order as
        `t_surfaces`, [-]. Each value must be between 0 and 1, and the view factors of
        each point must sum to 1, within a tolerance of 0.001. The function does not
        rescale them. `view_factors` can have one row per point, or a single row that
        is used for every row of `t_surfaces`.
    units : str, optional
        Select the SI (International System of Units) or the IP (Imperial Units)
        system. Supported values are 'SI' and 'IP'. Defaults to 'SI'.
    round_output : bool, optional
        If True, rounds output value. If False, it does not round it. Defaults to True.

    Returns
    -------
    MeanRadiantTmpSurfaces
        A dataclass containing the mean radiant temperature. See
        :py:class:`~pythermalcomfort.classes_return.MeanRadiantTmpSurfaces` for more
        details. To access the `tr` value, use the `tr` attribute of the returned
        `MeanRadiantTmpSurfaces` instance, e.g., `result.tr`.

    Raises
    ------
    TypeError
        If `t_surfaces` or `view_factors` is not numeric, or if the rows of a
        two-dimensional input have different lengths.
    ValueError
        If the two inputs do not have the same number of surfaces, if a value is
        infinite, if a surface temperature is at or below absolute zero, if a view
        factor is outside the range 0 to 1, or if the view factors of a point do not
        sum to 1.

    Notes
    -----
    A NaN in `t_surfaces` or `view_factors` does not raise an error. The function
    returns NaN for the point that contains it.

    Examples
    --------
    .. code-block:: python

        from pythermalcomfort.environment import mean_radiant_tmp_surfaces

        # a room with a cold window, three walls at room temperature and a warm ceiling
        result = mean_radiant_tmp_surfaces(
            t_surfaces=[12.0, 21.0, 21.0, 21.0, 26.0, 20.0],
            view_factors=[0.15, 0.2, 0.15, 0.15, 0.15, 0.2],
        )
        print(result.tr)  # 20.3

        # two positions in the same room, the first one closer to the window
        result = mean_radiant_tmp_surfaces(
            t_surfaces=[12.0, 21.0, 26.0],
            view_factors=[[0.3, 0.5, 0.2], [0.1, 0.7, 0.2]],
        )
        print(result.tr)  # [19.4, 21.2]
    """
    MeanRadiantTmpSurfacesInputs(
        t_surfaces=t_surfaces,
        view_factors=view_factors,
        units=units,
        round_output=round_output,
    )

    t_surfaces = np.asarray(t_surfaces, dtype=float)
    view_factors = np.asarray(view_factors, dtype=float)
    is_ip = str(getattr(units, "value", units)).upper() == Units.IP.value

    if is_ip:
        t_surfaces = units_converter(tmp=t_surfaces, from_units=Units.IP.value)[0]

    # the last axis runs over the surfaces
    tr = (
        np.power(
            np.sum(view_factors * np.power(t_surfaces + c_to_k, 4), axis=-1),
            0.25,
        )
        - c_to_k
    )

    if is_ip:
        tr = units_converter(tmp=tr, from_units=Units.SI.value)[0]

    if round_output:
        tr = np.round(tr, 1)

    return MeanRadiantTmpSurfaces(tr=tr)
