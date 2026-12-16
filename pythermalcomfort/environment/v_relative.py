from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from pythermalcomfort.utilities import NumericInput


def v_relative(
    v: NumericInput,
    met: NumericInput,
) -> NDArray[np.float64]:
    """Estimates the relative air speed which combines the average air speed of the
    space plus the relative air speed caused by the body movement. The same equation is
    used in the ASHRAE 55:2023 and ISO 7730 [7730ISO2005]_ [7730ISO2025]_ standards.

    Parameters
    ----------
    v : float or list of floats
        air speed measured by the sensor, [m/s]
    met : float or list of floats
        metabolic rate, [met]

    Returns
    -------
    vr : float or list of floats
        relative air speed, [m/s]
    """
    v = np.asarray(v, dtype=np.float64)
    met = np.asarray(met, dtype=np.float64)
    return np.where(met > 1, np.around(v + _v_activity(met), 3), v)


def _v_activity(met: NumericInput) -> NDArray[np.float64]:
    """Activity-generated air speed Vag = 0.3 (met - 1) for met above 1, else 0, [m/s].

    ASHRAE 55-2023 Normative Appendix B. This is the only place the equation is
    written: :func:`v_relative` adds it to the average air speed and
    :func:`_v_average` subtracts it from the relative air speed.
    """
    met = np.asarray(met, dtype=np.float64)
    return np.where(met > 1, 0.3 * (met - 1), 0.0)


def _v_average(vr: NumericInput, met: NumericInput) -> NDArray[np.float64]:
    """Average air speed Va from the relative air speed, [m/s].

    The inverse of :func:`v_relative`, rounded to 3 decimals as :func:`v_relative` is,
    so that ``_v_average(v_relative(v, met), met)`` returns ``v``.
    """
    vr = np.asarray(vr, dtype=np.float64)
    return np.around(vr - _v_activity(met), 3)
