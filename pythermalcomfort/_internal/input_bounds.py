"""Sanity bounds of every numeric input (#574).

A value outside these bounds cannot be a real measurement: it is a typo, a wrong unit
(kelvin for °C, cm for m, hPa for Pa) or the result of an upstream bug. The input
classes raise ``ValueError`` for it whatever ``limit_inputs`` is. These bounds are far
wider than the applicability limits of any model, which still return NaN when
``limit_inputs=True``.

This module is the only place where the bounds live, so that the table can move to the
shared limits file of #383.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

_IP = "IP"


@dataclass(frozen=True)
class _Bounds:
    """Range of values an input can physically take.

    Attributes
    ----------
    label : str
        What the input is, used in the error message.
    lower, upper : float
        Limits in SI units, or in the unit given by ``unit``.
    unit : str
        Unit of the limits, used in the error message.
    lower_inclusive : bool
        Whether the lower limit itself is accepted. The upper limit always is.
    quantity : str, optional
        ``"temperature"`` or ``"speed"``: the limits are converted to °F or fps when
        the input class receives ``units="IP"``.
    """

    label: str
    lower: float
    upper: float
    unit: str = ""
    lower_inclusive: bool = True
    quantity: str | None = None

    def in_units(self, units: str) -> _Bounds:
        """Return these bounds expressed in the given unit system."""
        if units != _IP or self.quantity is None:
            return self
        if self.quantity == "temperature":
            return replace(
                self,
                lower=self.lower * 9 / 5 + 32,
                upper=self.upper * 9 / 5 + 32,
                unit="°F",
                quantity=None,
            )
        # speed, with the factor that utilities.units_converter uses
        return replace(
            self,
            lower=self.lower * 3.281,
            upper=self.upper * 3.281,
            unit="fps",
            quantity=None,
        )

    def describe(self) -> str:
        """Return the range in words, e.g. ``above 0 and at most 30 met``."""
        if math.isinf(self.lower) and math.isinf(self.upper):
            return "finite"
        unit = f" {self.unit}" if self.unit else ""
        if self.lower_inclusive:
            return f"between {self.lower:g} and {self.upper:g}{unit}"
        return f"above {self.lower:g} and at most {self.upper:g}{unit}"


def _temperature(label: str, lower: float, upper: float) -> _Bounds:
    return _Bounds(label, lower, upper, unit="°C", quantity="temperature")


def _speed(label: str, upper: float) -> _Bounds:
    return _Bounds(label, 0, upper, unit="m/s", quantity="speed")


def _fraction(label: str) -> _Bounds:
    return _Bounds(label, 0, 1)


# Bounds by input name. Federico set those of the air temperature on 18 Dec 2026:
# a value in kelvin raises, and the coldest weather on Earth, about -89 °C, passes.
# Every other row is a proposal that he has not approved yet (#574).
INPUT_BOUNDS: dict[str, _Bounds] = {
    # temperatures
    "tdb": _temperature("Dry bulb air temperature", lower=-100, upper=100),
    "tout": _temperature("Outdoor air temperature", lower=-100, upper=100),
    "t_running_mean": _temperature(
        "Running mean outdoor temperature", lower=-100, upper=100
    ),
    "twb": _temperature("Wet bulb temperature", lower=-100, upper=100),
    "wbgt": _temperature("Wet bulb globe temperature", lower=-100, upper=100),
    # radiant and globe temperatures are far above the air temperature in direct sun
    # or near a furnace, and below it under a clear polar night sky
    "tr": _temperature("Mean radiant temperature", lower=-150, upper=200),
    "tg": _temperature("Globe temperature", lower=-150, upper=200),
    # body temperatures
    "t_re": _temperature("Rectal temperature", lower=0, upper=50),
    "t_sk": _temperature("Mean skin temperature", lower=0, upper=50),
    "vertical_tmp_grad": _Bounds("Vertical temperature gradient", -50, 50, "°C/m"),
    # air and walking speeds; the strongest tornado winds are about 135 m/s
    "v": _speed("Air speed", 150),
    "vr": _speed("Relative air speed", 150),
    "v_ankle": _speed("Air speed at the ankles", 150),
    "v_z1": _Bounds("Wind speed", 0, 150, "m/s"),
    "walk_sp": _Bounds("Walking speed", 0, 15, "m/s"),
    # humidity and pressure
    "rh": _Bounds("Relative humidity", 0, 100, "%"),
    "vapor_pressure": _Bounds("Vapor pressure", 0, 760, "torr"),
    "p_atm": _Bounds("Atmospheric pressure", 10_000, 200_000, "Pa"),
    # person
    "met": _Bounds("Metabolic rate", 0, 30, "met", lower_inclusive=False),
    "wme": _Bounds("External work", -30, 30, "met"),
    "clo": _Bounds("Clothing insulation", 0, 10, "clo"),
    "age": _Bounds("Age", 0, 130, "years"),
    "weight": _Bounds("Body weight", 0, 1000, "kg", lower_inclusive=False),
    "height": _Bounds("Body height", 0, 3, "m", lower_inclusive=False),
    "body_surface_area": _Bounds(
        "Body surface area", 0, 5, "m2", lower_inclusive=False
    ),
    "max_skin_blood_flow": _Bounds("Maximum skin blood flow", 0, 500, "kg/h/m2"),
    "max_sweating": _Bounds("Maximum sweat rate", 0, 5000, "mL/h/m2"),
    "w_max": _fraction("Maximum skin wettedness"),
    "thickness_quilt": _Bounds("Quilt thickness", 0, 50, "cm"),
    "p": _Bounds(
        "Air permeability of clothing", 0, 10_000, "l/(m2 s)", lower_inclusive=False
    ),
    # radiation and solar geometry
    "q": _Bounds("Net radiation absorbed", -500, 1500, "W/m2"),
    "sol_radiation_dir": _Bounds("Direct-beam solar radiation", 0, 1500, "W/m2"),
    "sol_radiation_global": _Bounds("Global solar radiation", 0, 2000, "W/m2"),
    # solar_gain returns NaN, with a warning, for an angle outside its lookup table
    # (0 to 90 and 0 to 180), so only more than a full turn is rejected here
    "sol_altitude": _Bounds("Solar altitude", -360, 360, "deg"),
    "sharp": _Bounds("Solar horizontal angle", -360, 360, "deg"),
    "sol_transmittance": _fraction("Solar transmittance"),
    "f_svv": _fraction("Sky-vault view fraction"),
    "f_bes": _fraction("Fraction of body surface exposed to sun"),
    "asw": _fraction("Short-wave absorptivity"),
    "floor_reflectance": _fraction("Floor reflectance"),
    # logarithmic wind profile
    "z0": _Bounds("Surface roughness length", 0, 10, "m", lower_inclusive=False),
    "z1": _Bounds("Reference height", 0, 10_000, "m", lower_inclusive=False),
    "z2": _Bounds("Target height", 0, 10_000, "m", lower_inclusive=False),
    "d": _Bounds("Zero-plane displacement height", 0, 1000, "m"),
    # model coefficients are not physical quantities: they only have to be finite
    "a_coefficient": _Bounds("Adaptive coefficient", -math.inf, math.inf),
    "e_coefficient": _Bounds("Expectancy factor", -math.inf, math.inf),
}

# Input classes that give a name another unit than the table above does.
INPUT_BOUNDS_OVERRIDES: dict[tuple[str, str], _Bounds] = {
    # pet_steady takes the atmospheric pressure in hPa
    ("PETSteadyInputs", "p_atm"): _Bounds("Atmospheric pressure", 100, 2000, "hPa"),
    # wind_chill_temperature takes the wind speed in km/h
    ("WCTInputs", "v"): _Bounds("Wind speed", 0, 540, "km/h"),
    # work_capacity_iso and work_capacity_niosh take the metabolic rate in W
    ("WorkCapacityStandardsInputs", "met"): _Bounds("Metabolic rate", 0, 2500, "W"),
}


def _bounds_for(class_name: str, name: str) -> _Bounds | None:
    """Return the bounds of input ``name`` in the given input class, if it has any."""
    override = INPUT_BOUNDS_OVERRIDES.get((class_name, name))
    return override if override is not None else INPUT_BOUNDS.get(name)


def _outside(value: Any, bounds: _Bounds) -> Any:
    """Return True where ``value`` is outside ``bounds``.

    NaN compares as inside.
    """
    below = value < bounds.lower if bounds.lower_inclusive else value <= bounds.lower
    return below | (value > bounds.upper)


def _check_bounds(name: str, value: Any, bounds: _Bounds) -> None:
    """Raise ``ValueError`` if ``value`` holds an infinite or out-of-bounds number.

    NaN marks a missing value and passes, so that the model can return NaN for that
    point. A value that is not numeric is left for the model to report.
    """
    if isinstance(value, (bool, np.bool_)):
        # False stands for "not given" in a few inputs, such as w_max
        return
    if isinstance(value, (int, float)):
        # fast path for the common scalar call
        inside = bounds.lower < value <= bounds.upper or (
            bounds.lower_inclusive and value == bounds.lower
        )
        # value != value is True only for NaN, and does not overflow for a huge int
        if value != value or (inside and abs(value) != math.inf):
            return
    try:
        arr = np.asarray(value, dtype=float)
    except OverflowError:
        # an int too large for a float
        arr = np.asarray(math.inf)
    except (TypeError, ValueError):
        return
    wrong = np.isinf(arr) | _outside(value=arr, bounds=bounds)
    if not wrong.any():
        return

    # report the first offending element
    first = float(arr[wrong].flat[0])
    if math.isinf(first):
        msg = (
            f"{bounds.label} ({name}) must not be infinite. An infinite value "
            "usually comes from a bug upstream, such as a division by zero. Use NaN "
            "for a missing value."
        )
    else:
        msg = (
            f"{bounds.label} ({name}) must be {bounds.describe()}, got {first!r}. "
            "No real measurement is outside this range, so check the unit of the "
            "value. This check does not depend on limit_inputs."
        )
    raise ValueError(msg)
