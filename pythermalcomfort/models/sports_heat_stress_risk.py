from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from pythermalcomfort._internal.validation import validate_type
from pythermalcomfort.classes_input import NumericInput, SportsHeatStressInputs
from pythermalcomfort.classes_return import SportsHeatStressRisk
from pythermalcomfort.models.phs import (
    _MODEL_2023,
    _POSTURE_STANDING,
    _phs_optimized_scalar,
)
from pythermalcomfort.utilities import met_to_w_m2

# Fixed PHS inputs used by the threshold solvers. These mirror the values that
# ``phs()`` would use when called with ``posture="standing"``, ``acclimatized=100``,
# ``i_mst=0.4`` and the default ISO 7933:2023 model, so the private scalar kernel can be
# called directly without the validation and parallel array dispatch overhead of
# ``phs()``. ``test_phs_scalar_matches_public_phs`` guards against drift.
_PHS_FIXED_INPUTS = {
    "drink": 1,
    "acclimatized": 100,
    "weight": 75,
    "i_mst": 0.4,
    "a_p": 0.54,
    "height": 1.8,
    "walk_sp": 0,
    "theta": 0,
    "f_r": 0.42,
    "t_sk": 34.1,
    "t_cr": 36.8,
    "t_re": 36.8,
    "t_cr_eq": 36.8,
    "t_sk_t_cr_wg": 0.3,
    "evap_load_wm2_min": 0.0,
    "sweat_rate_watt": 0.0,
    "model_code": _MODEL_2023,
}
_PHS_IDX_T_CR = 2
_PHS_IDX_SWEAT_LOSS_G = 7


def _phs_scalar(
    tdb: float, tr: float, rh: float, vr: float, sport: _SportsValues
) -> tuple[float, ...]:
    """Run the PHS scalar kernel for a single condition.

    Equivalent to ``phs(..., posture="standing", acclimatized=100, i_mst=0.4,
    limit_inputs=False, round_output=False)`` but skips input validation and the
    parallel array wrapper, which dominate the runtime for a single condition. Used
    by the ``brentq`` objectives in ``_calc_risk_single_value``, which call PHS many
    times per condition.

    Parameters
    ----------
    tdb : float
        Dry bulb air temperature, [°C].
    tr : float
        Mean radiant temperature, [°C].
    rh : float
        Relative humidity, [%].
    vr : float
        Relative air speed, [m/s].
    sport : _SportsValues
        Sport-specific parameters; ``met``, ``clo`` and ``duration`` are used.

    Returns
    -------
    tuple of float
        The raw 11-element tuple returned by ``_phs_optimized_scalar``. Index with
        ``_PHS_IDX_T_CR`` / ``_PHS_IDX_SWEAT_LOSS_G``.
    """
    p_a = 0.6105 * math.exp(17.27 * tdb / (tdb + 237.3)) * rh / 100
    return _phs_optimized_scalar(
        tdb=tdb,
        tr=tr,
        v=vr,
        p_a=p_a,
        met=sport.met * met_to_w_m2,
        clo=sport.clo,
        posture_code=_POSTURE_STANDING,
        wme=0.0,
        duration=sport.duration,
        **_PHS_FIXED_INPUTS,
    )


@dataclass(frozen=True)
class _SportsValues:
    """Class to hold sport values.

    Instances are frozen, so ``Sports.RUNNING.clo = 1.0`` raises
    ``dataclasses.FrozenInstanceError`` instead of changing the preset for every
    later call. Use ``dataclasses.replace(Sports.RUNNING, clo=1.0)`` to get a
    modified copy.
    """

    clo: float
    met: float
    vr: float
    duration: int

    def __post_init__(self):
        validate_type(value=self.clo, name="clo", allowed_types=(int, float))
        validate_type(value=self.met, name="met", allowed_types=(int, float))
        validate_type(value=self.vr, name="vr", allowed_types=(int, float))
        validate_type(value=self.duration, name="duration", allowed_types=(int,))

        if self.clo <= 0:
            msg = f"clo must be a positive number > 0, got {self.clo}"
            raise ValueError(msg)
        if self.met <= 0:
            msg = f"met must be a positive number > 0, got {self.met}"
            raise ValueError(msg)
        if self.vr <= 0:
            msg = f"vr must be a positive number > 0, got {self.vr}"
            raise ValueError(msg)
        if self.duration < 0:
            msg = f"duration must be a non-negative integer >= 0, got {self.duration}"
            raise ValueError(msg)


@dataclass(frozen=True)
class Sports:
    """Namespace of predefined sport values.

    Use attributes like ``Sports.RUNNING`` to obtain a ``_SportsValues`` instance.
    Attributes are class-level constants, not instance fields. Each preset is a
    frozen ``_SportsValues``, so its ``clo``, ``met``, ``vr`` and ``duration`` cannot
    be changed. The frozen decorator on ``Sports`` itself does not stop a class
    attribute from being rebound, so ``Sports.RUNNING = ...`` still succeeds. Do not
    do this, because it changes the preset for all later code in the session.
    """

    ABSEILING = _SportsValues(clo=0.6, met=6.0, vr=0.5, duration=120)
    ARCHERY = _SportsValues(clo=0.75, met=4.5, vr=0.5, duration=180)
    AUSTRALIAN_FOOTBALL = _SportsValues(clo=0.47, met=7.5, vr=0.75, duration=45)
    BASEBALL = _SportsValues(clo=0.7, met=6.0, vr=0.75, duration=120)
    BASKETBALL = _SportsValues(clo=0.37, met=7.5, vr=0.75, duration=45)
    BOWLS = _SportsValues(clo=0.5, met=5.0, vr=0.5, duration=180)
    CANOEING = _SportsValues(clo=0.6, met=7.5, vr=2.0, duration=60)
    CRICKET = _SportsValues(clo=0.7, met=6.0, vr=0.75, duration=120)
    CROQUET = _SportsValues(clo=0.7, met=4.5, vr=0.5, duration=90)
    CYCLING = _SportsValues(clo=0.4, met=7.0, vr=3.0, duration=60)
    EQUESTRIAN = _SportsValues(clo=0.9, met=7.4, vr=3.0, duration=60)
    FIELD_ATHLETICS = _SportsValues(clo=0.3, met=7.0, vr=1.0, duration=60)
    FIELD_HOCKEY = _SportsValues(clo=0.6, met=7.4, vr=0.75, duration=45)
    FISHING = _SportsValues(clo=0.9, met=4.0, vr=0.5, duration=180)
    GOLF = _SportsValues(clo=0.5, met=5.0, vr=0.5, duration=180)
    HORSEBACK = _SportsValues(clo=0.9, met=7.4, vr=3.0, duration=60)
    KAYAKING = _SportsValues(clo=0.6, met=7.5, vr=2.0, duration=60)
    RUNNING = _SportsValues(clo=0.37, met=7.5, vr=2.0, duration=60)
    MTB = _SportsValues(clo=0.55, met=7.5, vr=3.0, duration=60)
    NETBALL = _SportsValues(clo=0.37, met=7.5, vr=0.75, duration=45)
    OZTAG = _SportsValues(clo=0.4, met=7.5, vr=0.75, duration=45)
    PICKLEBALL = _SportsValues(clo=0.4, met=6.5, vr=0.5, duration=60)
    CLIMBING = _SportsValues(clo=0.6, met=7.5, vr=1.0, duration=45)
    ROWING = _SportsValues(clo=0.4, met=7.5, vr=2.0, duration=60)
    RUGBY_LEAGUE = _SportsValues(clo=0.47, met=7.5, vr=0.75, duration=45)
    RUGBY_UNION = _SportsValues(clo=0.47, met=7.5, vr=0.75, duration=45)
    SAILING = _SportsValues(clo=1.0, met=6.5, vr=2.0, duration=180)
    SHOOTING = _SportsValues(clo=0.6, met=5.0, vr=0.5, duration=120)
    SOCCER = _SportsValues(clo=0.47, met=7.5, vr=1.0, duration=45)
    SOFTBALL = _SportsValues(clo=0.9, met=6.1, vr=1.0, duration=120)
    TENNIS = _SportsValues(clo=0.4, met=7.0, vr=0.75, duration=60)
    TOUCH = _SportsValues(clo=0.4, met=7.5, vr=0.75, duration=45)
    VOLLEYBALL = _SportsValues(clo=0.37, met=6.8, vr=0.75, duration=60)
    WALKING = _SportsValues(clo=0.5, met=5.0, vr=0.5, duration=180)


def sports_heat_stress_risk(
    tdb: NumericInput | np.ndarray,
    tr: NumericInput | np.ndarray,
    rh: NumericInput | np.ndarray,
    vr: NumericInput | np.ndarray,
    sport: _SportsValues,
    round_output: bool = True,
) -> SportsHeatStressRisk:
    """Calculate sports heat stress risk levels based on environmental conditions and
    sport-specific parameters.

    This function assesses heat stress risk for athletes during outdoor sports by
    combining environmental conditions with sport-specific metabolic rates and clothing
    insulation. It uses the Predicted Heat Strain (PHS) model to determine threshold
    temperatures for different risk categories (Low, Medium, High, Extreme). The method
    is based on the Sports Medicine Australia heat policy framework [SportsHeatStress2025]_,
    with detailed guidelines [SportsHeatPolicy2025]_ and an online implementation available
    at the Sports Heat Tool [SportsHeatTool]_.

    Parameters
    ----------
    tdb : float or list of float
        Dry bulb air temperature [°C].
    tr : float or list of float
        Mean radiant temperature [°C].
    rh : float or list of float
        Relative humidity [%].
    vr : float or list of float
        Relative air speed [m/s]. If the input ``vr``
        is lower than the minimum relative air speed defined for the selected
        sport (``sport.vr``), then ``sport.vr`` will be used for the calculation.
    sport : _SportsValues
        Sport-specific activity dataclass with fields ``clo`` (clothing insulation),
        ``met`` (metabolic rate), ``vr`` (minimum relative air speed),
        and ``duration`` (activity duration). Use one of the predefined entries from
        the :py:class:`Sports` class, e.g., ``Sports.RUNNING``, ``Sports.SOCCER``,
        ``Sports.TENNIS``, etc.
    round_output : bool, optional
        If True, the temperature where the extreme risk level starts and the three
        returned thresholds are rounded to one decimal place, and the risk level is
        rounded down to one decimal place. If False, none of them is rounded, so
        ``recommendation`` can differ from the rounded call where ``tdb`` lies between
        the unrounded and the rounded ``t_extreme``. Defaults to True.

    Returns
    -------
    SportsHeatStressRisk
        A dataclass containing the heat stress risk assessment results.
        See :py:class:`~pythermalcomfort.classes_return.SportsHeatStressRisk` for
        more details. To access individual values, use the corresponding attributes
        of the returned instance, e.g., ``result.risk_level_interpolated``.
        A point where ``tdb``, ``tr``, ``rh`` or ``vr`` is NaN returns NaN for every
        output, including ``recommendation``, and the other points of an
        array are still calculated.

    Raises
    ------
    ValueError
        If the risk level could not be determined due to NaN thresholds or if the internal
        solver fails to produce thresholds that allow a risk determination.
    TypeError
        If sport is not a valid _SportsValues instance, or round_output is not a
        boolean.

    Examples
    --------
    .. code-block:: python

        from pythermalcomfort.models.sports_heat_stress_risk import (
            sports_heat_stress_risk,
            Sports,
        )

        # Example 1: Single condition for running
        result = sports_heat_stress_risk(
            tdb=35, tr=35, rh=40, vr=2.0, sport=Sports.RUNNING
        )
        print(result.risk_level_interpolated)  # 2.1 (Medium risk)
        print(result.t_medium)  # 34.5 (Temperature threshold for medium risk)
        print(result.t_high)  # 39.0 (Temperature threshold for high risk)
        print(result.t_extreme)  # 41.6 (Temperature threshold for extreme risk)
        print(
            result.recommendation
        )  # "Increase frequency and/or duration of rest breaks"

        # Example 2: Array inputs for multiple conditions
        result = sports_heat_stress_risk(
            tdb=[30, 35, 40],
            tr=[30, 35, 40],
            rh=[50, 50, 50],
            vr=[1.0, 1.0, 1.5],
            sport=Sports.SOCCER,
        )
        print(result.risk_level_interpolated)  # Array of risk levels

        # Example 3: vr clamping — input vr (0.5 m/s) is below Sports.RUNNING.vr
        # (2.0 m/s), so the calculation uses sport.vr=2.0 m/s as the effective wind speed.
        result_clamped = sports_heat_stress_risk(
            tdb=35, tr=35, rh=40, vr=0.5, sport=Sports.RUNNING
        )
        # Because vr is clamped to 2.0 m/s (same as Example 1), the output matches:
        print(result_clamped.risk_level_interpolated)  # same as Example 1
        print(result_clamped.t_medium)  # same as Example 1

        # Example 4: Different sports
        result_tennis = sports_heat_stress_risk(
            tdb=33, tr=70, rh=60, vr=0.75, sport=Sports.TENNIS
        )
        result_cycling = sports_heat_stress_risk(
            tdb=33, tr=70, rh=60, vr=3.0, sport=Sports.CYCLING
        )

        # Example 5: unrounded outputs, e.g. to draw the risk levels on a chart
        result_unrounded = sports_heat_stress_risk(
            tdb=35, tr=35, rh=40, vr=2.0, sport=Sports.RUNNING, round_output=False
        )
    """

    # Validate inputs using the input dataclass
    inputs = SportsHeatStressInputs(
        tdb=tdb, tr=tr, rh=rh, vr=vr, sport=sport, round_output=round_output
    )

    # Convert to numpy arrays for vectorized calculation
    tdb = np.asarray(inputs.tdb, dtype=float)
    tr = np.asarray(inputs.tr, dtype=float)
    rh = np.asarray(inputs.rh, dtype=float)
    vr = np.asarray(inputs.vr, dtype=float)
    vr_effective = np.maximum(vr, sport.vr)

    # Vectorize the calculation function to handle arrays
    # Returns (risk_level_interpolated, t_medium, t_high, t_extreme, recommendation) for each input
    vectorized_calc = np.vectorize(
        _calc_risk_single_value, otypes=[float, float, float, float, object]
    )
    risk_levels, t_mediums, t_highs, t_extremes, recommendations = vectorized_calc(
        tdb=tdb, tr=tr, rh=rh, vr=vr_effective, sport=sport, round_output=round_output
    )

    return SportsHeatStressRisk(
        risk_level_interpolated=risk_levels,
        t_medium=t_mediums,
        t_high=t_highs,
        t_extreme=t_extremes,
        recommendation=recommendations,
    )


def _calc_risk_single_value(
    tdb: float,
    tr: float,
    rh: float,
    vr: float,
    sport: _SportsValues,
    round_output: bool = True,
) -> tuple[float, float, float, float, str]:
    """Calculate the risk level and threshold temperatures for a single set of inputs.

    Parameters
    ----------
    tdb : float
        Dry bulb air temperature, [°C].
    tr : float
        Mean radiant temperature, [°C].
    rh : float
        Relative humidity, [%].
    vr : float
        Relative air speed, [m/s].
    sport : _SportsValues
        Sport-specific parameters (clo, met, vr, duration).
    round_output : bool, optional
        If False, no value is rounded. Defaults to True.

    Returns
    -------
    tuple of (float, float, float, float, str)
        Tuple containing (risk_level_interpolated, t_medium, t_high, t_extreme, recommendation).
        Every element is NaN when an input is NaN or infinite.
    """
    if not all(math.isfinite(x) for x in (tdb, tr, rh, vr)):
        return (math.nan, math.nan, math.nan, math.nan, math.nan)

    # set the max and min thresholds for the risk levels
    sweat_loss_g = 850  # 850 g per 45 minutes

    max_t_low = 34.5  # maximum tdb for low risk
    max_t_medium = 39  # maximum tdb for medium risk
    max_t_high = 43.5  # maximum tdb for high risk
    # risk 4.9 is reached exactly 5°C above the humidity-dependent extreme threshold
    t_upper_extreme_delta = 5.0
    min_t_low = 21  # minimum tdb for low risk
    min_t_medium = 23  # minimum tdb for medium risk
    min_t_high = 25  # minimum tdb for high risk
    min_t_extreme = 26  # minimum tdb for extreme risk

    t_cr_extreme = 40  # core temperature for extreme risk

    if tdb < min_t_medium:
        # Low risk - use default thresholds and risk level 1
        return (
            1.0,
            min_t_medium,
            min_t_high,
            min_t_extreme,
            _get_recommendation(1.0),
        )

    def calculate_threshold_water_loss(x):
        sl = _phs_scalar(tdb=x, tr=tr, rh=rh, vr=vr, sport=sport)[_PHS_IDX_SWEAT_LOSS_G]
        return sl / sport.duration * 45.0 - sweat_loss_g

    for min_t, max_t in [(0, 36), (20, 50)]:
        try:
            t_medium = brentq(calculate_threshold_water_loss, min_t, max_t)
            break
        except ValueError:
            continue
    else:
        msg = (
            f"Solver did not find a solution for low-medium threshold for {tdb=} and {rh=}: "
            f"all bracket ranges failed. Setting t_medium to max threshold of {max_t_low}°C."
        )
        warnings.warn(msg, stacklevel=2)
        t_medium = max_t_low

    def calculate_threshold_core(x):
        tcr = _phs_scalar(tdb=x, tr=tr, rh=rh, vr=vr, sport=sport)[_PHS_IDX_T_CR]
        return tcr - t_cr_extreme

    for min_t, max_t in [(0, 36), (20, 50)]:
        try:
            t_extreme = brentq(calculate_threshold_core, min_t, max_t)
            break
        except ValueError:
            continue
    else:
        msg = (
            f"Solver did not find a solution for high-extreme threshold for {tdb=} and {rh=}: "
            f"all bracket ranges failed. Setting t_extreme to max threshold of {max_t_high}°C."
        )
        warnings.warn(msg, stacklevel=2)
        t_extreme = max_t_high

    # calculate t_high as the average of t_medium and t_extreme
    t_high = (
        (t_medium + t_extreme) / 2
        if not (np.isnan(t_medium) or np.isnan(t_extreme))
        else np.nan
    )

    # check if the thresholds are within the min and max limits defined above
    if t_medium > max_t_low:
        t_medium = max_t_low
    if t_high > max_t_medium:
        t_high = max_t_medium
    if t_extreme > max_t_high:
        t_extreme = max_t_high

    # cap the thresholds to the minimum values defined above
    if t_extreme < min_t_extreme:
        t_extreme = min_t_extreme
    if t_high < min_t_high:
        t_high = min_t_high
    if t_medium < min_t_medium:
        t_medium = min_t_medium

    # Rounded, level 4 starts at the rounded t_extreme that is returned.
    extreme_entry_t = (
        min(round(t_extreme, 1), max_t_high) if round_output else t_extreme
    )
    risk_level_interpolated = np.nan
    # interpolate the risk level
    if min_t_low <= tdb < t_medium:
        risk_level_interpolated = 1.0 + (tdb - min_t_medium) / (t_medium - min_t_medium)
    elif t_medium <= tdb < t_high:
        risk_level_interpolated = 2.0 + (tdb - t_medium) / (t_high - t_medium)
    elif t_high <= tdb < extreme_entry_t:
        risk_level_interpolated = 3.0 + (tdb - t_high) / (extreme_entry_t - t_high)
    elif tdb >= extreme_entry_t:
        # Scale to [4.0, 4.9] so risk reaches 4.9 exactly at extreme_entry_t + t_upper_extreme_delta.
        # Without the 0.9 factor the formula would hit 4.9 already at +4.5°C (90% of the range).
        risk_level_interpolated = (
            4.0 + (tdb - extreme_entry_t) / t_upper_extreme_delta * 0.9
        )

    if np.isnan(risk_level_interpolated):
        raise ValueError("Risk level could not be determined due to NaN thresholds.")

    if not round_output:
        risk_level = min(risk_level_interpolated, 4.9)
        return (
            risk_level,
            t_medium,
            t_high,
            t_extreme,
            _get_recommendation(risk_level),
        )

    # Truncate to one decimal place toward negative infinity.
    # The 1e-9 epsilon guards against float representation of 4.9 (e.g. 4.8999…) flooring to 4.8.
    risk_level_floor = min(
        np.floor((risk_level_interpolated + 1e-9) * 10.0) / 10.0, 4.9
    )

    # Generate recommendation based on the FLOORED risk level for consistency
    recommendation = _get_recommendation(risk_level_floor)

    return (
        risk_level_floor,
        round(t_medium, 1),
        round(t_high, 1),
        round(t_extreme, 1),
        recommendation,
    )


def _get_recommendation(risk_level: float) -> str:
    """Get heat stress management recommendations based on risk level.

    Parameters
    ----------
    risk_level : float
        Interpolated risk level (1.0-4.9).

    Returns
    -------
    str
        Evidence-based recommendation text for managing heat stress at the given
        risk level.
    """
    if risk_level < 2.0:
        return "Increase hydration & modify clothing"
    elif risk_level < 3.0:
        return "Increase frequency and/or duration of rest breaks"
    elif risk_level < 4.0:
        return "Apply active cooling strategies"
    else:
        return "Consider suspending play"
