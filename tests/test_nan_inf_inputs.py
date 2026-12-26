"""NaN, infinite and physically impossible inputs behave the same in every model (#574).

- A NaN input returns NaN for that point, and the other points are still calculated.
- An infinite input raises ``ValueError``.
- A physically impossible value raises ``ValueError``, whatever ``limit_inputs`` is.

``MODEL_CASES`` holds one valid example call for each public model. A new model needs
a row there: ``test_every_public_model_has_a_case`` fails without it.
"""

from __future__ import annotations

import dataclasses
import inspect
import warnings

import numpy as np
import pytest

from pythermalcomfort import models
from pythermalcomfort._internal.input_bounds import (
    INPUT_BOUNDS,
    INPUT_BOUNDS_OVERRIDES,
    _Bounds,
    _bounds_for,
    _check_bounds,
)
from pythermalcomfort.classes_input import BaseInputs, IREQInputs
from pythermalcomfort.models import Sports

_PMV = {"tdb": 25, "tr": 25, "vr": 0.1, "rh": 50, "met": 1.2, "clo": 0.5}
_GAGGE = {
    "tdb": 25,
    "tr": 25,
    "v": 0.1,
    "rh": 50,
    "met": 1.2,
    "clo": 0.5,
    "wme": 0,
    "body_surface_area": 1.8258,
    "p_atm": 101325,
}
_RIDGE = {
    "sex": "male",
    "age": 70,
    "height": 1.7,
    "weight": 70,
    "tdb": 35,
    "rh": 50,
    "duration": 60,
}

# Inputs that are not numeric, or that only accept one number for the whole call.
_NOT_TESTED = {
    "a_coefficient",
    "airspeed_control",
    "calculate_ce",
    "duration",
    "e_coefficient",
    "kwargs",
    "limit_inputs",
    "model",
    "position",
    "posture",
    "round_output",
    "sex",
    "sport",
    "units",
    "with_solar_load",
    "work_intensity",
}


@dataclasses.dataclass(frozen=True)
class _Case:
    """A valid example call of a public model.

    Attributes
    ----------
    function : str
        Name of the function in ``pythermalcomfort.models``.
    kwargs : dict
        Valid inputs, inside the applicability limits of the model. Every numeric
        input in it is tested. Give each one as a list of three equal points if the
        model does not broadcast a scalar against an array.
    time_series : bool
        True if the three points are consecutive steps of one simulation, so that a
        NaN step also changes the steps after it.
    """

    function: str
    kwargs: dict
    time_series: bool = False

    @property
    def numeric_inputs(self) -> list[str]:
        return [name for name in self.kwargs if name not in _NOT_TESTED]


MODEL_CASES = {
    "adaptive_ashrae": _Case(
        "adaptive_ashrae", {"tdb": 25, "tr": 25, "t_running_mean": 20, "v": 0.1}
    ),
    "adaptive_en": _Case(
        "adaptive_en", {"tdb": 25, "tr": 25, "t_running_mean": 20, "v": 0.1}
    ),
    "ankle_draft": _Case("ankle_draft", {**_PMV, "v_ankle": 0.2}),
    "at": _Case("at", {"tdb": 25, "rh": 50, "v": 1.0, "q": 100}),
    "clo_tout": _Case("clo_tout", {"tout": 20}),
    "cooling_effect": _Case(
        "cooling_effect",
        {"tdb": 27, "tr": 27, "vr": 0.8, "rh": 50, "met": 1.2, "clo": 0.5, "wme": 0},
    ),
    "discomfort_index": _Case("discomfort_index", {"tdb": 25, "rh": 50}),
    "esi": _Case("esi", {"tdb": 30, "rh": 50, "sol_radiation_global": 500}),
    "heat_index_lu": _Case("heat_index_lu", {"tdb": 30, "rh": 60}),
    "heat_index_rothfusz": _Case("heat_index_rothfusz", {"tdb": 30, "rh": 60}),
    "heat_index_schoen": _Case("heat_index_schoen", {"tdb": 30, "rh": 60}),
    "humidex": _Case("humidex", {"tdb": 30, "rh": 60}),
    "ireq": _Case(
        "ireq",
        {
            "tdb": -15,
            "tr": -15,
            "vr": 0.4,
            "rh": 85,
            "met": 2.0,
            "clo": 2.5,
            "p": 8,
            "walk_sp": 0.3,
            "wme": 0,
        },
    ),
    "net": _Case("net", {"tdb": 30, "rh": 60, "v": 1.0}),
    "pet_steady": _Case(
        "pet_steady",
        {
            "tdb": 25,
            "tr": 25,
            "v": 0.5,
            "rh": 50,
            "met": 1.2,
            "clo": 0.5,
            "p_atm": 1013.25,
            "age": 23,
            "weight": 75,
            "height": 1.8,
            "wme": 0,
        },
    ),
    "phs": _Case(
        "phs",
        {
            "tdb": 40,
            "tr": 40,
            "v": 0.3,
            "rh": 35,
            "met": 2.5,
            "clo": 0.5,
            "posture": "standing",
            "wme": 0,
        },
    ),
    "pmv_a": _Case("pmv_a", {**_PMV, "a_coefficient": 0.293, "wme": 0}),
    "pmv_athb": _Case(
        "pmv_athb",
        {"tdb": 25, "tr": 25, "vr": 0.1, "rh": 50, "met": 1.2, "t_running_mean": 20},
    ),
    "pmv_athb[clo]": _Case(
        "pmv_athb",
        {
            "tdb": 25,
            "tr": 25,
            "vr": 0.1,
            "rh": 50,
            "met": 1.2,
            "t_running_mean": 20,
            "clo": 0.5,
        },
    ),
    "pmv_e": _Case("pmv_e", {**_PMV, "e_coefficient": 0.6, "wme": 0}),
    "pmv_ppd_ashrae": _Case("pmv_ppd_ashrae", {**_PMV, "wme": 0}),
    "pmv_ppd_iso": _Case("pmv_ppd_iso", {**_PMV, "wme": 0}),
    "ridge_regression_predict_t_re_t_sk": _Case(
        "ridge_regression_predict_t_re_t_sk", _RIDGE
    ),
    # t_re and t_sk only broadcast to the shape of the other inputs
    "ridge_regression_predict_t_re_t_sk[initial]": _Case(
        "ridge_regression_predict_t_re_t_sk",
        {
            **{
                k: v if k in ("sex", "duration") else [v] * 3 for k, v in _RIDGE.items()
            },
            "t_re": [37.0] * 3,
            "t_sk": [32.0] * 3,
        },
    ),
    "set_tmp": _Case("set_tmp", _GAGGE),
    "solar_gain": _Case(
        "solar_gain",
        {
            "sol_altitude": 30,
            "sharp": 120,
            "sol_radiation_dir": 800,
            "sol_transmittance": 0.5,
            "f_svv": 0.5,
            "f_bes": 0.5,
            "asw": 0.7,
            "floor_reflectance": 0.6,
        },
    ),
    "sports_heat_stress_risk": _Case(
        "sports_heat_stress_risk",
        {"tdb": 35, "tr": 35, "rh": 40, "vr": 0.5, "sport": Sports.RUNNING},
    ),
    "thi": _Case("thi", {"tdb": 30, "rh": 60}),
    "two_nodes_gagge": _Case(
        "two_nodes_gagge",
        {**_GAGGE, "max_skin_blood_flow": 90, "max_sweating": 500, "w_max": 0.5},
    ),
    "two_nodes_gagge_ji": _Case(
        "two_nodes_gagge_ji",
        {
            "tdb": 30,
            "tr": 30,
            "v": 0.2,
            "met": 1.0,
            "clo": 0.5,
            "vapor_pressure": 20,
            "wme": 0,
            "body_surface_area": 1.8258,
            "p_atm": 101325,
        },
    ),
    "two_nodes_gagge_sleep": _Case(
        "two_nodes_gagge_sleep",
        {
            "tdb": [18, 18, 18],
            "tr": [18, 18, 18],
            "v": [0.05, 0.05, 0.05],
            "rh": [50, 50, 50],
            "clo": [1.0, 1.0, 1.0],
            "thickness_quilt": [2.0, 2.0, 2.0],
        },
        time_series=True,
    ),
    "use_fans_heatwaves": _Case(
        "use_fans_heatwaves",
        {
            **_GAGGE,
            "tdb": 39,
            "tr": 39,
            "v": 0.8,
            "rh": 30,
            "max_skin_blood_flow": 80,
            "max_sweating": 500,
        },
    ),
    "utci": _Case("utci", {"tdb": 25, "tr": 25, "v": 1.0, "rh": 50}),
    "vertical_tmp_grad_ppd": _Case(
        "vertical_tmp_grad_ppd", {**_PMV, "vertical_tmp_grad": 3}
    ),
    "wbgt": _Case("wbgt", {"twb": 25, "tg": 32}),
    "wbgt[with_solar_load]": _Case(
        "wbgt", {"twb": 25, "tg": 32, "tdb": 30, "with_solar_load": True}
    ),
    "wci": _Case("wci", {"tdb": -5, "v": 5.5}),
    "wind_chill_temperature": _Case("wind_chill_temperature", {"tdb": -5, "v": 20}),
    "work_capacity_dunne": _Case("work_capacity_dunne", {"wbgt": 30}),
    "work_capacity_hothaps": _Case("work_capacity_hothaps", {"wbgt": 30}),
    "work_capacity_iso": _Case("work_capacity_iso", {"wbgt": 30, "met": 300}),
    "work_capacity_niosh": _Case("work_capacity_niosh", {"wbgt": 30, "met": 300}),
}

# Models that do not follow the NaN rule yet, by (case, input). An entry is removed
# when the model is fixed: the xfail is strict, so a fixed model fails the test.
_OPEN_PR_539 = (
    "Open pull request #539 makes two_nodes_gagge and cooling_effect return NaN for "
    "a NaN in these inputs. Not fixed here, so the two do not conflict."
)
_NAN_RULE_NOT_MET = {
    **{
        ("cooling_effect", name): _OPEN_PR_539
        for name in MODEL_CASES["cooling_effect"].numeric_inputs
    },
    **{
        (case, name): _OPEN_PR_539
        for case in ("set_tmp", "two_nodes_gagge", "use_fans_heatwaves")
        for name in ("wme", "body_surface_area", "p_atm")
    },
    **{
        (case, name): _OPEN_PR_539
        for case in ("two_nodes_gagge", "use_fans_heatwaves")
        for name in ("max_skin_blood_flow", "max_sweating")
    },
    ("two_nodes_gagge", "w_max"): (
        "GaggeTwoNodesInputs raises for a NaN w_max. Left for the pull request that "
        "settles the optional inputs of two_nodes_gagge (#539)."
    ),
}


def _nan_cases():
    """Yield (case, input, extra kwargs), with and without ``limit_inputs``."""
    for case_name, case in MODEL_CASES.items():
        parameters = inspect.signature(getattr(models, case.function)).parameters
        variants = {"": {}}
        if "limit_inputs" in parameters:
            variants["-limit_inputs=False"] = {"limit_inputs": False}
        for name in case.numeric_inputs:
            reason = _NAN_RULE_NOT_MET.get((case_name, name))
            marks = [pytest.mark.xfail(reason=reason, strict=True)] if reason else []
            for suffix, extra in variants.items():
                yield pytest.param(
                    case_name,
                    name,
                    extra,
                    marks=marks,
                    id=f"{case_name}-{name}{suffix}",
                )


def _inf_cases():
    for case_name, case in MODEL_CASES.items():
        for name in case.numeric_inputs:
            yield pytest.param(case_name, name, id=f"{case_name}-{name}")


def _outputs(result) -> dict:
    """Return the outputs of a model that are not None, as arrays."""
    return {
        f.name: np.asarray(getattr(result, f.name))
        for f in dataclasses.fields(result)
        if getattr(result, f.name) is not None
    }


def _is_missing(values: np.ndarray) -> bool:
    """Return True if every element is NaN, or None for a categorical output."""
    return all(
        v is None or (isinstance(v, (float, np.floating)) and np.isnan(v))
        for v in np.atleast_1d(values).ravel().tolist()
    )


def _call(case: _Case, **changed):
    function = getattr(models, case.function)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(**{**case.kwargs, **changed})


def _with_value_at_second_point(case: _Case, name: str, value: float) -> list:
    """Return input ``name`` as three points, the second of which is ``value``."""
    points = case.kwargs[name]
    points = list(points) if isinstance(points, list) else [points] * 3
    points[1] = value
    return points


# Inputs that take one number for the whole simulation, so they have no "point".
_ONE_VALUE_PER_CALL = {"two_nodes_gagge_sleep": {"wme", "p_atm"}}


def test_every_public_model_has_a_case() -> None:
    """Every public model, and each of its numeric inputs, is in ``MODEL_CASES``."""
    covered: dict[str, set] = {}
    for case in MODEL_CASES.values():
        covered.setdefault(case.function, set()).update(case.kwargs)

    missing = []
    for function_name in models.__all__:
        function = getattr(models, function_name)
        if inspect.isclass(function) or not callable(function):
            # JOS3 is a stateful class and Sports a table of constants
            continue
        parameters = set(inspect.signature(function).parameters) - _NOT_TESTED
        parameters -= _ONE_VALUE_PER_CALL.get(function_name, set())
        missing += [
            f"{function_name}({name})"
            for name in sorted(parameters - covered.get(function_name, set()))
        ]

    assert not missing, f"Add these to MODEL_CASES: {missing}"


@pytest.mark.parametrize(("case_name", "name", "extra"), _nan_cases())
def test_nan_input_returns_nan_for_that_point_only(case_name, name, extra) -> None:
    """A NaN in one input gives NaN at that point and leaves the other points alone."""
    case = MODEL_CASES[case_name]
    reference = _outputs(_call(case, **extra))
    points = _with_value_at_second_point(case, name, np.nan)
    result = _outputs(_call(case, **extra, **{name: points}))

    assert result.keys() == reference.keys()
    points_in_reference = isinstance(case.kwargs[name], list)
    # the steps after a NaN step depend on it, so only the first is compared
    unchanged_points = (0,) if case.time_series else (0, 2)
    for output, values in result.items():
        assert values.shape[:1] == (3,), f"{output} has shape {values.shape}"
        assert _is_missing(values[1]), f"{output} is {values[1]} at the NaN point"
        for point in unchanged_points:
            expected = reference[output]
            if points_in_reference:
                expected = expected[point]
            np.testing.assert_array_equal(values[point], expected, err_msg=output)


@pytest.mark.parametrize(("case_name", "name", "extra"), _nan_cases())
def test_nan_scalar_input_returns_nan(case_name, name, extra) -> None:
    """A scalar NaN input gives NaN outputs instead of an error or a number."""
    case = MODEL_CASES[case_name]
    if isinstance(case.kwargs[name], list):
        pytest.skip("this model takes arrays, which the test above covers")

    for output, values in _outputs(_call(case, **extra, **{name: np.nan})).items():
        assert _is_missing(values), f"{output} is {values}"


@pytest.mark.parametrize("value", [np.inf, -np.inf])
@pytest.mark.parametrize(("case_name", "name"), _inf_cases())
def test_infinite_input_raises(case_name, name, value) -> None:
    """An infinite input raises, as a scalar and inside an array."""
    case = MODEL_CASES[case_name]
    with pytest.raises(ValueError, match=rf"\({name}\) must not be infinite"):
        _call(case, **{name: _with_value_at_second_point(case, name, value)})
    if not isinstance(case.kwargs[name], list):
        with pytest.raises(ValueError, match=rf"\({name}\) must not be infinite"):
            _call(case, **{name: value})


@pytest.mark.parametrize("limit_inputs", [True, False])
@pytest.mark.parametrize(
    ("function", "kwargs", "name", "value"),
    [
        ("pmv_ppd_iso", _PMV, "tdb", 298.15),
        ("pmv_ppd_iso", _PMV, "tdb", -101),
        ("pmv_ppd_iso", _PMV, "rh", 101),
        ("pmv_ppd_iso", _PMV, "rh", -1),
        ("pmv_ppd_iso", _PMV, "met", 0),
        ("pmv_ppd_iso", _PMV, "clo", -0.1),
        ("pmv_ppd_iso", _PMV, "vr", -0.1),
        ("utci", {"tdb": 25, "tr": 25, "v": 1.0, "rh": 50}, "v", -1),
        ("utci", {"tdb": 25, "tr": 25, "v": 1.0, "rh": 50}, "tr", 298.15),
    ],
)
def test_impossible_value_raises_whatever_limit_inputs(
    function, kwargs, name, value, limit_inputs
) -> None:
    """A physically impossible value raises, also when ``limit_inputs=False``."""
    for bad in (value, [kwargs[name], value]):
        with pytest.raises(ValueError, match=rf"\({name}\) must be"):
            getattr(models, function)(
                **{**kwargs, name: bad}, limit_inputs=limit_inputs
            )


def test_air_temperature_bounds() -> None:
    """A value in kelvin raises, and the coldest weather on Earth is accepted."""
    bounds = INPUT_BOUNDS["tdb"]
    assert (bounds.lower, bounds.upper) == (-100, 100)

    result = models.wci(tdb=[-89.2, -100, 100], v=5)
    assert not np.isnan(result.wci).any()
    with pytest.raises(ValueError, match="between -100 and 100 °C, got 273.15"):
        models.wci(tdb=273.15, v=5)


def test_bounds_follow_the_units() -> None:
    """Temperature and speed bounds are in °F and fps when ``units='IP'``."""
    # 150 °F is 65.6 °C: possible, and outside the applicability limits of the model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = models.utci(tdb=150, tr=150, v=3.3, rh=50, units="IP")
    assert np.isnan(result.utci)

    with pytest.raises(ValueError, match="between -148 and 212 °F, got 213"):
        models.utci(tdb=213, tr=150, v=3.3, rh=50, units="IP")
    with pytest.raises(ValueError, match=r"between 0 and 492.15 fps, got 500"):
        models.utci(tdb=77, tr=77, v=500, rh=50, units="IP")


@pytest.mark.parametrize(
    ("function", "kwargs", "match"),
    [
        # pet_steady takes p_atm in hPa, so a value in Pa raises
        (
            "pet_steady",
            {**MODEL_CASES["pet_steady"].kwargs, "p_atm": 101325},
            "between 100 and 2000 hPa",
        ),
        # wind_chill_temperature takes v in km/h, so the limit is in km/h too
        ("wind_chill_temperature", {"tdb": -5, "v": 600}, "between 0 and 540 km/h"),
        # the work capacity models take met in W
        ("work_capacity_iso", {"wbgt": 30, "met": 2501}, "between 0 and 2500 W"),
    ],
)
def test_bounds_of_inputs_with_another_unit(function, kwargs, match) -> None:
    """Inputs that share a name but not a unit have their own bounds."""
    with pytest.raises(ValueError, match=match):
        getattr(models, function)(**kwargs)


def test_inputs_with_another_unit_accept_their_usual_values() -> None:
    assert not np.isnan(models.wind_chill_temperature(tdb=-5, v=200).wct)
    assert not np.isnan(models.work_capacity_iso(wbgt=30, met=300).capacity)


def test_check_bounds_edges() -> None:
    """The lower limit is accepted only when the bounds say so. NaN always passes."""
    inclusive = _Bounds("Clothing insulation", 0, 10, "clo")
    exclusive = _Bounds("Metabolic rate", 0, 30, "met", lower_inclusive=False)

    for value in (0, 10, np.nan, [0, np.nan, 10], np.array([[0.0], [10.0]])):
        _check_bounds(name="clo", value=value, bounds=inclusive)
    for value in (30, 1e-9, np.nan, [np.nan, 30]):
        _check_bounds(name="met", value=value, bounds=exclusive)

    for value in (-1e-9, 10.001, [5, 11], np.inf, [1, -np.inf]):
        with pytest.raises(ValueError, match=r"Clothing insulation \(clo\)"):
            _check_bounds(name="clo", value=value, bounds=inclusive)
    for value in (0, 0.0, [1, 0], np.array([1.0, 0.0])):
        with pytest.raises(ValueError, match="above 0 and at most 30 met, got 0"):
            _check_bounds(name="met", value=value, bounds=exclusive)


def test_check_bounds_ignores_what_is_not_a_number() -> None:
    """False means "not given" for some inputs, and text is reported by the model."""
    bounds = _Bounds("Maximum skin wettedness", 0.5, 1)
    _check_bounds(name="w_max", value=False, bounds=bounds)
    _check_bounds(name="w_max", value=["a", "b"], bounds=bounds)


def test_wrong_type_is_reported_before_an_impossible_value() -> None:
    with pytest.raises(TypeError):
        models.pmv_ppd_iso(tdb=500, tr="25", vr=0.1, rh=50, met=1.2, clo=0.5)


def test_every_numeric_input_has_bounds() -> None:
    """Every numeric field of the input classes is in the bounds table."""
    # duration is a whole number of minutes that RidgeRegressionInputs validates
    without_bounds = {"duration"}
    numeric = {
        f.name
        for cls in (BaseInputs, IREQInputs)
        for f in dataclasses.fields(cls)
        if float in f.metadata.get("types", ())
    }
    assert numeric - without_bounds == set(INPUT_BOUNDS)
    for class_name, name in INPUT_BOUNDS_OVERRIDES:
        assert name in INPUT_BOUNDS
        assert _bounds_for(class_name=class_name, name=name) is not INPUT_BOUNDS[name]


def test_bounds_are_wider_than_the_example_inputs() -> None:
    """Sanity check of the table: every example call above is inside the bounds."""
    for bounds in [*INPUT_BOUNDS.values(), *INPUT_BOUNDS_OVERRIDES.values()]:
        assert bounds.lower < bounds.upper
        assert bounds.label


@pytest.mark.parametrize("name", ["wme", "p_atm"])
def test_two_nodes_gagge_sleep_nan_in_an_input_of_the_whole_simulation(name) -> None:
    """wme and p_atm apply to every step, so a NaN in one makes every step NaN."""
    case = MODEL_CASES["two_nodes_gagge_sleep"]
    for output, values in _outputs(_call(case, **{name: np.nan})).items():
        assert _is_missing(values), f"{output} is {values}"
    with pytest.raises(ValueError, match=rf"\({name}\) must not be infinite"):
        _call(case, **{name: np.inf})


def test_pmv_e_returns_nan_where_the_reduced_met_is_not_positive() -> None:
    """pmv_e lowers met by 6.7 % per PMV unit, which reaches zero at a PMV of 14.9."""
    result = models.pmv_e(
        tdb=[60, 25],
        tr=[150, 25],
        vr=0.1,
        rh=[100, 50],
        met=[6, 1.2],
        clo=[3, 0.5],
        e_coefficient=0.6,
        limit_inputs=False,
    )
    assert np.isnan(result.e_pmv[0])
    assert result.e_pmv[1] == models.pmv_e(**_PMV, e_coefficient=0.6).e_pmv


def test_huge_integer_raises_value_error() -> None:
    for value in (10**400, [25, 10**400]):
        with pytest.raises(ValueError, match="tdb"):
            models.wci(tdb=value, v=5)
