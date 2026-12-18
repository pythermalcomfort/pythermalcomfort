import math

import numpy as np
import pytest

from pythermalcomfort.classes_return import HavenithTwoNodes
from pythermalcomfort.models import two_nodes_havenith
from pythermalcomfort.models.two_nodes_havenith import (
    _fat_skin_thickness,
    _individual_parameters,
)
from tests.conftest import is_equal

# One hour of work in a warm humid room, used by most tests
WARM_HUMID = {"tdb": 35, "tr": 35, "v": 0.2, "rh": 80, "met": 3.5, "clo": 0.1}
HOT_DRY = {"tdb": 45, "tr": 45, "v": 0.2, "rh": 20, "met": 3.5, "clo": 0.1}


def test_two_nodes_havenith() -> None:
    """Test the outputs for one exposure.

    No reference values are published for this model, so these values are the ones
    this implementation gave when it was written. The test only guards against
    unintended changes.
    """
    result = two_nodes_havenith(**WARM_HUMID, wme=0.5)
    assert isinstance(result, HavenithTwoNodes)
    assert is_equal(result.t_core, 38.22, 0.01)
    assert is_equal(result.t_skin, 36.85, 0.01)
    assert is_equal(result.m_bl, 90.01, 0.01)
    assert is_equal(result.m_rsw, 351.72, 0.01)
    assert is_equal(result.w, 0.67, 0.01)
    assert isinstance(result.t_core, float)


def test_two_nodes_havenith_list_input() -> None:
    """Test that list inputs return arrays, one value for each person."""
    result = two_nodes_havenith(**WARM_HUMID, wme=0.5, weight=[55, 90])
    assert isinstance(result.t_core, np.ndarray)
    assert is_equal(result.t_core, np.array([38.43, 38.1]), 0.01)


def test_two_nodes_havenith_broadcasting() -> None:
    """Test that inputs of different shapes are broadcast against each other."""
    result = two_nodes_havenith(
        tdb=np.array([[30], [35], [40]]),
        tr=35,
        v=0.2,
        rh=50,
        met=2,
        clo=0.5,
        weight=[60, 80],
    )
    assert result.t_core.shape == (3, 2)
    assert result.w.shape == (3, 2)


def test_standard_person_matches_program_listing() -> None:
    """Test the derived parameters of the standard person.

    The program listing in the appendix of Havenith (1997) starts the skin and fat
    layer at 7.786 mm for a man of 25 years with 15 % body fat.
    """
    thickness = _fat_skin_thickness(body_fat=15.0, age=25.0, is_female=False)
    assert is_equal(thickness, 7.786, 0.001)

    (
        x_bsa,
        x_lbm,
        c_body,
        r_fat_skin,
        offset,
        gain_sweating,
        x_sweating_max,
        x_blood_flow_max,
    ) = _individual_parameters(
        weight=75.0,
        body_surface_area=1.965,
        body_fat=15.0,
        age=25.0,
        is_female=False,
        vo2_max=40.0,
        acclimation_days=0.0,
    )
    assert is_equal(x_bsa, 1.0, 1e-9)
    assert is_equal(x_lbm, 63.75 / 63.8, 1e-9)
    # Eq. 3: 0.15 * 2510 + 0.85 * 3650
    assert is_equal(c_body, 3479.0, 1e-9)
    # Eq. 8: (109 / 14 - 2) * 0.0048 + 0.0044
    assert is_equal(r_fat_skin, 0.0321714, 1e-6)
    assert is_equal(offset, 0.0, 1e-9)
    assert is_equal(gain_sweating, 1.0, 1e-9)
    assert is_equal(x_sweating_max, 1.0, 1e-9)
    assert is_equal(x_blood_flow_max, 1.0, 1e-9)


def test_fitness_and_acclimation_equations() -> None:
    """Test Eq. 10 to 15 of Havenith (2001) for a fit and acclimated person."""
    (
        _,
        _,
        _,
        _,
        offset,
        gain_sweating,
        x_sweating_max,
        x_blood_flow_max,
    ) = _individual_parameters(
        weight=75.0,
        body_surface_area=1.965,
        body_fat=15.0,
        age=25.0,
        is_female=False,
        vo2_max=60.0,
        acclimation_days=14.0,
    )
    acclim = 1 - math.exp(-0.3 * 13)  # Eq. 10
    fit = 20  # Eq. 11
    assert is_equal(offset, -fit / 10 * 0.1 - acclim * 0.25, 1e-9)  # Eq. 12
    assert is_equal(offset, -0.44494, 1e-5)
    # Eq. 13
    assert is_equal(gain_sweating, (1 + fit / 20 * 0.35) * (1 + acclim * 0.15), 1e-9)
    assert is_equal(gain_sweating, 1.54840, 1e-5)
    # Eq. 14
    assert is_equal(x_sweating_max, 1 + fit / 20 * 0.25 + acclim * 0.25, 1e-9)
    assert is_equal(x_sweating_max, 1.49494, 1e-5)
    # Eq. 15
    assert is_equal(x_blood_flow_max, 1 + fit / 60 + acclim * 0.15, 1e-9)
    assert is_equal(x_blood_flow_max, 1.48030, 1e-5)


def test_first_acclimation_day_has_no_effect() -> None:
    """Test that zero and one day of acclimation give the same result (Eq. 10)."""
    result = two_nodes_havenith(**HOT_DRY, acclimation_days=[0, 1, 5])
    assert result.t_core[0] == result.t_core[1]
    assert result.t_core[2] < result.t_core[1]


def test_vo2_max_is_limited_to_20_and_60() -> None:
    """Test that the model uses 20 and 60 mL/kg/min outside that range (Eq. 11)."""
    result = two_nodes_havenith(**HOT_DRY, vo2_max=[10, 20, 60, 75])
    assert result.t_core[0] == result.t_core[1]
    assert result.t_core[2] == result.t_core[3]


def test_fat_layer_thickness_depends_on_sex() -> None:
    """Test the sex-specific density equations of Jackson and Pollock.

    The expected values are sums of seven skinfolds of 99 mm and 147 mm, which solve
    the two density equations for 20 % body fat at 25 years, divided by 14.
    """
    female = _fat_skin_thickness(body_fat=20.0, age=25.0, is_female=True)
    male = _fat_skin_thickness(body_fat=20.0, age=25.0, is_female=False)
    # at equal body fat a woman has less of it under the skin
    assert is_equal(female, 99 / 14, 1e-9)
    assert is_equal(male, 147 / 14, 1e-9)
    # the search stops at a sum of skinfolds of 281 mm, a layer of 20.07 mm
    thickest = _fat_skin_thickness(body_fat=70.0, age=25.0, is_female=False)
    assert is_equal(thickest, 281 / 14, 1e-9)


@pytest.mark.parametrize(
    ("conditions", "parameter", "low", "high", "sign"),
    [
        # the sign of each effect in Table 3 of Havenith (2001), for the same
        # absolute work load, when the characteristic goes from low to high
        (WARM_HUMID, "weight", 53.6, 89.2, -1),
        (HOT_DRY, "weight", 53.6, 89.2, -1),
        (WARM_HUMID, "body_fat", 8.8, 32.9, 1),
        (HOT_DRY, "body_fat", 8.8, 32.9, 1),
        (WARM_HUMID, "vo2_max", 30.9, 56.1, -1),
        (HOT_DRY, "vo2_max", 30.9, 56.1, -1),
        (WARM_HUMID, "acclimation_days", 0, 15, -1),
        (HOT_DRY, "acclimation_days", 0, 15, -1),
    ],
)
def test_direction_of_individual_effects(
    conditions: dict,
    parameter: str,
    low: float,
    high: float,
    sign: int,
) -> None:
    """Test that each characteristic moves core temperature as in the paper."""
    kwargs = {
        **conditions,
        "wme": 0.5,
        "body_surface_area": 1.89,
        "round_output": False,
        parameter: [low, high],
    }
    result = two_nodes_havenith(**kwargs)
    assert sign * (result.t_core[1] - result.t_core[0]) > 0


@pytest.mark.parametrize("conditions", [WARM_HUMID, HOT_DRY])
def test_larger_body_surface_area_lowers_core_temperature(conditions: dict) -> None:
    """Test the effect of body surface area for the same heat production in W."""
    kwargs = {**conditions, "round_output": False}
    bsa = np.array([1.6, 2.2])
    kwargs["met"] = 350 / bsa / 58.2
    kwargs["wme"] = 60 / bsa / 58.2
    result = two_nodes_havenith(**kwargs, body_surface_area=bsa)
    assert result.t_core[1] < result.t_core[0]


def test_default_body_surface_area_is_dubois() -> None:
    """Test that the default body surface area comes from weight and height."""
    default = two_nodes_havenith(**WARM_HUMID, weight=60, height=1.7)
    explicit = two_nodes_havenith(
        **WARM_HUMID,
        weight=60,
        height=1.7,
        body_surface_area=0.2024 * 60**0.425 * 1.7**0.725,
    )
    assert default.t_core == explicit.t_core


def test_phases_can_be_chained() -> None:
    """Test that two exposures of 30 minutes give the result of one of 60 minutes."""
    whole = two_nodes_havenith(**WARM_HUMID, duration=60, round_output=False)
    first = two_nodes_havenith(**WARM_HUMID, duration=30, round_output=False)
    second = two_nodes_havenith(
        **WARM_HUMID,
        duration=30,
        t_core_initial=first.t_core,
        t_skin_initial=first.t_skin,
        round_output=False,
    )
    assert is_equal(second.t_core, whole.t_core, 0.01)
    assert is_equal(second.t_skin, whole.t_skin, 0.01)


def test_neutral_conditions_stay_close_to_the_set_points() -> None:
    """Test that a resting person in a neutral room keeps neutral temperatures."""
    result = two_nodes_havenith(
        tdb=25, tr=25, v=0.1, rh=50, met=1.0, clo=0.6, duration=480
    )
    assert is_equal(result.t_core, 36.8, 0.1)
    assert is_equal(result.t_skin, 33.7, 0.5)


def test_nan_input_returns_nan_for_that_point() -> None:
    """Test that a NaN returns NaN for that point and a value for the others."""
    result = two_nodes_havenith(tdb=[35, np.nan], tr=35, v=0.2, rh=80, met=3.5, clo=0.1)
    assert not np.isnan(result.t_core[0])
    assert np.isnan(result.t_core[1])
    assert np.isnan(result.w[1])

    result = two_nodes_havenith(**WARM_HUMID, weight=np.nan)
    assert np.isnan(result.t_core)


def test_round_output() -> None:
    """Test that round_output=False returns more than two decimals."""
    rounded = two_nodes_havenith(**WARM_HUMID)
    exact = two_nodes_havenith(**WARM_HUMID, round_output=False)
    assert rounded.t_core == round(exact.t_core, 2)
    assert rounded.t_core != exact.t_core


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("rh", -5),
        ("rh", 120),
        ("v", -0.1),
        ("met", 0),
        ("clo", -0.5),
        ("wme", -0.1),
        ("wme", 4),  # more external work than the metabolic rate of 3.5 met
        ("weight", 0),
        ("height", -1.8),
        ("body_fat", -1),
        ("body_fat", 101),
        ("age", 0),
        ("vo2_max", 0),
        ("acclimation_days", -1),
        ("body_surface_area", 0),
        ("p_atm", 0),
        ("w_max", 0),
        ("w_max", 1.5),
        ("duration", 0),
        ("duration", True),
        ("tdb", np.inf),
        ("t_core_initial", -np.inf),
        ("sex", "other"),
        ("position", "lying"),
    ],
)
def test_two_nodes_havenith_invalid_values(parameter: str, value) -> None:
    """Test that the function raises ValueError for impossible input values."""
    kwargs = {**WARM_HUMID, parameter: value}
    with pytest.raises(ValueError):
        two_nodes_havenith(**kwargs)


@pytest.mark.parametrize(
    "parameter", ["tdb", "tr", "v", "rh", "met", "clo", "weight", "body_fat"]
)
def test_two_nodes_havenith_invalid_type(parameter: str) -> None:
    """Test that the function raises TypeError for invalid input types."""
    kwargs = {**WARM_HUMID, parameter: "30"}
    with pytest.raises(TypeError):
        two_nodes_havenith(**kwargs)

    with pytest.raises(TypeError):
        two_nodes_havenith(**WARM_HUMID, round_output="yes")

    # the model advances in whole minutes
    with pytest.raises(TypeError):
        two_nodes_havenith(**WARM_HUMID, duration=30.5)
