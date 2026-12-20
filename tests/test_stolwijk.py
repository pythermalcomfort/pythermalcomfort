import numpy as np
import pytest

from pythermalcomfort.classes_return import Stolwijk
from pythermalcomfort.models import stolwijk
from tests.conftest import is_equal, validate_result

# Stolwijk & Hardy (1966): one hour at 28.1 °C, two hours at 47.8 °C, one hour at
# 28.3 °C, at rest without clothing. This is case 7 of Joshi et al. (2025).
STEP_CHANGE = {
    "tdb": [28.1, 47.8, 28.3],
    "tr": [28.1, 47.8, 28.3],
    "v": 0.1,
    "rh": [43, 27, 44],
    "met": 0.8,
    "clo": 0,
    "duration": [60, 120, 60],
}
REST = {"tdb": 40, "tr": 40, "v": 0.1, "rh": 30, "met": 1.2, "clo": 0}


@pytest.fixture
def reference_cases(get_test_url, retrieve_data):
    """Return the validation cases of Joshi et al. (2025), or skip if not released.

    The file was added to validation-data-comfort-models after the tag that
    ``tests/conftest.py`` pins. Until the pin moves to a tag that holds the file, the
    download answers 404 and these tests are skipped. Remove the skip once it does.
    """
    try:
        table = retrieve_data(get_test_url("stolwijk"))
    except RuntimeError as e:
        if "404" in str(e):
            pytest.skip("ts_stolwijk.json is not in the pinned validation data yet")
        raise
    return table


def test_stolwijk_matches_reference_code_values() -> None:
    """Reproduce what the code of Joshi et al. (2025) returns for their case 7."""
    result = stolwijk(**STEP_CHANGE, round_output=False)
    minutes = [0, 30, 60, 120, 180, 240]
    assert is_equal(
        result.t_core[minutes],
        [37.0328, 37.2696, 37.2618, 37.697, 37.7501, 37.4842],
        0.0001,
    )
    assert is_equal(
        result.t_skin_mean[minutes],
        [34.4648, 33.6518, 33.3719, 36.7868, 36.8273, 34.1564],
        0.0001,
    )


def test_stolwijk_matches_reference_code_with_clothing_and_forced_convection() -> None:
    """Reproduce their cases 8 (clothed, sitting) and 11 (exercise in moving air)."""
    result = stolwijk(
        tdb=43,
        tr=43,
        v=0.15,
        rh=57,
        met=1.6,
        clo=0.5,
        i_clo=0.80000165,
        duration=90,
        posture="sitting",
        round_output=False,
    )
    assert is_equal(result.t_core[[0, 30, 60]], [37.0329, 37.7193, 38.2337], 0.0001)
    assert is_equal(
        result.t_skin_mean[[0, 30, 60]], [34.4785, 37.0519, 37.7311], 0.0001
    )

    result = stolwijk(
        tdb=28,
        tr=28,
        v=3.28,
        rh=50,
        met=9.2,
        clo=0.04,
        i_clo=0.37575758,
        duration=40,
        round_output=False,
    )
    assert is_equal(result.t_core[[0, 30]], [37.0306, 38.4822], 0.0001)
    assert is_equal(result.t_skin_mean[[0, 30]], [34.4376, 31.7739], 0.0001)


def test_stolwijk_reference_table(reference_cases) -> None:
    """Match the reference code on all 15 cases of Joshi et al. (2025)."""
    assert len(reference_cases["data"]) == 15
    for case in reference_cases["data"]:
        result = stolwijk(**case["inputs"], round_output=False)
        validate_result(result, case["outputs"], reference_cases["tolerance"])


def test_stolwijk_error_against_measurements(reference_cases) -> None:
    """Predict the measured temperatures as well as Joshi et al. (2025) report."""
    limits = reference_cases["information"]["rmse_tolerance"]
    n_scored = 0
    n_within_limit = 0
    for case in reference_cases["data"]:
        result = stolwijk(**case["inputs"], round_output=False)
        for variable, measured in case["measurements"].items():
            predicted = np.interp(measured["time"], result.time, result[variable])
            rmse = np.sqrt(np.mean((predicted - np.asarray(measured["value"])) ** 2))
            # the same error as their repository publishes for each case
            assert is_equal(float(rmse), case["rmse_reference"][variable], 0.002)
            if case["scored_by_joshi_2025"]:
                n_scored += 1
                n_within_limit += rmse <= limits[variable]
    # Of the 10 cases they kept, core temperature is within 0.5 °C in 9 and mean
    # skin temperature is within 1.6 °C in all 5 that measured it
    assert n_scored == 15
    assert n_within_limit == 14


def test_stolwijk_returns_one_row_per_minute() -> None:
    """Return minute 0 to the last minute, with one column per node."""
    result = stolwijk(**REST, duration=45)
    assert isinstance(result, Stolwijk)
    assert np.array_equal(result.time, np.arange(46))
    for name in ("t_core", "t_skin_mean", "w", "e_skin", "q_sensible", "q_res"):
        assert result[name].shape == (46,)
    assert result.t_nodes.shape == (46, 25)
    # the trunk core is column 4, and the mean skin temperature is area-weighted
    assert np.array_equal(result.t_core, result.t_nodes[:, 4])
    areas = np.array([0.133, 0.680, 0.254, 0.095, 0.597, 0.130])
    skin = result.t_nodes[:, 3:24:4] @ areas / areas.sum()
    assert is_equal(result.t_skin_mean, skin, 0.011)


def test_stolwijk_starts_at_the_set_points() -> None:
    """Start one second away from the set points of the model."""
    result = stolwijk(**REST, duration=1, round_output=False)
    assert is_equal(float(result.t_nodes[0, 0]), 310.61 - 273.15, 0.01)  # head core
    assert is_equal(float(result.t_nodes[0, 4]), 310.18 - 273.15, 0.01)  # trunk core
    # the central blood moves faster, because it holds little heat
    assert is_equal(float(result.t_nodes[0, 24]), 310.49 - 273.15, 0.05)


def test_stolwijk_default_duration_and_rounding() -> None:
    """Simulate 60 minutes by default and round only when asked."""
    rounded = stolwijk(**REST)
    exact = stolwijk(**REST, round_output=False)
    assert rounded.time[-1] == 60
    assert rounded.t_core[-1] == 37.57
    assert rounded.t_skin_mean[-1] == 36.27
    assert np.array_equal(rounded.t_nodes, np.round(exact.t_nodes, 2))
    assert np.array_equal(rounded.e_skin, np.round(exact.e_skin, 1))
    assert not np.array_equal(rounded.t_core, exact.t_core)


def test_stolwijk_phases_with_equal_conditions_match_one_phase() -> None:
    """Give the same result whether constant conditions come as one phase or three."""
    one = stolwijk(**REST, duration=60, round_output=False)
    three = stolwijk(
        tdb=[40, 40, 40],
        tr=40,
        v=0.1,
        rh=30,
        met=1.2,
        clo=0,
        duration=[10, 20, 30],
        round_output=False,
    )
    assert np.array_equal(one.t_nodes, three.t_nodes)
    # numpy arrays and scalars are accepted as well as lists
    arrays = stolwijk(
        tdb=np.array([40.0, 40.0]),
        tr=np.float64(40),
        v=0.1,
        rh=30,
        met=1.2,
        clo=0,
        duration=np.array([25, 35]),
        posture=np.array(["standing", "standing"]),
        round_output=False,
    )
    assert np.array_equal(one.t_nodes, arrays.t_nodes)


def test_stolwijk_phase_change_takes_effect_at_its_minute() -> None:
    """Follow the first phase until its end, then respond to the second phase."""
    constant = stolwijk(**REST, duration=40, round_output=False)
    changed = stolwijk(
        tdb=[40, 20],
        tr=[40, 20],
        v=0.1,
        rh=30,
        met=1.2,
        clo=0,
        duration=[20, 20],
        round_output=False,
    )
    assert np.array_equal(constant.t_nodes[:20], changed.t_nodes[:20])
    assert changed.t_skin_mean[20] < constant.t_skin_mean[20]
    assert changed.t_skin_mean[-1] < constant.t_skin_mean[-1] - 3


def test_stolwijk_heat_strain_rises_with_heat_humidity_and_work() -> None:
    """Predict a higher core temperature in hotter, more humid and harder conditions."""
    base = {"tdb": 38, "tr": 38, "v": 0.1, "rh": 40, "met": 2, "clo": 0.5}
    reference = stolwijk(**base, round_output=False).t_core[-1]
    for change in ({"tdb": 45, "tr": 45}, {"rh": 80}, {"met": 4}, {"clo": 1.5}):
        assert stolwijk(**{**base, **change}, round_output=False).t_core[-1] > reference
    # clothing that lets less vapour through holds back more heat
    assert stolwijk(**base, i_clo=0.1, round_output=False).t_core[-1] > reference
    # moving air cools the skin when the air is cooler than the skin
    cool = {**base, "tdb": 30, "tr": 30}
    still = stolwijk(**cool, round_output=False)
    windy = stolwijk(**{**cool, "v": 2}, round_output=False)
    assert windy.t_skin_mean[-1] < still.t_skin_mean[-1]


def test_stolwijk_sweating_and_wettedness() -> None:
    """Keep the skin dry in the cool and make it wetter in the heat."""
    cool = stolwijk(tdb=20, tr=20, v=0.1, rh=50, met=0.8, clo=0, round_output=False)
    hot = stolwijk(tdb=45, tr=45, v=0.1, rh=50, met=0.8, clo=0, round_output=False)
    assert is_equal(float(cool.w[-1]), 0.06, 0.001)  # only diffusion through the skin
    assert 0.06 < hot.w[-1] <= 1
    assert hot.e_skin[-1] > cool.e_skin[-1]
    assert hot.q_sensible[-1] < 0 < cool.q_sensible[-1]  # heat gain against heat loss


def test_stolwijk_metabolic_rate_below_basal_changes_only_respiration() -> None:
    """Produce the basal heat of 86.45 W whenever met is below about 0.79."""
    low = stolwijk(tdb=28, tr=28, v=0.1, rh=50, met=0.3, clo=0, round_output=False)
    basal = stolwijk(tdb=28, tr=28, v=0.1, rh=50, met=0.78, clo=0, round_output=False)
    assert low.q_res[-1] < basal.q_res[-1]
    assert is_equal(float(low.t_core[-1]), float(basal.t_core[-1]), 0.15)


def test_stolwijk_posture_matters_only_in_still_air() -> None:
    """Use the posture below 0.2 m/s and forced convection from 0.2 m/s."""
    kwargs = {"tdb": 35, "tr": 35, "rh": 40, "met": 1, "clo": 0, "round_output": False}
    still = {p: stolwijk(**kwargs, v=0.1, posture=p) for p in ("standing", "sitting")}
    assert not np.allclose(still["standing"].t_nodes, still["sitting"].t_nodes)
    moving = {
        p: stolwijk(**kwargs, v=0.2, posture=p)
        for p in ("standing", "sitting", "supine")
    }
    assert np.array_equal(moving["standing"].t_nodes, moving["sitting"].t_nodes)
    assert np.array_equal(moving["standing"].t_nodes, moving["supine"].t_nodes)
    supine = stolwijk(**kwargs, v=0.1, posture="Supine")  # case does not matter
    assert not np.isnan(supine.t_nodes).any()
    assert not np.allclose(supine.t_nodes, still["standing"].t_nodes)


@pytest.mark.parametrize(
    "change",
    [
        {"rh": -1},
        {"rh": 101},
        {"v": -0.1},
        {"met": 0},
        {"clo": -0.1},
        {"i_clo": 0},
        {"i_clo": 1.1},
        {"duration": 0},
        {"duration": [30, -5]},
        {"posture": "crouching"},
        {"posture": ["standing", "upright"]},
        {"tdb": float("nan")},
        {"tr": float("inf")},
        {"met": [1.2, float("nan")]},
        {"tdb": [40, 41], "rh": [30, 40, 50]},  # different numbers of phases
        {"tdb": []},
        {"tdb": [[40, 41]]},
    ],
)
def test_stolwijk_invalid_values(change) -> None:
    """Raise ValueError for values the model cannot use."""
    with pytest.raises(ValueError):
        stolwijk(**{**REST, **change})


@pytest.mark.parametrize(
    "change",
    [
        {"tdb": "40"},
        {"duration": 30.5},
        {"duration": [30.0, 30.0]},
        {"duration": True},
        {"posture": 1},
        {"round_output": "yes"},
    ],
)
def test_stolwijk_invalid_types(change) -> None:
    """Raise TypeError for inputs of the wrong type."""
    with pytest.raises(TypeError):
        stolwijk(**{**REST, **change})
