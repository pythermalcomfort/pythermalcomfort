import inspect
import warnings

import numpy as np
import pytest

import pythermalcomfort
from pythermalcomfort.models import (
    set_tmp,
    two_nodes_gagge,
)
from tests.conftest import Urls, retrieve_reference_table, validate_result

tdb = []
tr = []
v = []
rh = []
met = []
clo = []
set_exp = []


def test_set_url(get_test_url, retrieve_data) -> None:
    """Test the SET model with various inputs."""
    reference_table = retrieve_reference_table(
        get_test_url,
        retrieve_data,
        Urls.SET.name,
    )
    tolerance = reference_table["tolerance"]
    for entry in reference_table["data"]:
        inputs = entry["inputs"]
        outputs = entry["outputs"]
        inputs["round_output"] = True
        inputs.pop("limit_inputs", None)
        result = set_tmp(**inputs)

        validate_result(result, outputs, tolerance)


def test_set_nan_for_nan_input() -> None:
    """A NaN input gives NaN for that point and leaves the other points unchanged."""
    result = set_tmp(tdb=[25, np.nan], tr=25, v=0.1, rh=50, met=1.2, clo=0.5).set
    np.testing.assert_equal(result, [24.3, np.nan])


# Each point is outside one of the ASHRAE 55 ranges that set_tmp applied in version
# 4.8.1 and earlier, so each returned NaN then (#580).
OUTSIDE_ASHRAE55 = {
    "tdb": [41, 20, 20, 20, 20, 39],
    "tr": [20, 41, 20, 20, 20, 39],
    "v": [0.1, 0.1, 2.1, 0.1, 0.1, 0.1],
    "rh": 50,
    "met": [1.1, 1.1, 1.1, 0.7, 1.1, 3.9],
    "clo": [0.5, 0.5, 0.5, 0.5, 2.1, 1.9],
}


def test_set_outside_ashrae55_ranges() -> None:
    """set_tmp returns the same SET as two_nodes_gagge outside the ASHRAE 55 ranges."""
    expected = np.round(two_nodes_gagge(**OUTSIDE_ASHRAE55).set, 1)
    np.testing.assert_equal(set_tmp(**OUTSIDE_ASHRAE55).set, expected)
    np.testing.assert_equal(expected, [33.8, 30.0, 13.0, 17.3, 29.8, 46.6])


def test_set_outdoor_sun() -> None:
    """Mean radiant temperature above 40 °C, as outdoors in the sun, gives a number."""
    result = set_tmp(tdb=30, tr=55, v=0.5, rh=50, met=1.2, clo=0.5)
    assert result.set == 35.4


@pytest.mark.parametrize("limit_inputs", [True, False])
def test_set_limit_inputs_is_deprecated(limit_inputs) -> None:
    """Passing limit_inputs warns and does not change the result."""
    with pytest.warns(DeprecationWarning, match="limit_inputs"):
        result = set_tmp(**OUTSIDE_ASHRAE55, limit_inputs=limit_inputs)
    np.testing.assert_equal(result.set, set_tmp(**OUTSIDE_ASHRAE55).set)


def test_set_no_warning_without_limit_inputs() -> None:
    """Calls that do not pass limit_inputs get no deprecation warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        set_tmp(tdb=25, tr=25, v=0.1, rh=50, met=1.2, clo=0.5)
    assert not [w for w in caught if "limit_inputs" in str(w.message)]


def test_limit_inputs_removed_by_4_11() -> None:
    """Block the 4.11 or 5.0 release until set_tmp's limit_inputs is removed (#582).

    Release candidates count too: "4.11.0rc1" reads as (4, 11).
    """
    major, minor = (int(p) for p in pythermalcomfort.__version__.split(".")[:2])
    if (major, minor) < (4, 11):
        pytest.skip("limit_inputs is deprecated until 4.11 or 5.0 (#582)")
    assert "limit_inputs" not in inspect.signature(set_tmp).parameters, (
        "Remove set_tmp's deprecated limit_inputs argument before this release (#582)."
    )


def test_set_continuous_at_critical_wettedness() -> None:
    """SET should be continuous when skin wettedness reaches w_max.

    At the cap, p_rsw must invert w = 0.06 + 0.94 * p_rsw, i.e. (w_max - 0.06) / 0.94 as in
    Gagge et al. (1986).
    """
    t = np.round(np.arange(32.5, 34.0, 0.001), 3)
    result = set_tmp(
        tdb=t,
        tr=t,
        v=0.1,
        rh=70,
        met=1.1,
        clo=0.5,
        round_output=False,
    ).set
    max_step = np.max(np.abs(np.diff(result)))
    assert max_step < 0.01
    assert np.all(np.diff(result) > 0)  # monotonic, so cooling_effect has a single root
