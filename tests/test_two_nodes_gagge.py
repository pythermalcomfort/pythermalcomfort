import subprocess
import sys

import numpy as np
import pytest

from pythermalcomfort.models import two_nodes_gagge
from pythermalcomfort.models.two_nodes_gagge import _gagge_two_nodes_optimized
from tests.conftest import Urls, retrieve_reference_table, validate_result


def test_two_nodes(get_test_url, retrieve_data) -> None:
    """Test that the function calculates the two nodes Gagge model correctly for various inputs."""
    reference_table = retrieve_reference_table(
        get_test_url,
        retrieve_data,
        Urls.TWO_NODES.name,
    )
    tolerance = reference_table["tolerance"]

    for entry in reference_table["data"]:
        inputs = entry["inputs"]
        outputs = entry["outputs"]
        result = two_nodes_gagge(**inputs)

        validate_result(result, outputs, tolerance)


@pytest.mark.parametrize(
    "w_max", [0.01, 0.06, 1.2, [0.5, 0.05], np.nan, [0.5, np.nan], True, [True, 0.5]]
)
def test_two_nodes_rejects_w_max_out_of_range(w_max) -> None:
    """Reject w_max that would break the wettedness cap (#489).

    Below 0.06 p_rsw is negative at the cap, at exactly 0.06 disc divides by zero
    when met <= 1, NaN disables the cap, and True would silently mean a cap of 1.
    """
    with pytest.raises(ValueError, match="w_max"):
        two_nodes_gagge(tdb=40, tr=40, v=0.1, rh=50, met=1, clo=0.5, w_max=w_max)


@pytest.mark.parametrize("w_max", [False, 0, 0.0601, 0.5, 1])
def test_two_nodes_accepts_w_max_in_range(w_max) -> None:
    """False and 0 still mean that w_max is computed from v and clo."""
    two_nodes_gagge(tdb=40, tr=40, v=0.1, rh=50, met=2, clo=0.5, w_max=w_max)


@pytest.mark.parametrize("name", ["tdb", "tr", "v", "rh"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_two_nodes_returns_nan_for_non_finite_inputs(name, bad) -> None:
    """A non-finite value gives NaN for that point only, instead of StopIteration."""
    inputs = {"tdb": [30, 30], "tr": [30, 30], "v": [0.2, 0.2], "rh": [50, 50]}
    inputs[name] = [inputs[name][0], bad]
    result = two_nodes_gagge(met=1.2, clo=0.5, **inputs)
    reference = two_nodes_gagge(tdb=30, tr=30, v=0.2, rh=50, met=1.2, clo=0.5)

    assert result.disc[0] == reference.disc
    assert np.isnan(result.disc[1])
    assert np.isnan(result.t_core[1])
    assert np.isnan(result.set[1])


# The kernel is called directly below, because a negative clo is the only known way
# to stop the SET and ET loops from converging, and the public function is due to
# reject a negative clo (#574).
_KERNEL_DEFAULTS = {
    "wme": 0.0,
    "body_surface_area": 1.8258,
    "p_atm": 101325.0,
    "position": 1,
}
# vapor_pressure is in torr: rh / 100 * p_sat_torr(tdb)
_ET_LOOP_DIVERGES = {
    "tdb": 25.0,
    "tr": 25.0,
    "v": 1.0,
    "met": 1.0,
    "clo": -0.8,
    "vapor_pressure": 2.3757,
}
_ET_LOOP_ALTERNATES = {
    "tdb": 36.858,
    "tr": 40.0,
    "v": 1.77,
    "met": 1.574,
    "clo": -0.485,
    "vapor_pressure": 3.6861,
    "wme": 0.1,
    "calculate_ce": True,
}
# This point stops in the SET loop, the two above in the ET loop. It needs the full
# precision: a rounded value can move it off the failure.
_SET_LOOP_DOES_NOT_CONVERGE = {
    "tdb": 45.4424,
    "tr": 40.6387,
    "v": 0.89086,
    "met": 4.91432,
    "clo": -0.74891,
    "vapor_pressure": 9.23737,
}


def test_two_nodes_kernel_returns_nan_when_et_loop_does_not_converge() -> None:
    """Without a cap this point ended with set = -72.51 and et = 39125895.62 (#552)."""
    result = _gagge_two_nodes_optimized(**{**_KERNEL_DEFAULTS, **_ET_LOOP_DIVERGES})

    assert len(result) == 18
    assert np.isnan(result).all()


@pytest.mark.parametrize(
    "point",
    [_ET_LOOP_ALTERNATES, _SET_LOOP_DOES_NOT_CONVERGE],
    ids=["et-loop", "set-loop"],
)
def test_two_nodes_kernel_ends_when_a_loop_never_converges(point) -> None:
    """Without a cap the et-loop point alternated between 36.48 and -68.30 forever (#552).

    The call runs in a subprocess, so that a missing cap fails this test after the
    timeout instead of hanging the whole test run.
    """
    kwargs = {**_KERNEL_DEFAULTS, **point}
    code = (
        "import math\n"
        "from pythermalcomfort.models.two_nodes_gagge import "
        "_gagge_two_nodes_optimized\n"
        f"result = _gagge_two_nodes_optimized(**{kwargs!r})\n"
        "assert len(result) == 18\n"
        "assert all(math.isnan(x) for x in result), result\n"
    )
    completed = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_two_nodes_iteration_cap_leaves_other_points_unchanged() -> None:
    """A point that hits the cap is NaN, and the other points of the array are not.

    This goes through the public function, so it needs another non-converging point,
    or the kernel, once a negative clo raises (#574).
    """
    inputs = {"tdb": 25, "tr": 25, "v": 1, "rh": 10, "met": 1}
    result = two_nodes_gagge(clo=[0.5, -0.8, 0.5], **inputs)
    reference = two_nodes_gagge(clo=0.5, **inputs)

    for name in ("set", "et", "t_core", "t_skin", "disc", "pmv_set"):
        assert result[name][0] == reference[name]
        assert result[name][2] == reference[name]
        assert np.isnan(result[name][1])


def test_two_nodes_iteration_cap_is_far_above_what_valid_inputs_need() -> None:
    """Converging points need at most 5 iterations, so the cap changes no valid result."""
    module = sys.modules["pythermalcomfort.models.two_nodes_gagge"]
    assert module._MAX_ITERATIONS_SET_ET >= 100

    rng = np.random.default_rng(552)
    n = 2000
    inputs = {
        "tdb": rng.uniform(-40, 60, n),
        "v": rng.uniform(0, 10, n),
        "rh": rng.uniform(0, 100, n),
        "met": rng.uniform(0.6, 8, n),
        "clo": rng.uniform(0, 5, n),
    }
    inputs["tr"] = inputs["tdb"] + rng.uniform(-20, 60, n)

    result = two_nodes_gagge(**inputs)
    assert not np.isnan(result.set).any()
    assert not np.isnan(result.et).any()
    assert not np.isnan(two_nodes_gagge(**inputs, calculate_ce=True).set).any()
