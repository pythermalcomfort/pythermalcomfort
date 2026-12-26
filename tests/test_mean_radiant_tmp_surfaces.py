import numpy as np
import pandas as pd
import pytest

from pythermalcomfort.classes_return import MeanRadiantTmpSurfaces
from pythermalcomfort.environment import mean_radiant_tmp_surfaces
from pythermalcomfort.utilities import Units
from tests.conftest import is_equal


def test_scalar_reference_value() -> None:
    """Test one point against a value calculated by hand from the equation.

    (0.4 * 300.15**4 + 0.3 * 290.15**4 + 0.3 * 310.15**4) ** 0.25 - 273.15 = 27.2995
    """
    result = mean_radiant_tmp_surfaces(
        t_surfaces=[27.0, 17.0, 37.0], view_factors=[0.4, 0.3, 0.3]
    )
    assert isinstance(result, MeanRadiantTmpSurfaces)
    assert np.ndim(result.tr) == 0
    assert is_equal(result.tr, 27.3, 1e-9)
    assert result["tr"] == result.tr

    result = mean_radiant_tmp_surfaces(
        t_surfaces=[27.0, 17.0, 37.0],
        view_factors=[0.4, 0.3, 0.3],
        round_output=False,
    )
    assert result.tr == pytest.approx(27.2994571, abs=1e-6)


def test_docstring_examples() -> None:
    """Test the values that the docstring shows."""
    result = mean_radiant_tmp_surfaces(
        t_surfaces=[12.0, 21.0, 21.0, 21.0, 26.0, 20.0],
        view_factors=[0.15, 0.2, 0.15, 0.15, 0.15, 0.2],
    )
    assert is_equal(result.tr, 20.3, 1e-9)

    result = mean_radiant_tmp_surfaces(
        t_surfaces=[12.0, 21.0, 26.0],
        view_factors=[[0.3, 0.5, 0.2], [0.1, 0.7, 0.2]],
    )
    assert is_equal(result.tr, [19.4, 21.2], 1e-9)


def test_uniform_enclosure_returns_the_surface_temperature() -> None:
    """Test that surfaces at one temperature give that temperature."""
    result = mean_radiant_tmp_surfaces(
        t_surfaces=[22.5, 22.5, 22.5, 22.5],
        view_factors=[0.1, 0.2, 0.3, 0.4],
        round_output=False,
    )
    assert result.tr == pytest.approx(22.5, abs=1e-9)


def test_single_surface_with_view_factor_one() -> None:
    """Test that a surface with a view factor of 1 sets the result."""
    result = mean_radiant_tmp_surfaces(
        t_surfaces=[35.0, 10.0], view_factors=[1.0, 0.0], round_output=False
    )
    assert result.tr == pytest.approx(35.0, abs=1e-9)

    result = mean_radiant_tmp_surfaces(
        t_surfaces=[-40.0], view_factors=[1], round_output=False
    )
    assert result.tr == pytest.approx(-40.0, abs=1e-9)


def test_fourth_power_mean_is_above_the_linear_mean() -> None:
    """Test that the result lies between the linear mean and the hottest surface."""
    t_surfaces = np.array([5.0, 20.0, 60.0])
    view_factors = np.array([0.2, 0.5, 0.3])
    result = mean_radiant_tmp_surfaces(
        t_surfaces=t_surfaces, view_factors=view_factors, round_output=False
    )
    assert np.sum(t_surfaces * view_factors) < result.tr < t_surfaces.max()


def test_array_inputs() -> None:
    """Test two-dimensional inputs, one row per point."""
    t_surfaces = [[27.0, 17.0, 37.0], [20.0, 20.0, 20.0]]
    expected = [27.3, 20.0]

    # one row of view factors used for every point
    result = mean_radiant_tmp_surfaces(
        t_surfaces=t_surfaces, view_factors=[0.4, 0.3, 0.3]
    )
    assert isinstance(result.tr, np.ndarray)
    assert result.tr.shape == (2,)
    assert is_equal(result.tr, expected, 1e-9)

    # one row of view factors per point
    result = mean_radiant_tmp_surfaces(
        t_surfaces=np.array(t_surfaces),
        view_factors=np.array([[0.4, 0.3, 0.3], [0.2, 0.2, 0.6]]),
    )
    assert is_equal(result.tr, expected, 1e-9)

    # the same surfaces seen from two positions
    result = mean_radiant_tmp_surfaces(
        t_surfaces=[27.0, 17.0, 37.0],
        view_factors=[[0.4, 0.3, 0.3], [1.0, 0.0, 0.0]],
    )
    assert is_equal(result.tr, [27.3, 27.0], 1e-9)


def test_pandas_series() -> None:
    """Test that pandas Series are accepted."""
    result = mean_radiant_tmp_surfaces(
        t_surfaces=pd.Series([27.0, 17.0, 37.0]),
        view_factors=pd.Series([0.4, 0.3, 0.3]),
    )
    assert is_equal(result.tr, 27.3, 1e-9)


def test_ip_units() -> None:
    """Test that IP inputs and outputs are in °F."""
    result = mean_radiant_tmp_surfaces(
        t_surfaces=[80.6, 62.6, 98.6],
        view_factors=[0.4, 0.3, 0.3],
        units="IP",
        round_output=False,
    )
    assert result.tr == pytest.approx(27.2994571 * 9 / 5 + 32, abs=1e-5)

    result = mean_radiant_tmp_surfaces(
        t_surfaces=[80.6, 62.6, 98.6], view_factors=[0.4, 0.3, 0.3], units="ip"
    )
    assert is_equal(result.tr, 81.1, 1e-9)

    # the Units enum and a two-dimensional input
    result = mean_radiant_tmp_surfaces(
        t_surfaces=[[80.6, 62.6, 98.6], [68.0, 68.0, 68.0]],
        view_factors=[0.4, 0.3, 0.3],
        units=Units.IP,
    )
    assert is_equal(result.tr, [81.1, 68.0], 1e-9)

    # -300 °F is above absolute zero, -300 °C is not
    mean_radiant_tmp_surfaces(t_surfaces=[-300.0], view_factors=[1.0], units="IP")
    with pytest.raises(ValueError, match="absolute zero"):
        mean_radiant_tmp_surfaces(t_surfaces=[-300.0], view_factors=[1.0])
    with pytest.raises(ValueError, match="absolute zero"):
        mean_radiant_tmp_surfaces(t_surfaces=[-460.0], view_factors=[1.0], units="IP")


def test_round_output() -> None:
    """Test that round_output rounds to one decimal."""
    kwargs = {"t_surfaces": [27.0, 17.0, 37.0], "view_factors": [0.4, 0.3, 0.3]}
    rounded = mean_radiant_tmp_surfaces(**kwargs).tr
    raw = mean_radiant_tmp_surfaces(**kwargs, round_output=False).tr
    assert rounded == np.round(raw, 1)
    assert rounded != raw


def test_nan_returns_nan_for_that_point_only() -> None:
    """Test that a NaN gives NaN for its own point and does not raise."""
    result = mean_radiant_tmp_surfaces(
        t_surfaces=[[20.0, np.nan], [20.0, 30.0]], view_factors=[0.5, 0.5]
    )
    assert np.isnan(result.tr[0])
    assert is_equal(result.tr[1], 25.1, 1e-9)

    result = mean_radiant_tmp_surfaces(
        t_surfaces=[20.0, 30.0], view_factors=[[0.5, np.nan], [0.5, 0.5]]
    )
    assert np.isnan(result.tr[0])
    assert is_equal(result.tr[1], 25.1, 1e-9)

    assert np.isnan(
        mean_radiant_tmp_surfaces(t_surfaces=[np.nan, 30.0], view_factors=[0.5, 0.5]).tr
    )


@pytest.mark.parametrize(
    "view_factors",
    [
        [0.5, 0.4],
        [0.5, 0.6],
        [0.5, 0.498],
        [0.5, 0.502],
        [0.0, 0.0],
        [[0.5, 0.5], [0.5, 0.3]],
    ],
)
def test_view_factors_must_sum_to_one(view_factors) -> None:
    """Test that view factors that do not sum to 1 raise."""
    with pytest.raises(ValueError, match="must sum to 1"):
        mean_radiant_tmp_surfaces(t_surfaces=[20.0, 30.0], view_factors=view_factors)


@pytest.mark.parametrize(
    "view_factors",
    [[0.333, 0.333, 0.333], [0.3335, 0.3335, 0.334], [1 / 3, 1 / 3, 1 / 3]],
)
def test_view_factors_sum_within_tolerance(view_factors) -> None:
    """Test that a sum within 0.001 of 1 is accepted and not rescaled."""
    result = mean_radiant_tmp_surfaces(
        t_surfaces=[20.0, 20.0, 20.0], view_factors=view_factors, round_output=False
    )
    expected = (sum(view_factors) * 293.15**4) ** 0.25 - 273.15
    assert result.tr == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("view_factors", [[-0.1, 1.1], [1.2, -0.2], [1.5, 0.0]])
def test_view_factor_outside_zero_to_one(view_factors) -> None:
    """Test that a view factor below 0 or above 1 raises, even if the sum is 1."""
    with pytest.raises(ValueError, match="between 0 and 1"):
        mean_radiant_tmp_surfaces(t_surfaces=[20.0, 30.0], view_factors=view_factors)


def test_invalid_shapes() -> None:
    """Test that inputs with mismatched or missing surface axes raise."""
    with pytest.raises(ValueError, match="same number of surfaces"):
        mean_radiant_tmp_surfaces(t_surfaces=[20.0, 30.0], view_factors=[1.0])
    with pytest.raises(ValueError, match="same number of surfaces"):
        mean_radiant_tmp_surfaces(t_surfaces=[20.0, 30.0], view_factors=[0.2, 0.3, 0.5])
    with pytest.raises(ValueError, match="not single numbers"):
        mean_radiant_tmp_surfaces(t_surfaces=20.0, view_factors=1.0)
    with pytest.raises(ValueError, match="not single numbers"):
        mean_radiant_tmp_surfaces(t_surfaces=[20.0], view_factors=1.0)
    with pytest.raises(ValueError, match="incompatible for broadcasting"):
        mean_radiant_tmp_surfaces(
            t_surfaces=[[20.0, 30.0]] * 2, view_factors=[[0.5, 0.5]] * 3
        )


def test_infinite_values_raise() -> None:
    """Test that an infinite temperature or view factor raises."""
    with pytest.raises(ValueError, match="infinite"):
        mean_radiant_tmp_surfaces(t_surfaces=[20.0, np.inf], view_factors=[0.5, 0.5])
    with pytest.raises(ValueError, match="infinite"):
        mean_radiant_tmp_surfaces(t_surfaces=[20.0, 30.0], view_factors=[0.5, np.inf])


def test_temperature_at_or_below_absolute_zero_raises() -> None:
    """Test that a temperature at or below absolute zero raises."""
    for t in (-273.15, -300.0):
        with pytest.raises(ValueError, match="absolute zero"):
            mean_radiant_tmp_surfaces(t_surfaces=[20.0, t], view_factors=[0.5, 0.5])


def test_invalid_types() -> None:
    """Test that non-numeric inputs raise TypeError."""
    with pytest.raises(TypeError):
        mean_radiant_tmp_surfaces(t_surfaces="hot", view_factors=[0.5, 0.5])
    with pytest.raises(TypeError):
        mean_radiant_tmp_surfaces(t_surfaces=[20.0, 30.0], view_factors="half")
    with pytest.raises(TypeError):
        mean_radiant_tmp_surfaces(t_surfaces=["hot", 30.0], view_factors=[0.5, 0.5])
    with pytest.raises(TypeError):
        mean_radiant_tmp_surfaces(
            t_surfaces=[[20.0, 30.0], [20.0]], view_factors=[0.5, 0.5]
        )
    # numpy would convert these to float without an error
    with pytest.raises(TypeError):
        mean_radiant_tmp_surfaces(t_surfaces=["20", "30"], view_factors=[0.5, 0.5])
    with pytest.raises(TypeError):
        mean_radiant_tmp_surfaces(t_surfaces=[20.0, 30.0], view_factors=[True, False])
    with pytest.raises(TypeError):
        mean_radiant_tmp_surfaces(
            t_surfaces=[20.0, 30.0], view_factors=[0.5, 0.5], round_output="yes"
        )
    with pytest.raises(ValueError, match="Units"):
        mean_radiant_tmp_surfaces(
            t_surfaces=[20.0, 30.0], view_factors=[0.5, 0.5], units="K"
        )


def test_empty_and_three_dimensional_inputs() -> None:
    """Test an input without surfaces and an input with two leading axes."""
    with pytest.raises(ValueError, match="must sum to 1"):
        mean_radiant_tmp_surfaces(t_surfaces=[], view_factors=[])

    result = mean_radiant_tmp_surfaces(
        t_surfaces=np.full((2, 3, 2), 20.0), view_factors=[0.5, 0.5]
    )
    assert result.tr.shape == (2, 3)
    assert is_equal(result.tr, np.full((2, 3), 20.0), 1e-9)
