import warnings

import numpy as np
import pytest
from scipy.optimize import brentq

from pythermalcomfort.classes_input import SportsHeatStressInputs
from pythermalcomfort.classes_return import SportsHeatStressRisk
from pythermalcomfort.models import phs
from pythermalcomfort.models.sports_heat_stress_risk import (
    _PHS_IDX_SWEAT_LOSS_G,
    _PHS_IDX_T_CR,
    ADULT_SWEAT_LOSS_LIMIT_G,
    SWEAT_LOSS_LIMIT_G_PER_M2,
    T_ABSOLUTE_EXTREME,
    ProfileSport,
    Sports,
    _body_surface_area,
    _calc_risk_single_value,
    _phs_scalar,
    _ProfileSportValues,
    sports_heat_stress_risk,
)


@pytest.mark.parametrize(
    ("tdb", "tr", "rh", "vr", "sport", "expected_risk"),
    [
        # Moderate temperature
        (33, 20, 40, 2, Sports.MTB, 1.8),
        # High temperature
        (40, 20, 40, 2, Sports.MTB, 3.3),
        # Low temperature (low risk)
        (10, 20, 40, 2, Sports.MTB, 1.0),
        # Very high temperature (extreme risk)
        (60, 20, 40, 2, Sports.MTB, 4.9),
        # Different sport
        (35, 35, 50, 0.5, Sports.RUNNING, 2.1),
    ],
)
def test_sports_heat_stress_risk_scalar(tdb, tr, rh, vr, sport, expected_risk):
    """Test sports heat stress risk calculation with scalar inputs."""
    result = sports_heat_stress_risk(tdb=tdb, tr=tr, rh=rh, vr=vr, sport=sport)

    # Verify return type is the dataclass
    assert isinstance(result, SportsHeatStressRisk)
    # For scalar inputs, numpy.vectorize returns numpy scalars (0-d arrays)
    assert isinstance(result.t_medium, (float, np.ndarray))
    assert isinstance(result.t_high, (float, np.ndarray))
    assert isinstance(result.t_extreme, (float, np.ndarray))
    assert isinstance(result.recommendation, (str, np.ndarray))

    # Verify expected risk level - convert to float for comparison
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert risk_value == pytest.approx(expected_risk, rel=0.01)


def test_sports_heat_stress_risk_array_clamps_vr_to_sport_minimum():
    """Test that array wind speed inputs are clamped elementwise to the sport minimum."""
    tdb = np.array([30, 35, 40])
    tr = np.array([30, 35, 40])
    rh = np.array([40, 50, 60])
    vr = np.array([0.5, 2.0, 2.5])
    vr_effective = np.maximum(vr, Sports.RUNNING.vr)

    result = sports_heat_stress_risk(tdb=tdb, tr=tr, rh=rh, vr=vr, sport=Sports.RUNNING)
    expected = sports_heat_stress_risk(
        tdb=tdb,
        tr=tr,
        rh=rh,
        vr=vr_effective,
        sport=Sports.RUNNING,
    )

    np.testing.assert_allclose(
        np.asarray(result.risk_level_interpolated, dtype=float),
        np.asarray(expected.risk_level_interpolated, dtype=float),
    )
    np.testing.assert_allclose(
        np.asarray(result.t_medium, dtype=float),
        np.asarray(expected.t_medium, dtype=float),
    )
    np.testing.assert_allclose(
        np.asarray(result.t_high, dtype=float),
        np.asarray(expected.t_high, dtype=float),
    )
    np.testing.assert_allclose(
        np.asarray(result.t_extreme, dtype=float),
        np.asarray(expected.t_extreme, dtype=float),
    )
    np.testing.assert_array_equal(
        np.asarray(result.recommendation), np.asarray(expected.recommendation)
    )


def test_sports_heat_stress_risk_array():
    """Test sports heat stress risk calculation with array inputs (lists)."""
    t = [40, 40]
    rh = 40
    v = 2
    tr = 20
    result = sports_heat_stress_risk(tdb=t, tr=tr, rh=rh, vr=v, sport=Sports.MTB)

    # Verify return type
    assert isinstance(result, SportsHeatStressRisk)

    # Verify array outputs - numpy.vectorize returns numpy arrays
    np.testing.assert_allclose(
        result.risk_level_interpolated,
        [3.3, 3.3],
        rtol=0.01,
        atol=0.01,
    )
    assert isinstance(result.t_medium, (list, np.ndarray))
    assert isinstance(result.t_high, (list, np.ndarray))
    assert isinstance(result.t_extreme, (list, np.ndarray))
    assert len(result.t_medium) == 2
    assert len(result.t_high) == 2
    assert len(result.t_extreme) == 2


def test_sports_heat_stress_risk_numpy_array():
    """Test sports heat stress risk calculation with NumPy array inputs."""
    t = np.array([30, 35, 40])
    rh = np.array([40, 50, 60])
    v = np.array([0.5, 1.0, 1.5])
    tr = np.array([30, 35, 40])
    result = sports_heat_stress_risk(tdb=t, tr=tr, rh=rh, vr=v, sport=Sports.RUNNING)

    # Verify return type
    assert isinstance(result, SportsHeatStressRisk)

    # Verify outputs are numpy arrays (from numpy.vectorize)
    assert isinstance(result.risk_level_interpolated, (list, np.ndarray))
    assert isinstance(result.t_medium, (list, np.ndarray))
    assert isinstance(result.t_high, (list, np.ndarray))
    assert isinstance(result.t_extreme, (list, np.ndarray))
    assert isinstance(result.recommendation, (list, np.ndarray))

    # Verify correct array length
    assert len(result.risk_level_interpolated) == 3
    assert len(result.t_medium) == 3
    assert len(result.t_high) == 3
    assert len(result.t_extreme) == 3
    assert len(result.recommendation) == 3

    # Verify all values are valid
    for risk in result.risk_level_interpolated:
        assert 1 <= risk <= 4.9


def test_sports_heat_stress_risk_different_sports():
    """Test that different sports produce different risk levels."""
    t = 35
    rh = 50
    v = 0.5
    tr = 35

    result_running = sports_heat_stress_risk(
        tdb=t, tr=tr, rh=rh, vr=v, sport=Sports.RUNNING
    )
    result_walking = sports_heat_stress_risk(
        tdb=t, tr=tr, rh=rh, vr=v, sport=Sports.WALKING
    )

    # Running has higher metabolic rate, so should have higher risk at same conditions
    assert isinstance(result_running, SportsHeatStressRisk)
    assert isinstance(result_walking, SportsHeatStressRisk)
    # Both should return valid risk levels
    assert 1 <= result_running.risk_level_interpolated <= 4.9
    assert 1 <= result_walking.risk_level_interpolated <= 4.9


def test_sports_heat_stress_risk_invalid_inputs():
    """Test that invalid inputs raise appropriate errors."""
    # Test invalid humidity (> 100%)
    with pytest.raises(
        ValueError, match="Relative humidity.*must be between 0 and 100"
    ):
        sports_heat_stress_risk(tdb=30, tr=30, rh=150, vr=0.5, sport=Sports.RUNNING)

    # Test invalid humidity (< 0%)
    with pytest.raises(
        ValueError, match="Relative humidity.*must be between 0 and 100"
    ):
        sports_heat_stress_risk(tdb=30, tr=30, rh=-10, vr=0.5, sport=Sports.RUNNING)

    # Test invalid air speed (negative)
    with pytest.raises(ValueError, match="Relative air speed.*must be non-negative"):
        sports_heat_stress_risk(tdb=30, tr=30, rh=50, vr=-1, sport=Sports.RUNNING)

    # Test invalid sport type
    with pytest.raises(
        TypeError,
        match="sport must be a _SportsValues instance from the Sports dataclass",
    ):
        sports_heat_stress_risk(tdb=30, tr=30, rh=50, vr=0.5, sport="invalid")


def test_sports_heat_stress_risk_broadcasting_incompatibility():
    """Test that incompatible array shapes raise appropriate broadcasting errors."""
    # Test incompatible array shapes (length mismatch)
    with pytest.raises(ValueError, match="not broadcastable"):
        sports_heat_stress_risk(
            tdb=[30, 35, 40],  # length 3
            tr=30,
            rh=[40, 50],  # length 2 - incompatible!
            vr=0.5,
            sport=Sports.SOCCER,
        )

    # Test another incompatible combination
    with pytest.raises(ValueError, match="not broadcastable"):
        sports_heat_stress_risk(
            tdb=[30, 35],
            tr=[30, 35, 40, 45],  # length 4 - incompatible with tdb!
            rh=50,
            vr=0.5,
            sport=Sports.TENNIS,
        )


def test_sports_heat_stress_risk_broadcasting():
    """Test that broadcasting works correctly with different input shapes."""
    # Test broadcasting with different array shapes
    result = sports_heat_stress_risk(
        tdb=[30, 35, 40], tr=30, rh=[40, 50, 60], vr=0.5, sport=Sports.SOCCER
    )

    assert isinstance(result, SportsHeatStressRisk)
    assert len(result.risk_level_interpolated) == 3
    assert len(result.t_medium) == 3
    assert len(result.t_high) == 3
    assert len(result.t_extreme) == 3


def test_sports_heat_stress_risk_dataclass_fields():
    """Test that the returned dataclass has all expected fields."""
    result = sports_heat_stress_risk(tdb=35, tr=35, rh=50, vr=0.5, sport=Sports.TENNIS)

    # Verify all required fields are present
    assert hasattr(result, "risk_level_interpolated")
    assert hasattr(result, "t_medium")
    assert hasattr(result, "t_high")
    assert hasattr(result, "t_extreme")
    assert hasattr(result, "recommendation")

    # Convert numpy scalars to Python types for comparison
    t_medium = float(np.asarray(result.t_medium).item())
    t_high = float(np.asarray(result.t_high).item())
    t_extreme = float(np.asarray(result.t_extreme).item())

    # Verify threshold order (t_medium < t_high < t_extreme)
    assert t_medium < t_high
    assert t_high < t_extreme

    # Verify recommendation is a non-empty string (may be numpy array)
    recommendation = str(np.asarray(result.recommendation).item())
    assert len(recommendation) > 0


def test_sports_heat_stress_risk_recommendations():
    """Test that recommendations are appropriate for different risk levels."""
    # Test low risk (risk level 1.0-2.0)
    result_low = sports_heat_stress_risk(
        tdb=20, tr=20, rh=50, vr=0.5, sport=Sports.RUNNING
    )
    assert "Increase hydration & modify clothing" == str(result_low.recommendation)
    assert 1.0 <= result_low.risk_level_interpolated < 2.0

    # Test medium risk (risk level 2.0-3.0)
    result_medium = sports_heat_stress_risk(
        tdb=35, tr=34, rh=30, vr=0.5, sport=Sports.RUNNING
    )
    assert 2.0 <= result_medium.risk_level_interpolated < 3.0
    assert "Increase frequency and/or duration of rest breaks" == str(
        result_medium.recommendation
    )

    # Test high risk (risk level 3.0-4.0)
    result_high = sports_heat_stress_risk(
        tdb=40, tr=35, rh=30, vr=0.5, sport=Sports.RUNNING
    )
    assert 3.0 <= result_high.risk_level_interpolated < 4.0
    assert "Apply active cooling strategies" == str(result_high.recommendation)

    # Test medium risk near high boundary (risk level 2.0-3.0)
    result = sports_heat_stress_risk(tdb=38, tr=38, rh=40, vr=0.5, sport=Sports.RUNNING)
    assert 2.0 <= result.risk_level_interpolated < 3.0
    assert "Increase frequency and/or duration of rest breaks" == str(
        result.recommendation
    )

    # Test extreme risk (risk level = 4.9 at the upper temperature anchor)
    result_extreme = sports_heat_stress_risk(
        tdb=50, tr=50, rh=50, vr=0.5, sport=Sports.RUNNING
    )
    assert "Consider suspending play" in str(result_extreme.recommendation)
    assert result_extreme.risk_level_interpolated == pytest.approx(4.9, rel=1e-3)


def test_sports_heat_stress_risk_array_recommendations():
    """Test that array inputs produce array recommendations."""
    result = sports_heat_stress_risk(
        tdb=[20, 35, 45],
        tr=[20, 35, 45],
        rh=[50, 50, 50],
        vr=[0.5, 0.5, 0.5],
        sport=Sports.SOCCER,
    )

    # Verify recommendations is an array (numpy array or list)
    assert isinstance(result.recommendation, (list, np.ndarray))
    assert len(result.recommendation) == 3

    # Verify each recommendation is a string (may be numpy string)
    for rec in result.recommendation:
        rec_str = (
            str(rec) if isinstance(rec, (str, np.str_)) else str(np.asarray(rec).item())
        )
        assert len(rec_str) > 0


def test_sports_heat_stress_risk_threshold_capping():
    """Test that threshold temperatures are properly capped at min/max bounds."""
    # Test conditions that should trigger maximum threshold capping
    # Very high humidity and temperature should cap thresholds
    result_high = sports_heat_stress_risk(
        tdb=45, tr=45, rh=90, vr=0.1, sport=Sports.RUNNING
    )

    # Verify thresholds respect maximum bounds (from implementation)
    # max_t_low = 34.5, max_t_medium = 39, max_t_high = 43.5
    assert result_high.t_medium <= 34.5
    assert result_high.t_high <= 39.0
    assert result_high.t_extreme <= 43.5

    # Test conditions that should trigger minimum threshold capping
    # Low humidity and low temperature should set minimum thresholds
    result_low = sports_heat_stress_risk(
        tdb=25, tr=25, rh=10, vr=2.0, sport=Sports.WALKING
    )

    # Verify thresholds respect minimum bounds (from implementation)
    # min_t_medium = 23, min_t_high = 25, min_t_extreme = 26
    assert result_low.t_medium >= 23.0
    assert result_low.t_high >= 25.0
    assert result_low.t_extreme >= 26.0

    # Verify threshold ordering is always maintained
    assert result_high.t_medium < result_high.t_high < result_high.t_extreme
    assert result_low.t_medium < result_low.t_high < result_low.t_extreme


def test_sports_heat_stress_risk_edge_temperature_ranges():
    """Test risk calculation at temperature boundary conditions."""
    # Test very low temperature (should be low risk, risk_level = 1)
    result_very_low = sports_heat_stress_risk(
        tdb=15, tr=15, rh=50, vr=0.5, sport=Sports.RUNNING
    )
    assert result_very_low.risk_level_interpolated == pytest.approx(1.0, abs=0.01)

    # Test very high temperature (should be capped at the upper extreme risk level)
    result_very_high = sports_heat_stress_risk(
        tdb=50, tr=50, rh=50, vr=0.5, sport=Sports.RUNNING
    )
    assert result_very_high.risk_level_interpolated == pytest.approx(4.9, abs=0.01)


def test_sports_heat_stress_risk_extreme_interpolation():
    """Test interpolation within the extreme risk range up to 4.9."""
    anchor_result = sports_heat_stress_risk(
        tdb=43.5, tr=20, rh=0, vr=10, sport=Sports.FISHING
    )
    assert anchor_result.t_extreme == pytest.approx(43.5, abs=0.01)
    assert anchor_result.risk_level_interpolated == pytest.approx(4.0, abs=0.01)

    mid_result = sports_heat_stress_risk(
        tdb=45.0, tr=20, rh=0, vr=10, sport=Sports.FISHING
    )
    assert mid_result.t_extreme == pytest.approx(43.5, abs=0.01)
    assert mid_result.risk_level_interpolated == pytest.approx(4.2, abs=0.01)

    capped_result = sports_heat_stress_risk(
        tdb=50.0, tr=20, rh=0, vr=10, sport=Sports.FISHING
    )
    assert capped_result.risk_level_interpolated == pytest.approx(4.9, abs=0.01)


def test_sports_heat_stress_risk_extreme_interpolation_uses_lower_model_threshold():
    """Test that severe conditions start extreme interpolation below 43.5°C."""
    base_result = sports_heat_stress_risk(
        tdb=45.0, tr=45.0, rh=100, vr=0, sport=Sports.RUNNING
    )
    severe_result = sports_heat_stress_risk(
        tdb=45.0, tr=50.0, rh=100, vr=0, sport=Sports.RUNNING
    )

    assert severe_result.t_extreme < 43.5
    assert severe_result.risk_level_interpolated >= 4.0
    assert severe_result.risk_level_interpolated >= base_result.risk_level_interpolated


def test_sports_croquet_values():
    """Test Croquet preset values."""
    assert (Sports.CROQUET.clo, Sports.CROQUET.met, Sports.CROQUET.vr) == (
        0.7,
        4.5,
        0.5,
    )
    assert Sports.CROQUET.duration == 90


def test_sports_heat_stress_risk_all_sports():
    """Test that all predefined sports in Sports dataclass work correctly."""
    # Get all sport attributes from Sports dataclass
    all_sports = [
        Sports.ABSEILING,
        Sports.ARCHERY,
        Sports.AUSTRALIAN_FOOTBALL,
        Sports.BASEBALL,
        Sports.BASKETBALL,
        Sports.BOWLS,
        Sports.CANOEING,
        Sports.CRICKET,
        Sports.CROQUET,
        Sports.CYCLING,
        Sports.EQUESTRIAN,
        Sports.FIELD_ATHLETICS,
        Sports.FIELD_HOCKEY,
        Sports.FISHING,
        Sports.GOLF,
        Sports.HORSEBACK,
        Sports.KAYAKING,
        Sports.RUNNING,
        Sports.MTB,
        Sports.NETBALL,
        Sports.OZTAG,
        Sports.PICKLEBALL,
        Sports.CLIMBING,
        Sports.ROWING,
        Sports.RUGBY_LEAGUE,
        Sports.RUGBY_UNION,
        Sports.SAILING,
        Sports.SHOOTING,
        Sports.SOCCER,
        Sports.SOFTBALL,
        Sports.TENNIS,
        Sports.TOUCH,
        Sports.VOLLEYBALL,
        Sports.WALKING,
    ]

    # Test moderate conditions with each sport
    tdb, tr, rh, vr = 32, 32, 50, 0.5

    for sport in all_sports:
        result = sports_heat_stress_risk(tdb=tdb, tr=tr, rh=rh, vr=vr, sport=sport)

        # Verify all sports return valid results
        assert isinstance(result, SportsHeatStressRisk)
        assert isinstance(result.risk_level_interpolated, (float, np.ndarray))
        # Convert to float for comparison
        risk_value = float(np.asarray(result.risk_level_interpolated).item())
        assert 1 <= risk_value <= 4.9
        assert isinstance(result.t_medium, (float, np.ndarray))
        assert isinstance(result.t_high, (float, np.ndarray))
        assert isinstance(result.t_extreme, (float, np.ndarray))
        assert isinstance(result.recommendation, (str, np.ndarray))

        # Verify threshold ordering - convert to float for comparison
        t_medium = float(np.asarray(result.t_medium).item())
        t_high = float(np.asarray(result.t_high).item())
        t_extreme = float(np.asarray(result.t_extreme).item())
        assert t_medium < t_high < t_extreme


@pytest.mark.parametrize(
    ("tdb", "tr", "rh", "vr", "sport"),
    [
        # Boundary: rh = 0% (minimum humidity)
        (30, 30, 0, 0.5, Sports.RUNNING),
        # Boundary: rh = 100% (maximum humidity)
        (30, 30, 100, 0.5, Sports.RUNNING),
        # Boundary: vr = 0 (no air movement)
        (30, 30, 50, 0, Sports.SOCCER),
        # Boundary: very low vr
        (30, 30, 50, 0.01, Sports.TENNIS),
        # Combination: high temp, high humidity, no wind
        (40, 40, 100, 0, Sports.RUNNING),
        # Combination: low temp, low humidity, high wind
        (20, 20, 0, 5.0, Sports.CYCLING),
    ],
)
def test_sports_heat_stress_risk_boundary_values(tdb, tr, rh, vr, sport):
    """Test sports heat stress risk with boundary and edge case values."""
    result = sports_heat_stress_risk(tdb=tdb, tr=tr, rh=rh, vr=vr, sport=sport)

    # Verify function handles boundary values correctly
    assert isinstance(result, SportsHeatStressRisk)
    assert isinstance(result.risk_level_interpolated, (float, np.ndarray))
    # Convert to float for comparison
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 1 <= risk_value <= 4.9
    assert isinstance(result.t_medium, (float, np.ndarray))
    assert isinstance(result.t_high, (float, np.ndarray))
    assert isinstance(result.t_extreme, (float, np.ndarray))
    assert isinstance(result.recommendation, (str, np.ndarray))

    # Verify threshold ordering is maintained - convert to float for comparison
    t_medium = float(np.asarray(result.t_medium).item())
    t_high = float(np.asarray(result.t_high).item())
    t_extreme = float(np.asarray(result.t_extreme).item())
    assert t_medium < t_high < t_extreme

    # Verify no NaN values
    assert not np.isnan(risk_value)
    assert not np.isnan(t_medium)
    assert not np.isnan(t_high)
    assert not np.isnan(t_extreme)


def test_sports_heat_stress_risk_extreme_negative_wind_speed():
    """Test that extreme negative wind speeds raise ValueError."""
    with pytest.raises(ValueError, match="Relative air speed.*must be non-negative"):
        sports_heat_stress_risk(tdb=30, tr=30, rh=50, vr=-10.5, sport=Sports.RUNNING)

    with pytest.raises(ValueError, match="Relative air speed.*must be non-negative"):
        sports_heat_stress_risk(tdb=30, tr=30, rh=50, vr=-0.001, sport=Sports.SOCCER)


def test_sports_heat_stress_risk_very_large_wind_speed():
    """Test that very large wind speeds are handled correctly."""
    # Very high wind speed (hurricane force)
    result = sports_heat_stress_risk(
        tdb=30, tr=30, rh=50, vr=50.0, sport=Sports.CYCLING
    )
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 1 <= risk_value <= 4.9

    # Extreme wind speed
    result = sports_heat_stress_risk(
        tdb=35, tr=35, rh=60, vr=100.0, sport=Sports.SAILING
    )
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 1 <= risk_value <= 4.9


def test_sports_heat_stress_risk_extreme_cold_temperatures():
    """Test behavior with extreme cold temperatures (Arctic/Antarctic conditions)."""
    # Arctic winter conditions
    result = sports_heat_stress_risk(
        tdb=-40, tr=-40, rh=50, vr=5.0, sport=Sports.RUNNING
    )
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    # Should be low risk (1) for extreme cold
    assert risk_value == pytest.approx(1.0, abs=0.01)

    # Extreme sub-zero temperature
    result = sports_heat_stress_risk(
        tdb=-20, tr=-20, rh=30, vr=1.0, sport=Sports.WALKING
    )
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert risk_value == pytest.approx(1.0, abs=0.01)


def test_sports_heat_stress_risk_extreme_hot_temperatures():
    """Test behavior with extremely high temperatures (> 60°C)."""
    # Death Valley extreme heat
    result = sports_heat_stress_risk(tdb=70, tr=70, rh=10, vr=0.5, sport=Sports.WALKING)
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    # Should be capped at the upper extreme risk level
    assert risk_value == pytest.approx(4.9, abs=0.01)

    # Industrial environment extreme heat
    result = sports_heat_stress_risk(tdb=80, tr=80, rh=50, vr=0.1, sport=Sports.RUNNING)
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert risk_value == pytest.approx(4.9, abs=0.01)


def test_sports_heat_stress_risk_zero_values():
    """Test with zero values for environmental parameters."""
    # All zeros (except reasonable tdb)
    result = sports_heat_stress_risk(tdb=0, tr=0, rh=0, vr=0, sport=Sports.WALKING)
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 1 <= risk_value <= 4.9

    # Zero humidity and wind
    result = sports_heat_stress_risk(tdb=25, tr=25, rh=0, vr=0, sport=Sports.SOCCER)
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 1 <= risk_value <= 4.9


def test_sports_heat_stress_risk_very_small_positive_values():
    """Test with very small positive values near zero."""
    result = sports_heat_stress_risk(
        tdb=0.001, tr=0.001, rh=0.001, vr=0.001, sport=Sports.RUNNING
    )
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 1 <= risk_value <= 4.9

    # Very small but valid humidity
    result = sports_heat_stress_risk(
        tdb=20, tr=20, rh=0.1, vr=0.01, sport=Sports.TENNIS
    )
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 1 <= risk_value <= 4.9


def test_sports_heat_stress_risk_float_precision_edge_cases():
    """Test float precision edge cases."""
    # Temperature at exact boundary values (from model constants)
    result = sports_heat_stress_risk(
        tdb=21.0, tr=21.0, rh=50, vr=0.5, sport=Sports.RUNNING
    )
    assert isinstance(result, SportsHeatStressRisk)

    # Humidity at exact 100%
    result = sports_heat_stress_risk(
        tdb=30, tr=30, rh=100.0, vr=0.5, sport=Sports.SOCCER
    )
    assert isinstance(result, SportsHeatStressRisk)

    # Very high precision values
    result = sports_heat_stress_risk(
        tdb=33.123456789,
        tr=33.987654321,
        rh=55.5555555,
        vr=1.11111111,
        sport=Sports.CYCLING,
    )
    assert isinstance(result, SportsHeatStressRisk)


def test_sports_heat_stress_risk_large_array():
    """Test with large arrays (performance and correctness)."""
    # Create large arrays
    size = 100
    tdb_array = np.linspace(10, 45, size)
    tr_array = np.linspace(10, 45, size)
    rh_array = np.full(size, 50)
    vr_array = np.full(size, 0.5)

    result = sports_heat_stress_risk(
        tdb=tdb_array, tr=tr_array, rh=rh_array, vr=vr_array, sport=Sports.RUNNING
    )

    assert isinstance(result, SportsHeatStressRisk)
    assert len(result.risk_level_interpolated) == size
    assert len(result.t_medium) == size
    assert len(result.t_high) == size
    assert len(result.t_extreme) == size
    assert len(result.recommendation) == size

    # Verify all values are valid
    for i in range(size):
        risk = float(np.asarray(result.risk_level_interpolated[i]).item())
        assert 1 <= risk <= 4.9
        assert not np.isnan(risk)


def test_sports_heat_stress_risk_mixed_extreme_conditions():
    """Test combinations of extreme conditions."""
    # High temp + high humidity + no wind (worst case)
    result = sports_heat_stress_risk(tdb=45, tr=50, rh=100, vr=0, sport=Sports.RUNNING)
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 4.0 <= risk_value <= 4.9

    # High temp + low humidity + high wind (best cooling case)
    result = sports_heat_stress_risk(tdb=40, tr=40, rh=5, vr=10.0, sport=Sports.CYCLING)
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 1 <= risk_value <= 4.9

    # Cold + high humidity + high wind (hypothermia risk, but not heat stress)
    result = sports_heat_stress_risk(
        tdb=-10, tr=-10, rh=100, vr=15.0, sport=Sports.RUNNING
    )
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert risk_value == pytest.approx(1.0, abs=0.01)


def test_sports_heat_stress_risk_radiant_temperature_extremes():
    """Test with extreme differences between air and radiant temperature."""
    # Very high radiant temperature (direct sunlight)
    result = sports_heat_stress_risk(tdb=30, tr=70, rh=40, vr=0.5, sport=Sports.TENNIS)
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 1 <= risk_value <= 4.9

    # Very low radiant temperature (shade)
    result = sports_heat_stress_risk(tdb=35, tr=20, rh=50, vr=0.5, sport=Sports.SOCCER)
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 1 <= risk_value <= 4.9

    # Extreme radiant heat (hot surfaces)
    result = sports_heat_stress_risk(tdb=30, tr=80, rh=30, vr=1.0, sport=Sports.RUNNING)
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 1 <= risk_value <= 4.9


def test_sports_heat_stress_risk_negative_radiant_temperature():
    """Test with negative radiant temperatures."""
    # Cold radiant surfaces
    result = sports_heat_stress_risk(tdb=20, tr=-5, rh=40, vr=0.5, sport=Sports.WALKING)
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert 1 <= risk_value <= 4.9

    # Very cold radiant surfaces
    result = sports_heat_stress_risk(
        tdb=10, tr=-30, rh=50, vr=1.0, sport=Sports.RUNNING
    )
    assert isinstance(result, SportsHeatStressRisk)
    risk_value = float(np.asarray(result.risk_level_interpolated).item())
    assert risk_value == pytest.approx(1.0, abs=0.01)


def test_sports_heat_stress_risk_array_with_negative_wind_speeds():
    """Test that arrays containing negative wind speeds raise ValueError."""
    with pytest.raises(ValueError, match="Relative air speed.*must be non-negative"):
        sports_heat_stress_risk(
            tdb=[30, 35, 40],
            tr=[30, 35, 40],
            rh=[50, 50, 50],
            vr=[0.5, -1.0, 0.5],  # One negative value
            sport=Sports.RUNNING,
        )

    with pytest.raises(ValueError, match="Relative air speed.*must be non-negative"):
        sports_heat_stress_risk(
            tdb=[25, 30],
            tr=[25, 30],
            rh=[40, 50],
            vr=[-0.1, -0.2],  # All negative values
            sport=Sports.SOCCER,
        )


def test_sports_heat_stress_risk_array_with_invalid_humidity():
    """Test that arrays with invalid humidity values raise ValueError."""
    # Humidity > 100%
    with pytest.raises(
        ValueError, match="Relative humidity.*must be between 0 and 100"
    ):
        sports_heat_stress_risk(
            tdb=[30, 35, 40],
            tr=[30, 35, 40],
            rh=[50, 101, 60],  # One value > 100
            vr=[0.5, 0.5, 0.5],
            sport=Sports.TENNIS,
        )

    # Humidity < 0%
    with pytest.raises(
        ValueError, match="Relative humidity.*must be between 0 and 100"
    ):
        sports_heat_stress_risk(
            tdb=[25, 30],
            tr=[25, 30],
            rh=[-5, 50],  # One negative value
            vr=[0.5, 0.5],
            sport=Sports.RUNNING,
        )


def test_sports_heat_stress_risk_single_element_array():
    """Test with single-element arrays (should behave like scalar)."""
    result_array = sports_heat_stress_risk(
        tdb=[30], tr=[30], rh=[50], vr=[0.5], sport=Sports.RUNNING
    )
    result_scalar = sports_heat_stress_risk(
        tdb=30, tr=30, rh=50, vr=0.5, sport=Sports.RUNNING
    )

    # Both should return valid results
    assert isinstance(result_array, SportsHeatStressRisk)
    assert isinstance(result_scalar, SportsHeatStressRisk)

    # Values should be approximately equal
    risk_array = float(np.asarray(result_array.risk_level_interpolated).flat[0])
    risk_scalar = float(np.asarray(result_scalar.risk_level_interpolated).item())
    assert risk_array == pytest.approx(risk_scalar, rel=1e-5)


def test_sports_heat_stress_risk_inf_values():
    """Test that infinite values are handled or rejected appropriately."""
    # Positive infinity should likely cause issues in the model
    # This tests robustness - behavior may vary depending on implementation
    try:
        result = sports_heat_stress_risk(
            tdb=np.inf, tr=30, rh=50, vr=0.5, sport=Sports.RUNNING
        )
        # If it doesn't raise an error, ensure result is still valid
        assert isinstance(result, SportsHeatStressRisk)
    except (ValueError, RuntimeError, Warning):
        # It's acceptable to raise an error for infinity
        pass

    # Negative infinity
    try:
        result = sports_heat_stress_risk(
            tdb=-np.inf, tr=30, rh=50, vr=0.5, sport=Sports.WALKING
        )
        # Should treat as extreme cold (risk = 1)
        if isinstance(result, SportsHeatStressRisk):
            risk_value = float(np.asarray(result.risk_level_interpolated).item())
            assert risk_value == pytest.approx(1.0, abs=0.01)
    except (ValueError, RuntimeError, Warning):
        # It's acceptable to raise an error for infinity
        pass


def test_sports_heat_stress_risk_stress_gradient():
    """Test that risk increases monotonically with temperature (for fixed conditions)."""
    temps = [20, 25, 30, 35, 40, 45]
    risks = []

    for temp in temps:
        result = sports_heat_stress_risk(
            tdb=temp, tr=temp, rh=50, vr=0.5, sport=Sports.RUNNING
        )
        risk_value = float(np.asarray(result.risk_level_interpolated).item())
        risks.append(risk_value)

    # Risk should generally increase with temperature
    # (allowing for some flatness at the extremes where risk is capped at 1 or 4.9)
    for i in range(1, len(risks)):
        assert risks[i] >= risks[i - 1], (
            f"Risk decreased from {risks[i - 1]} to {risks[i]} when temperature increased from {temps[i - 1]} to {temps[i]}"
        )


def _public_phs(tdb, tr, vr, rh, sport):
    """Call public phs() exactly as the solvers did before the scalar shortcut."""
    return phs(
        tdb=tdb,
        tr=tr,
        v=vr,
        rh=rh,
        met=sport.met,
        clo=sport.clo,
        posture="standing",
        duration=sport.duration,
        round_output=False,
        limit_inputs=False,
        acclimatized=100,
        i_mst=0.4,
    )


_REGRESSION_SPORTS = [
    Sports.RUNNING,
    Sports.MTB,
    Sports.SOCCER,
    Sports.GOLF,
    Sports.SAILING,
    Sports.FISHING,
]
_REGRESSION_CONDITIONS = [
    # (tdb, tr, rh, vr)
    (24, 24, 20, 0.5),
    (28, 35, 60, 1.0),
    (32, 50, 40, 2.0),
    (36, 36, 80, 0.3),
    (40, 60, 15, 3.0),
    (45, 45, 50, 1.5),
]


@pytest.mark.parametrize("sport", _REGRESSION_SPORTS)
@pytest.mark.parametrize(("tdb", "tr", "rh", "vr"), _REGRESSION_CONDITIONS)
def test_phs_scalar_matches_public_phs(tdb, tr, rh, vr, sport):
    """The scalar kernel shortcut must reproduce the public phs() outputs."""
    expected = _public_phs(tdb, tr, vr, rh, sport)
    result = _phs_scalar(tdb=tdb, tr=tr, rh=rh, vr=vr, sport=sport)

    np.testing.assert_allclose(
        result[_PHS_IDX_SWEAT_LOSS_G], expected.sweat_loss_g, rtol=1e-9
    )
    np.testing.assert_allclose(result[_PHS_IDX_T_CR], expected.t_cr, rtol=1e-9)


@pytest.mark.parametrize("sport", _REGRESSION_SPORTS)
@pytest.mark.parametrize(("tdb", "tr", "rh", "vr"), _REGRESSION_CONDITIONS)
def test_risk_thresholds_match_public_phs_solver(tdb, tr, rh, vr, sport):
    """Thresholds found with the scalar kernel match those found via phs()."""

    def water_loss(x):
        sl = float(_public_phs(x, tr, vr, rh, sport).sweat_loss_g)
        return sl / sport.duration * 45.0 - ADULT_SWEAT_LOSS_LIMIT_G

    def core(x):
        return float(_public_phs(x, tr, vr, rh, sport).t_cr) - 40

    def solve(func, upper, lower):
        for lo, hi in [(0, 36), (20, 50)]:
            try:
                return brentq(func, lo, hi)
            except ValueError:
                continue
        return lower if func(0) > 0 else upper

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _, t_medium, _, t_extreme, _ = _calc_risk_single_value(
            tdb=tdb, tr=tr, rh=rh, vr=vr, sport=sport
        )

    expected_medium = min(max(solve(water_loss, 34.5, 23), 23), 34.5)
    expected_extreme = min(max(solve(core, 43.5, 26), 26), 43.5)

    assert t_medium == pytest.approx(round(expected_medium, 1), abs=1e-9)
    assert t_extreme == pytest.approx(round(expected_extreme, 1), abs=1e-9)


# ---------------------------------------------------------------------------
# Population profiles
# ---------------------------------------------------------------------------

PAEDIATRIC_PROFILES = [
    ProfileSport.AGE_7_TO_9,
    ProfileSport.AGE_10_TO_13,
    ProfileSport.AGE_14_TO_17,
]


def test_default_profile_is_adult():
    """Omitting profile must reproduce the historical adult-only behaviour."""
    without = sports_heat_stress_risk(tdb=33, tr=35, rh=50, vr=1.0, sport=Sports.SOCCER)
    with_adult = sports_heat_stress_risk(
        tdb=33, tr=35, rh=50, vr=1.0, sport=Sports.SOCCER, profile=ProfileSport.ADULT
    )
    assert without.risk_level_interpolated == with_adult.risk_level_interpolated
    assert without.t_medium == with_adult.t_medium
    assert without.t_high == with_adult.t_high
    assert without.t_extreme == with_adult.t_extreme


def test_adult_sweat_limit_is_derived_per_unit_skin_area():
    """Adults are held to the same grams per square metre as every other profile."""
    adult = ProfileSport.ADULT
    area = _body_surface_area(adult.height, adult.weight)
    assert adult.sweat_loss_g_threshold == pytest.approx(
        SWEAT_LOSS_LIMIT_G_PER_M2 * area
    )
    assert adult.sweat_loss_g_threshold == pytest.approx(ADULT_SWEAT_LOSS_LIMIT_G)


def test_sweat_limit_exceeded_everywhere_gives_most_protective_threshold():
    """A limit exceeded at every air temperature must not be read as never reached."""
    tiny_limit = _ProfileSportValues(
        height=1.8, weight=75.0, t_cr_extreme=40, sweat_loss_g_threshold=1
    )
    with pytest.warns(UserWarning, match="exceeded at every"):
        risk, t_medium, *_ = _calc_risk_single_value(
            tdb=24, tr=24, rh=50, vr=1.0, sport=Sports.SOCCER, profile=tiny_limit
        )
    assert t_medium == 23
    assert risk >= 2.0


def test_sweat_limit_never_reached_gives_least_protective_threshold():
    """A limit that is never reached leaves the low band at its upper bound."""
    huge_limit = _ProfileSportValues(
        height=1.8, weight=75.0, t_cr_extreme=40, sweat_loss_g_threshold=1e6
    )
    with pytest.warns(UserWarning, match="not reached at any"):
        _, t_medium, *_ = _calc_risk_single_value(
            tdb=24, tr=24, rh=50, vr=1.0, sport=Sports.SOCCER, profile=huge_limit
        )
    assert t_medium == 34.5


def test_paediatric_sweat_limits_are_derived_per_unit_skin_area():
    """Every profile is held to the same grams per square metre as the adult."""
    for profile in PAEDIATRIC_PROFILES:
        area = _body_surface_area(profile.height, profile.weight)
        assert profile.sweat_loss_g_threshold == pytest.approx(
            SWEAT_LOSS_LIMIT_G_PER_M2 * area
        )
        # a smaller body must get a smaller absolute allowance than an adult
        assert profile.sweat_loss_g_threshold < ADULT_SWEAT_LOSS_LIMIT_G


@pytest.mark.parametrize("profile", PAEDIATRIC_PROFILES)
def test_paediatric_profiles_are_more_protective_than_adult(profile):
    """Children must reach each risk band at a cooler temperature than adults."""
    child = sports_heat_stress_risk(
        tdb=30, tr=35, rh=50, vr=1.0, sport=Sports.SOCCER, profile=profile
    )
    adult = sports_heat_stress_risk(
        tdb=30, tr=35, rh=50, vr=1.0, sport=Sports.SOCCER, profile=ProfileSport.ADULT
    )
    assert child.t_medium < adult.t_medium
    assert child.t_high < adult.t_high
    assert child.t_extreme < adult.t_extreme
    assert child.risk_level_interpolated >= adult.risk_level_interpolated


def test_thresholds_increase_monotonically_with_age():
    """Younger groups must never be assigned a warmer threshold than older ones."""
    ordered = [*PAEDIATRIC_PROFILES, ProfileSport.ADULT]
    for key in ("t_medium", "t_high", "t_extreme"):
        values = [
            float(
                getattr(
                    sports_heat_stress_risk(
                        tdb=30, tr=35, rh=50, vr=1.0, sport=Sports.SOCCER, profile=p
                    ),
                    key,
                )
            )
            for p in ordered
        ]
        assert values == sorted(values), f"{key} not monotonic with age: {values}"


def test_sweat_boundary_follows_body_size():
    """Body size must change the dehydration boundary."""
    small = _ProfileSportValues(height=1.272, weight=25.4, t_cr_extreme=40)
    large = _ProfileSportValues(height=1.8, weight=75.0, t_cr_extreme=40)
    small_result = sports_heat_stress_risk(
        tdb=30, tr=58, rh=50, vr=1.0, sport=Sports.SOCCER, profile=small
    )
    large_result = sports_heat_stress_risk(
        tdb=30, tr=58, rh=50, vr=1.0, sport=Sports.SOCCER, profile=large
    )
    assert float(small_result.t_medium) < float(large_result.t_medium)


def test_core_boundary_uses_the_reference_adult_body():
    """The core-temperature boundary must depend on the ceiling, not on body size.

    PHS takes metabolic rate per square metre of skin, so it loads a small body with
    far more heat per kilogram than an adult and predicts implausible core
    temperatures for children. Until it carries a paediatric workload correction the
    core solve runs on the reference adult, and age protection comes from
    ``t_cr_extreme``. Two profiles sharing a ceiling must therefore agree here.
    """
    small = _ProfileSportValues(height=1.272, weight=25.4, t_cr_extreme=40)
    large = _ProfileSportValues(height=1.8, weight=75.0, t_cr_extreme=40)
    small_result = sports_heat_stress_risk(
        tdb=30, tr=58, rh=50, vr=1.0, sport=Sports.SOCCER, profile=small
    )
    large_result = sports_heat_stress_risk(
        tdb=30, tr=58, rh=50, vr=1.0, sport=Sports.SOCCER, profile=large
    )
    assert float(small_result.t_extreme) == pytest.approx(float(large_result.t_extreme))


def test_lower_core_ceiling_lowers_the_extreme_boundary():
    """A lower t_cr_extreme is what makes a profile more protective at the top end."""
    strict = _ProfileSportValues(height=1.8, weight=75.0, t_cr_extreme=39.6)
    lenient = _ProfileSportValues(height=1.8, weight=75.0, t_cr_extreme=40.0)
    strict_result = sports_heat_stress_risk(
        tdb=30, tr=58, rh=50, vr=1.0, sport=Sports.SOCCER, profile=strict
    )
    lenient_result = sports_heat_stress_risk(
        tdb=30, tr=58, rh=50, vr=1.0, sport=Sports.SOCCER, profile=lenient
    )
    assert float(strict_result.t_extreme) < float(lenient_result.t_extreme)


def test_risk_bands_stay_ordered_and_usably_wide():
    """The dehydration boundary must stay below the core one at every humidity.

    When the core solve ran on the child's own body the two boundaries crossed below
    about 27% relative humidity for the youngest group, which inverts the scale.
    """
    for profile in [*PAEDIATRIC_PROFILES, ProfileSport.ADULT]:
        for rh in range(0, 101, 10):
            result = sports_heat_stress_risk(
                tdb=30, tr=58, rh=rh, vr=1.0, sport=Sports.SOCCER, profile=profile
            )
            t_medium = float(result.t_medium)
            t_high = float(result.t_high)
            t_extreme = float(result.t_extreme)
            assert t_medium <= t_high <= t_extreme, (
                f"boundaries out of order at {rh}% RH: "
                f"{t_medium} / {t_high} / {t_extreme}"
            )
            assert t_extreme - t_medium >= 1.0, (
                f"risk bands too narrow to act on at {rh}% RH: "
                f"{t_extreme - t_medium:.2f} degC between first and last boundary"
            )


def test_threshold_reduction_shifts_the_caps():
    """t_max_threshold_reduction must lower the upper caps by exactly its value."""
    hot, dry = 60, 5  # well above every cap, so the capped values are returned
    base = sports_heat_stress_risk(
        tdb=hot,
        tr=hot,
        rh=dry,
        vr=1.0,
        sport=Sports.SOCCER,
        profile=_ProfileSportValues(height=1.8, weight=75, t_cr_extreme=40),
    )
    shifted = sports_heat_stress_risk(
        tdb=hot,
        tr=hot,
        rh=dry,
        vr=1.0,
        sport=Sports.SOCCER,
        profile=_ProfileSportValues(
            height=1.8, weight=75, t_cr_extreme=40, t_max_threshold_reduction=2.0
        ),
    )
    assert float(base.t_extreme) - float(shifted.t_extreme) == pytest.approx(2.0)


def test_extreme_threshold_never_exceeds_the_absolute_cap():
    """t_extreme must be capped at T_ABSOLUTE_EXTREME minus the age adjustment."""
    for profile in [*PAEDIATRIC_PROFILES, ProfileSport.ADULT]:
        result = sports_heat_stress_risk(
            tdb=55, tr=55, rh=5, vr=1.0, sport=Sports.SOCCER, profile=profile
        )
        cap = T_ABSOLUTE_EXTREME - profile.t_max_threshold_reduction
        assert float(result.t_extreme) <= cap + 1e-9


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"height": 0, "weight": 70, "t_cr_extreme": 40}, ValueError),
        ({"height": -1.8, "weight": 70, "t_cr_extreme": 40}, ValueError),
        ({"height": 1.8, "weight": 0, "t_cr_extreme": 40}, ValueError),
        ({"height": 1.8, "weight": 70, "t_cr_extreme": 0}, ValueError),
        (
            {
                "height": 1.8,
                "weight": 70,
                "t_cr_extreme": 40,
                "t_max_threshold_reduction": -1,
            },
            ValueError,
        ),
        (
            {
                "height": 1.8,
                "weight": 70,
                "t_cr_extreme": 40,
                "sweat_loss_g_threshold": -5,
            },
            ValueError,
        ),
        ({"height": "tall", "weight": 70, "t_cr_extreme": 40}, TypeError),
    ],
)
def test_profile_validation_rejects_bad_values(kwargs, exc):
    with pytest.raises(exc):
        _ProfileSportValues(**kwargs)


def test_inputs_rejects_a_non_profile():
    with pytest.raises(TypeError, match="profile must be"):
        SportsHeatStressInputs(
            tdb=30, tr=30, rh=50, vr=1.0, sport=Sports.SOCCER, profile="child"
        )


def test_inputs_defaults_profile_to_adult():
    inputs = SportsHeatStressInputs(tdb=30, tr=30, rh=50, vr=1.0, sport=Sports.SOCCER)
    assert inputs.profile is ProfileSport.ADULT


def test_profile_accepts_array_inputs():
    result = sports_heat_stress_risk(
        tdb=[28, 32, 36],
        tr=[30, 34, 38],
        rh=[50, 50, 50],
        vr=[1.0, 1.0, 1.0],
        sport=Sports.SOCCER,
        profile=ProfileSport.AGE_10_TO_13,
    )
    assert len(result.risk_level_interpolated) == 3
    assert np.all(np.diff(result.risk_level_interpolated) >= 0)
