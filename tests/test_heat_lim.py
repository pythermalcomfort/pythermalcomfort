import json
from pathlib import Path

import numpy as np
import pytest

from pythermalcomfort.classes_input import _HeatLimProfiles
from pythermalcomfort.models import heat_livability, heat_survivability
from pythermalcomfort.models.heat_lim import Profiles
from tests.conftest import validate_result


def _build_profile(profile_data):
    """Build a HEAT-Lim profile from reference-table data."""
    if profile_data["type"] == "predefined":
        return getattr(Profiles, profile_data["name"])

    if profile_data["type"] == "custom":
        return _HeatLimProfiles(
            mass=profile_data["mass"],
            height=profile_data["height"],
            f_eff=profile_data["f_eff"],
            Icl=profile_data["Icl"],
            Re_cl=profile_data["Re_cl"],
            wmax=profile_data["wmax"],
            srmax=profile_data["srmax"],
        )

    message = f"Unknown profile type: {profile_data['type']}"
    raise ValueError(message)


@pytest.mark.parametrize(
    "model,output_key",
    [
        (heat_survivability, "heat_survivability()"),
        (heat_livability, "heat_livability()"),
    ],
)
def test_heat_lim(model, output_key) -> None:
    """Test HEAT-Lim against established V3 reference cases."""
    reference_path = Path(__file__).parent / "data_driven" / "ts_heat_lim.json"

    with reference_path.open(encoding="utf-8") as file:
        reference_table = json.load(file)

    tolerance = reference_table["tolerance"]

    for entry in reference_table["data"]:
        inputs = entry["inputs"].copy()
        inputs["profile"] = _build_profile(inputs["profile"])

        result = model(**inputs)

        expected_outputs = {
            key: float(value) if isinstance(value, bool) else value
            for key, value in entry["outputs"][output_key].items()
        }

        validate_result(result, expected_outputs, tolerance)


@pytest.mark.parametrize(
    "model,output_fields",
    [
        (
            heat_survivability,
            [
                "survive6H",
                "survive3H",
                "flag_survivability_6H",
                "flag_survivability_3H",
            ],
        ),
        (
            heat_livability,
            ["UHS_1p5MET", "Mmax", "Mmax_W"],
        ),
    ],
)
def test_heat_lim_arrays(model, output_fields):
    """Test vectorized environmental inputs."""
    result = model(
        tdb=np.array([30, 35, 40]),
        tr=np.array([30, 40, 45]),
        rh=np.array([30, 40, 50]),
        vr=np.array([1, 1, 1]),
        profile=Profiles.YOUNG_ADULT,
    )

    for field in output_fields:
        assert np.shape(getattr(result, field)) == (3,)


@pytest.mark.parametrize(
    "model,output_fields",
    [
        (
            heat_survivability,
            [
                "survive6H",
                "survive3H",
                "flag_survivability_6H",
                "flag_survivability_3H",
            ],
        ),
        (
            heat_livability,
            ["UHS_1p5MET", "Mmax", "Mmax_W"],
        ),
    ],
)
def test_heat_lim_broadcasting(model, output_fields):
    """Test NumPy broadcasting across environmental inputs."""
    result = model(
        tdb=np.array([[30], [35]]),
        tr=40,
        rh=np.array([20, 40, 60]),
        vr=1,
        profile=Profiles.YOUNG_ADULT,
    )

    for field in output_fields:
        assert np.shape(getattr(result, field)) == (2, 3)


@pytest.mark.parametrize("model", [heat_survivability, heat_livability])
@pytest.mark.parametrize(
    "parameter,value",
    [
        ("rh", -1),
        ("rh", 101),
        ("vr", 0),
        ("vr", 16),
        ("tdb", -9999),
        ("tdb", 9999),
        ("tr", -9999),
        ("tr", 9999),
    ],
)
def test_heat_lim_invalid_ranges(model, parameter, value):
    """Reject environmental inputs outside accepted ranges."""
    inputs = {
        "tdb": 35,
        "tr": 40,
        "rh": 30,
        "vr": 1,
        "profile": Profiles.YOUNG_ADULT,
    }

    inputs[parameter] = value

    with pytest.raises(ValueError):
        model(**inputs)


@pytest.mark.parametrize("model", [heat_survivability, heat_livability])
@pytest.mark.parametrize("parameter", ["tdb", "tr", "rh", "vr"])
@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_heat_lim_non_finite_inputs(model, parameter, invalid_value):
    """Reject environmental inputs containing NaN or infinity."""
    inputs = {
        "tdb": 35,
        "tr": 40,
        "rh": 30,
        "vr": 1,
        "profile": Profiles.YOUNG_ADULT,
    }

    inputs[parameter] = invalid_value

    with pytest.raises(
        ValueError,
        match="must contain only finite values",
    ):
        model(**inputs)


@pytest.mark.parametrize("model", [heat_survivability, heat_livability])
@pytest.mark.parametrize("parameter", ["tdb", "tr", "rh", "vr"])
@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_heat_lim_non_finite_arrays(model, parameter, invalid_value):
    """Reject vectorized environmental inputs containing non-finite values."""
    inputs = {
        "tdb": np.array([35.0, 36.0]),
        "tr": np.array([40.0, 41.0]),
        "rh": np.array([30.0, 40.0]),
        "vr": np.array([1.0, 1.5]),
        "profile": Profiles.YOUNG_ADULT,
    }

    inputs[parameter][1] = invalid_value

    with pytest.raises(
        ValueError,
        match=f"{parameter} must contain only finite values",
    ):
        model(**inputs)


@pytest.mark.parametrize("model", [heat_survivability, heat_livability])
def test_heat_lim_invalid_profile(model):
    """Reject invalid personal profile objects."""
    with pytest.raises(TypeError):
        model(
            tdb=35,
            tr=40,
            rh=30,
            vr=1,
            profile="YOUNG_ADULT",
        )


@pytest.mark.parametrize("model", [heat_survivability, heat_livability])
def test_heat_lim_invalid_broadcasting(model):
    """Reject environmental inputs with incompatible shapes."""
    with pytest.raises(ValueError):
        model(
            tdb=np.array([30, 35]),
            tr=np.array([30, 35, 40]),
            rh=30,
            vr=1,
            profile=Profiles.YOUNG_ADULT,
        )


def test_heat_lim_independent_assumptions():
    """Verify that clothing and posture affect livability but not survivability."""
    default = Profiles.YOUNG_ADULT

    custom = _HeatLimProfiles(
        mass=default.mass,
        height=default.height,
        f_eff=0.85,
        Icl=0.8,
        Re_cl=0.02,
        wmax=default.wmax,
        srmax=default.srmax,
    )

    inputs = {
        "tdb": 38,
        "tr": 45,
        "rh": 20,
        "vr": 0.8,
    }

    surv_default = heat_survivability(**inputs, profile=default)
    surv_custom = heat_survivability(**inputs, profile=custom)

    live_default = heat_livability(**inputs, profile=default)
    live_custom = heat_livability(**inputs, profile=custom)

    # Survivability must remain unchanged.
    for field in [
        "survive6H",
        "survive3H",
        "flag_survivability_6H",
        "flag_survivability_3H",
    ]:
        np.testing.assert_equal(
            getattr(surv_default, field),
            getattr(surv_custom, field),
        )

    # Livability must respond to the modified clothing and posture.
    assert np.isfinite(live_default.Mmax)
    assert np.isfinite(live_custom.Mmax)
    assert not np.isclose(live_default.Mmax, live_custom.Mmax)
