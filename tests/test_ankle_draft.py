import warnings

import numpy as np
import pytest

from pythermalcomfort.environment import v_relative
from pythermalcomfort.models.ankle_draft import AnkleDraft, ankle_draft
from pythermalcomfort.utilities import Units
from tests.conftest import Urls, is_equal, retrieve_reference_table, validate_result


def test_ankle_draft(get_test_url, retrieve_data) -> None:
    """Test that the function calculates the ankle draft correctly for various inputs."""
    reference_table = retrieve_reference_table(
        get_test_url,
        retrieve_data,
        Urls.ANKLE_DRAFT.name,
    )
    tolerance = reference_table["tolerance"]

    for entry in reference_table["data"]:
        inputs = entry["inputs"]
        outputs = entry["outputs"]
        result = ankle_draft(**inputs)

        validate_result(result, outputs, tolerance)


def test_ankle_draft_invalid_input_range() -> None:
    """Test for ankle_draft with invalid input ranges."""
    # Test for ValueError
    with pytest.raises(ValueError):
        ankle_draft(25, 25, 0.3, 50, 1.2, 0.5, 7)
    # Test for ValueError
    with pytest.raises(ValueError):
        ankle_draft(25, 25, 0.3, 50, 1.2, 0.5, [0.1, 0.2, 0.3, 0.4])


def test_ankle_draft_outside_ashrae_range() -> None:
    """Test for ankle_draft with inputs outside the ASHRAE range."""
    r = ankle_draft(50, 25, 0.1, 50, 1.2, 0.5, 0.1)
    assert np.isnan(r.ppd_ad)

    r = ankle_draft([50, 45], 25, 0.1, 50, 1.2, 0.5, 0.1)
    assert np.all(np.isnan(r.ppd_ad))


def test_ankle_draft_list_inputs() -> None:
    """Test for ankle_draft with list inputs."""
    results = ankle_draft(
        tdb=[25, 26, 27],
        tr=[25, 26, 27],
        vr=[0.1, 0.1, 0.1],
        rh=[50, 50, 50],
        met=[1.2, 1.2, 1.2],
        clo=[0.5, 0.5, 0.5],
        v_ankle=[0.1, 0.1, 0.1],
        units=Units.SI.value,
    )
    assert isinstance(results, AnkleDraft)
    assert len(results.ppd_ad) == 3
    assert len(results.acceptability) == 3


def test_ankle_draft_invalid_list_inputs() -> None:
    """Test for TypeError with invalid types in list inputs."""
    with pytest.raises(TypeError):
        ankle_draft(
            tdb=[25, "invalid", 27],
            tr=[25, 26, 27],
            vr=[0.1, 0.1, 0.1],
            rh=[50, 50, 50],
            met=[1.2, 1.2, 1.2],
            clo=[0.5, 0.5, 0.5],
            v_ankle=[0.1, 0.1, 0.1],
            units=Units.SI.value,
        )


def test_ankle_draft_limit_inputs_false_suppresses_warning_and_nan() -> None:
    """limit_inputs=False bypasses range checks: no UserWarning, no NaN mask."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = ankle_draft(50, 25, 0.1, 50, 1.2, 0.5, 0.1, limit_inputs=False)
    assert not np.isnan(result.ppd_ad)


def test_ankle_draft_limit_inputs_false_skips_valueerror() -> None:
    """limit_inputs=False bypasses the vr <= 0.1 m/s still-air check."""
    # vr=0.5 normally raises ValueError; with limit_inputs=False it should not
    result = ankle_draft(25, 25, 0.5, 50, 1.2, 0.5, 0.1, limit_inputs=False)
    assert not np.isnan(result.ppd_ad)


def test_ankle_draft_limit_inputs_true_still_warns_and_nans() -> None:
    """limit_inputs=True (default) keeps current behavior: warning + NaN mask."""
    with pytest.warns(UserWarning):
        result = ankle_draft(50, 25, 0.1, 50, 1.2, 0.5, 0.1)
    assert np.isnan(result.ppd_ad)


def test_ankle_draft_acceptability_nan_where_ppd_undefined() -> None:
    """With limit_inputs=False, a NaN input gives NaN acceptability, not 0.0."""
    result = ankle_draft(
        tdb=[25, np.nan],
        tr=25,
        vr=0.1,
        rh=50,
        met=1.2,
        clo=0.5,
        v_ankle=0.1,
        limit_inputs=False,
    )
    np.testing.assert_array_equal(result.acceptability, [1.0, np.nan])


def test_ankle_draft_vr_still_air_limit() -> None:
    """ASHRAE 55-2023 limits the average air speed to 0.1 m/s (#588).

    At 1.2 met v_relative adds 0.06 m/s, so vr up to 0.16 m/s is still air.
    """
    base = dict(tdb=25, tr=25, rh=50, met=1.2, clo=0.5, v_ankle=0.3)
    assert is_equal(ankle_draft(vr=0.1, **base).ppd_ad, 14.8)
    with pytest.raises(ValueError, match="0.1 m/s"):
        ankle_draft(vr=0.17, **base)
    with pytest.warns(UserWarning, match="'vr'"):
        result = ankle_draft(vr=[0.16, 0.17], **base)
    np.testing.assert_array_equal(np.isnan(result.ppd_ad), [False, True])
    # 20 fpm is 0.1 m/s
    ip = dict(tdb=77, tr=77, rh=50, met=1.2, clo=0.5, v_ankle=1.312, units="IP")
    assert not np.isnan(ankle_draft(vr=0.328, **ip).ppd_ad)


@pytest.mark.parametrize("met", [1.0, 1.1, 1.2, 1.265, 1.29])
def test_ankle_draft_limit_matches_v_relative(met) -> None:
    """The still-air limit undoes v_relative, so a measured 0.1 m/s passes and 0.11
    does not, whatever the metabolic rate.
    """
    base = dict(tdb=25, tr=25, rh=50, met=met, clo=0.5, v_ankle=0.3)
    vr = v_relative(v=[0.1, 0.11], met=met)
    with pytest.warns(UserWarning, match="'vr'"):
        result = ankle_draft(vr=vr, **base)
    np.testing.assert_array_equal(np.isnan(result.ppd_ad), [False, True])
