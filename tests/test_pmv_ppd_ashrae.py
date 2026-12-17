import numpy as np
import pytest

from pythermalcomfort.classes_return import PMVPPDAshrae
from pythermalcomfort.models import pmv_ppd_ashrae
from pythermalcomfort.utilities import Models
from tests.conftest import Urls, retrieve_reference_table, validate_result


def test_pmv_ppd(get_test_url, retrieve_data) -> None:
    """Test that the function calculates the PMV and PPD values correctly for various inputs."""
    reference_table = retrieve_reference_table(
        get_test_url,
        retrieve_data,
        Urls.PMV_PPD.name,
    )
    tolerance = reference_table["tolerance"]

    for entry in reference_table["data"]:
        inputs = entry["inputs"]
        outputs = entry["outputs"]
        # TODO change the validation table code and removed the following
        if "standard" not in inputs:
            inputs["standard"] = "iso"
        if inputs["standard"].lower() == "ashrae":
            inputs["model"] = Models.ashrae_55_2023.value
            del inputs["standard"]
            result = pmv_ppd_ashrae(**inputs)

            validate_result(result, outputs, tolerance)


class TestPmvPpd:
    """Test cases for the PMV and PPD model."""

    def test_thermal_sensation(self) -> None:
        """Test that the function returns the correct thermal sensation values."""
        np.testing.assert_equal(
            pmv_ppd_ashrae(
                [16, 21, 24, 26, 29, 32, 34, 33.47, 33.46],
                [16, 21, 24, 26, 29, 32, 34, 33.47, 33.46],
                0.2,
                50,
                1,
                0.5,
                model=Models.ashrae_55_2023.value,
            ).tsv,
            [
                "Cold",
                "Cool",
                "Slightly Cool",
                "Neutral",
                "Slightly Warm",
                "Warm",
                "Hot",
                "Warm",
                "Warm",
            ],
        )

    #  Returns NaN for invalid input values
    def test_returns_nan_for_invalid_input_values(self) -> None:
        """Test that the function returns NaN for invalid input values."""
        # test airspeed limits
        np.testing.assert_equal(
            pmv_ppd_ashrae(
                [26, 24, 22, 26, 24, 22],
                [26, 24, 22, 26, 24, 22],
                [0.9, 0.6, 0.3, 0.9, 0.6, 0.3],
                50,
                [1.1, 1.1, 1.1, 1.3, 1.3, 1.3],
                [0.5, 0.5, 0.5, 0.7, 0.7, 0.7],
                model=Models.ashrae_55_2023.value,
                airspeed_control=False,
            ).pmv,
            [np.nan, np.nan, np.nan, -0.14, -0.43, -0.57],
        )

        np.testing.assert_equal(
            pmv_ppd_ashrae(
                [41, 20, 20, 20, 20, 39],
                [20, 41, 20, 20, 20, 39],
                [0.1, 0.1, 2.1, 0.1, 0.1, 0.1],
                50,
                [1.1, 1.1, 1.1, 0.7, 1.1, 3.9],
                [0.5, 0.5, 0.5, 0.5, 2.1, 1.9],
                model=Models.ashrae_55_2023.value,
            ).pmv,
            np.asarray([np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]),
        )

        np.testing.assert_equal(
            pmv_ppd_ashrae(
                41,
                41,
                2,
                50,
                0.7,
                2.1,
                model=Models.ashrae_55_2023.value,
                limit_inputs=False,
            ),
            PMVPPDAshrae(
                pmv=np.float64(4.51),  # 4.48 before #489
                ppd=np.float64(100.0),
                tsv=np.str_("Hot"),
                compliance=np.bool_(False),
            ),
        )

    def test_compliance(self) -> None:
        """Test that the function returns the correct compliance values."""
        # Test scalar values - compliant case (PMV within -0.5 to 0.5)
        result = pmv_ppd_ashrae(
            tdb=25,
            tr=25,
            vr=0.1,
            rh=50,
            met=1.0,
            clo=0.5,
            model=Models.ashrae_55_2023.value,
        )
        assert result.compliance == 1.0

        # Test scalar values - non-compliant case (PMV outside -0.5 to 0.5)
        result = pmv_ppd_ashrae(
            tdb=30,
            tr=30,
            vr=0.1,
            rh=50,
            met=1.0,
            clo=0.5,
            model=Models.ashrae_55_2023.value,
        )
        assert result.compliance == 0.0

        # Test array values with known PMV results
        result = pmv_ppd_ashrae(
            tdb=[22, 25, 30],
            tr=[22, 25, 30],
            vr=0.1,
            rh=50,
            met=1.0,
            clo=0.5,
            model=Models.ashrae_55_2023.value,
        )
        # PMV around -0.77, -0.03, 1.17 approximately
        # First is not compliant (< -0.5), second is compliant, third is not compliant (> 0.5)
        expected_compliance = np.array([0.0, 1.0, 0.0])
        np.testing.assert_array_equal(result.compliance, expected_compliance)

        result = pmv_ppd_ashrae(
            tdb=22.5,
            tr=22.5,
            vr=0.1,
            rh=50,
            met=1.0,
            clo=0.5,
            model=Models.ashrae_55_2023.value,
        )
        # For these inputs, PMV is outside (-0.5, 0.5), so should be non-compliant
        assert result.pmv < -0.5 or result.pmv > 0.5
        assert result.compliance == 0.0

        # Also test inputs that produce PMV close to upper bound
        result = pmv_ppd_ashrae(
            tdb=27.45,
            tr=27.45,
            vr=0.1,
            rh=50,
            met=1.0,
            clo=0.5,
            model=Models.ashrae_55_2023.value,
        )
        assert result.pmv < -0.5 or result.pmv > 0.5
        assert result.compliance is False or result.compliance == np.bool_(False)

    def test_compliance_is_float_with_nan(self) -> None:
        """Compliance is a float array, so np.isnan finds the invalid rows."""
        with pytest.warns(UserWarning):
            result = pmv_ppd_ashrae(
                tdb=[25, 25, 60], tr=25, vr=0.1, rh=50, met=1.2, clo=0.5
            )
        assert result.compliance.dtype == float
        np.testing.assert_array_equal(np.isnan(result.compliance), [False, False, True])

    def test_compliance_nan_where_pmv_undefined(self) -> None:
        """With limit_inputs=False, a NaN input gives NaN compliance, not 0.0."""
        result = pmv_ppd_ashrae(
            tdb=[25, np.nan],
            tr=25,
            vr=0.1,
            rh=50,
            met=1.2,
            clo=0.5,
            limit_inputs=False,
        )
        np.testing.assert_array_equal(result.compliance, [1.0, np.nan])

    def test_wrong_standard(self) -> None:
        """Test that the function raises a ValueError for an unsupported model."""
        with pytest.raises(ValueError):
            pmv_ppd_ashrae(25, 25, 0.1, 50, 1.1, 0.5, model="random")

    def test_out_of_range_warns(self) -> None:
        """Inputs outside ASHRAE 55 limits trigger a UserWarning naming the parameter."""
        with pytest.warns(UserWarning, match=r"'tdb'"):
            result = pmv_ppd_ashrae(
                tdb=41,
                tr=25,
                vr=0.1,
                rh=50,
                met=1.1,
                clo=0.5,
                model=Models.ashrae_55_2023.value,
            )
        assert np.isnan(result.pmv)

    def test_limit_inputs_false_no_warning(self, recwarn) -> None:
        """With limit_inputs=False, no UserWarning is raised for out-of-range inputs."""
        pmv_ppd_ashrae(
            tdb=41,
            tr=41,
            vr=2,
            rh=50,
            met=0.7,
            clo=2.1,
            model=Models.ashrae_55_2023.value,
            limit_inputs=False,
        )
        assert len(recwarn) == 0

    def test_airspeed_control_false_cond1_warns(self) -> None:
        """airspeed_control=False: v > 0.8 with low clo and met triggers UserWarning."""
        # to ≈ 26 > 25.5, so only cond1 applies: v=0.9 > 0.8, clo=0.5 < 0.7, met=1.1 < 1.3
        with pytest.warns(
            UserWarning, match=r"airspeed_control=False.*exceeding 0\.8 m/s"
        ):
            pmv_ppd_ashrae(
                tdb=26,
                tr=26,
                vr=0.9,
                rh=50,
                met=1.1,
                clo=0.5,
                model=Models.ashrae_55_2023.value,
                airspeed_control=False,
            )

    def test_airspeed_control_false_cond2_warns(self) -> None:
        """airspeed_control=False: v exceeds comfort-zone limit triggers UserWarning."""
        # to ≈ 24, so 23 < to < 25.5; v=0.6 exceeds computed v_limit ≈ 0.32
        with pytest.warns(UserWarning, match=r"airspeed_control=False.*comfort zone"):
            pmv_ppd_ashrae(
                tdb=24,
                tr=24,
                vr=0.6,
                rh=50,
                met=1.1,
                clo=0.5,
                model=Models.ashrae_55_2023.value,
                airspeed_control=False,
            )

    def test_airspeed_control_false_cond3_warns(self) -> None:
        """airspeed_control=False: v > 0.2 when to <= 23°C triggers UserWarning."""
        # to ≈ 22 <= 23; v=0.3 > 0.2, clo=0.5 < 0.7, met=1.1 < 1.3
        with pytest.warns(
            UserWarning, match=r"airspeed_control=False.*exceeding 0\.2 m/s"
        ):
            pmv_ppd_ashrae(
                tdb=22,
                tr=22,
                vr=0.3,
                rh=50,
                met=1.1,
                clo=0.5,
                model=Models.ashrae_55_2023.value,
                airspeed_control=False,
            )


def test_pmv_uses_the_unrounded_cooling_effect() -> None:
    """Test that PMV falls at every 0.001 m/s step once the cooling effect is above 0."""
    pmv = pmv_ppd_ashrae(
        tdb=27,
        tr=27,
        vr=np.round(np.arange(0.138, 0.30, 0.001), 3),
        rh=50,
        met=1.2,
        clo=0.5,
        model=Models.ashrae_55_2023.value,
        round_output=False,
    ).pmv
    # a cooling effect rounded to two decimals repeats values here
    assert (np.diff(pmv) < 0).all()


def test_pmv_does_not_increase_with_air_speed() -> None:
    """Test that PMV has no jump where the cooling effect starts, near 0.137 m/s."""
    vr = np.round(np.arange(0.10, 0.30, 0.001), 3)
    pmv = pmv_ppd_ashrae(
        tdb=27,
        tr=27,
        vr=vr,
        rh=50,
        met=1.2,
        clo=0.5,
        model=Models.ashrae_55_2023.value,
        round_output=False,
    ).pmv
    assert np.diff(pmv).max() <= 0


def test_pmv_uses_a_negative_cooling_effect_when_the_air_warms_the_body() -> None:
    """Test PMV for air much hotter than the surfaces, at 0.1 and 1.99 m/s."""
    pmv = pmv_ppd_ashrae(
        tdb=39.9,
        tr=10.5,
        vr=[0.1, 1.99],
        rh=90,
        met=1.05,
        clo=0.05,
        model=Models.ashrae_55_2023.value,
    ).pmv
    assert pmv == pytest.approx([-0.27, 2.17], abs=0.01)


def test_pmv_keeps_the_air_speed_when_no_cooling_effect_is_found() -> None:
    """Test that a cooling effect outside -40 to 40 does not hide the air speed."""
    pmv = pmv_ppd_ashrae(
        tdb=-5,
        tr=-5,
        vr=[6, 8],
        rh=50,
        met=2,
        clo=0.1,
        model=Models.ashrae_55_2023.value,
        limit_inputs=False,
    ).pmv
    # no root at 8 m/s; PMV at 0.1 m/s would be -8.18
    assert pmv == pytest.approx([-19.78, -27.46], abs=0.01)


@pytest.mark.parametrize(
    ("tdb", "rh", "clo", "expected_pmv"),
    [
        (19.6, 86, 1.0, -0.47),
        (23.9, 66, 1.0, 0.48),
        (25.7, 15, 1.0, 0.53),
        (21.2, 20, 1.0, -0.48),
        (23.6, 67, 0.5, -0.47),
        (26.8, 56, 0.5, 0.52),
        (27.9, 13, 0.5, 0.50),
        (24.7, 16, 0.5, -0.49),
    ],
)
def test_pmv_matches_the_ashrae_55_example_table(
    tdb: float, rh: float, clo: float, expected_pmv: float
) -> None:
    """Test the Normative Appendix B example of Addendum b to ASHRAE 55-2017."""
    # the table lists 0.10 m/s and 1.1 met: vr = 0.10 + 0.3 * (1.1 - 1) = 0.13 m/s,
    # where the cooling effect is 0 and PMV is calculated at 0.1 m/s
    pmv = pmv_ppd_ashrae(
        tdb=tdb,
        tr=tdb,
        vr=0.13,
        rh=rh,
        met=1.1,
        clo=clo,
        model=Models.ashrae_55_2023.value,
        round_output=False,
    ).pmv
    assert pmv == pytest.approx(expected_pmv, abs=0.01)
