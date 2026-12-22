from __future__ import annotations

import numpy as np

from pythermalcomfort._internal.ashrae55 import _check_ashrae55_compliance
from pythermalcomfort._internal.validation import _as_flag
from pythermalcomfort.classes_input import AnkleDraftInputs, NumericInput
from pythermalcomfort.classes_return import AnkleDraft
from pythermalcomfort.models.pmv_ppd_ashrae import pmv_ppd_ashrae
from pythermalcomfort.utilities import Models, Units, units_converter


def ankle_draft(
    tdb: NumericInput,
    tr: NumericInput,
    vr: NumericInput,
    rh: NumericInput,
    met: NumericInput,
    clo: NumericInput,
    v_ankle: NumericInput,
    units: str = Units.SI.value,
    limit_inputs: bool = True,
) -> AnkleDraft:
    """Calculate the percentage of thermally dissatisfied people with the ankle draft
    (0.1 m) above floor level [Liu2017]_.

    [Liu2017]_ developed the model for the draft at the ankles that stratified air
    distribution systems, such as underfloor air distribution and displacement
    ventilation, can cause in buildings or vehicles.

    ASHRAE 55-2023 applies the ankle draft limit only in still air, with an average air
    speed of 0.1 m/s (20 fpm) or lower. Above 0.1 m/s the standard uses the elevated
    air speed method instead (Section 5.3.5.3, exception, and Normative Appendix D1).
    The average air speed is the measured one, not `vr`, so the function compares `vr`,
    rounded to 3 decimals, with the relative air speed that
    :py:meth:`pythermalcomfort.environment.v_relative` gives for 0.1 m/s at the same
    `met`. At 1.2 met, for example, it accepts `vr` up to 0.16 m/s. The standard also
    applies it only to occupants below 0.7 clo and 1.3 met (Section 5.3.5.1), and
    [Liu2017]_ fitted the equation to seated occupants at 0.3 to 0.7 clo. The
    function does not enforce these two limits.

    Parameters
    ----------
    tdb : float or list of floats
        Dry bulb air temperature, default in [°C] or [°F] if `units` = 'IP'.

        .. note::
            The air temperature is the average value over two heights: 0.6 m (24 in.)
            and 1.1 m (43 in.) for seated occupants, and 1.1 m (43 in.) and 1.7 m (67 in.) for standing occupants.

    tr : float or list of floats
        Mean radiant temperature, default in [°C] or [°F] if `units` = 'IP'.

    vr : float or list of floats
        Relative air speed, default in [m/s] or [fps] if `units` = 'IP'.

        .. note::
            `vr` is the relative air speed caused by body movement and not the air speed measured by the air speed sensor.
            The relative air speed is the sum of the average air speed measured by the sensor plus the activity-generated air speed (Vag).
            Vag is the activity-generated air speed caused by motion of individual body parts.
            `vr` can be calculated using the function :py:meth:`pythermalcomfort.environment.v_relative`.

    rh : float or list of floats
        Relative humidity, [%].

    met : float or list of floats
        Metabolic rate, [met].

    clo : float or list of floats
        Clothing insulation, [clo].

        .. note::
            this is the basic insulation also known as the intrinsic clothing insulation value of the
            clothing ensemble (`I`:sub:`cl,r`), this is the thermal insulation from the skin
            surface to the outer clothing surface, including enclosed air layers, under actual
            environmental conditions. This value is not the total insulation (`I`:sub:`T,r`).
            The dynamic clothing insulation, clo, can be calculated using the function
            :py:meth:`pythermalcomfort.clothing.clo_dynamic_ashrae`.

    v_ankle : float or list of floats
        Air speed at 0.1 m (4 in.) above the floor, default in [m/s] or [fps] if `units` = 'IP'.

    units : {'SI', 'IP'}
        Select the SI (International System of Units) or the IP (Imperial Units) system.
    limit_inputs : bool, optional
        By default, if the inputs are outside the standard applicability limits the
        function returns nan. If False, returns values even if input values are
        outside the applicability limits of the model. Defaults to True. The
        limits are 10 <= tdb [°C] <= 40, 10 <= tr [°C] <= 40, 0 <= vr [m/s] <= 2 with
        an average air speed of 0.1 m/s or lower,
        1 <= met [met] <= 4, and 0 <= clo [clo] <= 1.5. The `tdb` and `tr` limits are
        the sensor measurement ranges of ASHRAE 55-2023 Table 7-1, and the `vr` limit is
        the still-air limit described above. The upper `met` and `clo` limits are the
        scope of ASHRAE 55 (Sections 5.2.1.4 and 5.2.2.3). The 1 met lower limit comes
        from the 2020 edition (Section 5.3.1.1).

    Returns
    -------
    AnkleDraft
        Dataclass containing the results of the ankle draft calculation. See :py:class:`~pythermalcomfort.classes_return.AnkleDraft` for more details.

    Examples
    --------
    .. code-block:: python

        from pythermalcomfort.models import ankle_draft

        results = ankle_draft(
            tdb=25, tr=25, vr=0.1, rh=50, met=1.2, clo=0.5, v_ankle=0.3, units="SI"
        )
        print(results.ppd_ad, results.acceptability)
        # 14.8 1.0
    """
    # Validate inputs using the AnkleDraftInputs class
    AnkleDraftInputs(
        tdb=tdb,
        tr=tr,
        vr=vr,
        rh=rh,
        met=met,
        clo=clo,
        v_ankle=v_ankle,
        units=units,
        limit_inputs=limit_inputs,
    )

    # Convert lists to numpy arrays
    tdb = np.asarray(tdb)
    tr = np.asarray(tr)
    vr = np.asarray(vr)
    rh = np.asarray(rh)
    met = np.asarray(met)
    clo = np.asarray(clo)
    v_ankle = np.asarray(v_ankle)

    if units.upper() == Units.IP.value:
        tdb, tr, vr, v_ankle = units_converter(tdb=tdb, tr=tr, vr=vr, vel=v_ankle)

    tsv = pmv_ppd_ashrae(
        tdb=tdb,
        tr=tr,
        vr=vr,
        rh=rh,
        met=met,
        clo=clo,
        model=Models.ashrae_55_2023.value,
        limit_inputs=False,
    ).pmv
    ppd_val = np.around(
        np.exp(-2.58 + 3.05 * v_ankle - 1.06 * tsv)
        / (1 + np.exp(-2.58 + 3.05 * v_ankle - 1.06 * tsv))
        * 100,
        1,
    )
    acceptability = _as_flag(ppd_val <= 20, valid=~np.isnan(ppd_val))

    if limit_inputs:
        tdb_valid, tr_valid, v_valid, met_valid, clo_valid, v_limited = (
            _check_ashrae55_compliance(
                tdb=tdb,
                tr=tr,
                v_limited=vr,
                v=vr,
                met=met,
                clo=clo,
                v_param_name="vr",
            )
        )

        if np.all(np.isnan(v_limited)):
            raise ValueError(
                "This equation is only applicable for an average air speed of 0.1 m/s (20 fpm) or lower. "
                "The average air speed is vr minus the activity-generated air speed.",
            )

        all_valid = ~(
            np.isnan(tdb_valid)
            | np.isnan(tr_valid)
            | np.isnan(v_valid)
            | np.isnan(met_valid)
            | np.isnan(clo_valid)
            | np.isnan(v_limited)
        )
        ppd_val = np.where(all_valid, ppd_val, np.nan)
        acceptability = np.where(all_valid, acceptability, np.nan)

    return AnkleDraft(ppd_ad=ppd_val, acceptability=acceptability)
