from __future__ import annotations

import warnings

import numpy as np

from pythermalcomfort._internal.validation import _format_violation_detail, _valid_range
from pythermalcomfort.environment.operative_tmp import _operative_tmp_unchecked
from pythermalcomfort.environment.v_relative import v_relative


def _check_ashrae55_compliance(**kwargs):
    """ASHRAE 55-2023 input applicability check.

    Implements single-variable limits and the §5.3.4.2 ``airspeed_control`` rules, which
    combine several variables. The ``tdb`` and ``tr`` ranges and the 2 m/s ``v`` limit
    are the sensor measurement ranges of Table 7-1 (which §7.3.4 refers to), not model
    applicability limits stated by the standard. Table 7-1 starts air speed at 0.05 m/s,
    but the check starts at 0. ``met`` <= 4 and ``clo`` <= 1.5 are the scope of the
    standard (§5.2.1.4 and §5.2.2.3). ``met`` >= 1 comes from the 2020 edition
    (§5.3.1.1), which the 2023 edition removed. ``set_tmp`` no longer uses this check
    (#580). Single-use compliance checks for other standards (ISO 7730, ISO 7933,
    fan_heatwaves) live inline in the respective model files.

    ``v_param_name`` (default ``"v"``) controls how the airspeed variable is rendered in
    UserWarnings emitted by this function. Callers whose signature names the airspeed
    argument ``vr`` should pass ``v_param_name="vr"`` so the warning text matches the
    caller's variable name. It does not affect which value is checked.
    """
    default_kwargs = {"airspeed_control": True, "v_param_name": "v"}
    params = {**default_kwargs, **kwargs}
    v_param_name = params["v_param_name"]
    values_to_return = {}

    tdb_valid = _valid_range(params["tdb"], (10.0, 40.0), param_name="tdb")
    tr_valid = _valid_range(params["tr"], (10.0, 40.0), param_name="tr")

    values_to_return["tdb"] = tdb_valid
    values_to_return["tr"] = tr_valid

    if "v" in params:
        v_valid = _valid_range(params["v"], (0.0, 2.0), param_name=v_param_name)
        values_to_return["v"] = v_valid

    if not params["airspeed_control"]:
        missing = [k for k in ("v", "met", "clo") if k not in params]
        if missing:
            msg = f"airspeed_control=False requires {', '.join(missing)} to check the limits."
            raise ValueError(msg)
        v_arr = np.asarray(params["v"])
        cond1 = (params["v"] > 0.8) & (params["clo"] < 0.7) & (params["met"] < 1.3)
        if np.any(cond1):
            detail = _format_violation_detail(v_arr, cond1)
            warnings.warn(
                f"airspeed_control=False: '{v_param_name}' has {detail} exceeding "
                f"0.8 m/s under low clothing (clo < 0.7) and low activity "
                f"(met < 1.3) and will be set to NaN.",
                UserWarning,
                stacklevel=2,
            )
        v_valid = np.where(cond1, np.nan, v_valid)

        # a negative v is already set to NaN, with a warning, by _valid_range above
        to = _operative_tmp_unchecked(tdb=params["tdb"], tr=params["tr"], v=params["v"])
        v_limit = 50.49 - 4.4047 * to + 0.096425 * to * to

        cond2 = (
            (to > 23)
            & (to < 25.5)
            & (params["v"] > v_limit)
            & (params["clo"] < 0.7)
            & (params["met"] < 1.3)
        )
        if np.any(cond2):
            detail = _format_violation_detail(v_arr, cond2)
            warnings.warn(
                f"airspeed_control=False: '{v_param_name}' has {detail} exceeding "
                f"the ASHRAE 55 airspeed limit in the comfort zone "
                f"(23°C < to < 25.5°C) and will be set to NaN.",
                UserWarning,
                stacklevel=2,
            )
        v_valid = np.where(cond2, np.nan, v_valid)

        cond3 = (
            (to <= 23)
            & (params["v"] > 0.2)
            & (params["clo"] < 0.7)
            & (params["met"] < 1.3)
        )
        if np.any(cond3):
            detail = _format_violation_detail(v_arr, cond3)
            warnings.warn(
                f"airspeed_control=False: '{v_param_name}' has {detail} exceeding "
                f"0.2 m/s when operative temperature is ≤ 23°C and will be set "
                f"to NaN.",
                UserWarning,
                stacklevel=2,
            )
        v_valid = np.where(cond3, np.nan, v_valid)

        values_to_return["v"] = v_valid

    if "met" in params:
        met_valid = _valid_range(params["met"], (1.0, 4.0), param_name="met")
        clo_valid = _valid_range(params["clo"], (0.0, 1.5), param_name="clo")

        values_to_return["met"] = met_valid
        values_to_return["clo"] = clo_valid

    if "v_limited" in params:
        # Still-air limit (§5.3.5.3 and §5.3.5.4 exceptions, Appendix D1). It is on the
        # average air speed Va <= 0.1 m/s, which is vr <= v_relative(0.1, met). vr is
        # rounded to 3 decimals, as v_relative rounds, before the comparison. Broadcast
        # so a single vr checked against several met values stays aligned.
        vr_arr = np.asarray(params["v_limited"], dtype=np.float64)
        vr_arr, vr_max = np.broadcast_arrays(
            vr_arr, v_relative(v=0.1, met=params["met"])
        )
        out_of_range = (vr_arr < 0) | (np.around(vr_arr, 3) > vr_max)
        if np.any(out_of_range):
            detail = _format_violation_detail(vr_arr, out_of_range)
            warnings.warn(
                f"'{v_param_name}' has {detail} outside the still-air limit and will "
                f"be set to NaN. The limit needs {v_param_name} >= 0 and an average air "
                f"speed of 0.1 m/s or lower, which is {v_param_name} minus the "
                f"activity-generated air speed that v_relative adds.",
                UserWarning,
                stacklevel=2,
            )
        values_to_return["v_limited"] = np.where(out_of_range, np.nan, vr_arr)

    return values_to_return.values()
