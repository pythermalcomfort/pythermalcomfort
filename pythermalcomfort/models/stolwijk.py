from __future__ import annotations

import numpy as np
from numba import jit

from pythermalcomfort.classes_input import NumericInput, StolwijkInputs
from pythermalcomfort.classes_return import Stolwijk
from pythermalcomfort.utilities import Postures, c_to_k, met_to_w_m2

# The numbers below are the ones in the Python code of Joshi et al. (2025),
# https://github.com/Joshi-Ankit/stolwijk2024-model (stolwijk2024_v0c1.py). Arrays of
# 25 values hold, in this order, the core, muscle, fat and skin of the head, trunk,
# arms, hands, legs and feet, and then the central blood. Arrays of 6 values hold one
# value per segment, in the same order.

_N_SEGMENTS = 6
_N_NODES = 25
_BLOOD = 24
_HEAD_CORE = 0
_TRUNK_CORE = 4

# Heat capacity of each node, [J/K]
_HEAT_CAPACITY = np.array(
    [
        [9288.48, 1380.72, 920.48, 1004.16],
        [41086.88, 67571.6, 17782.0, 5062.64],
        [5899.44, 12719.36, 2426.72, 1799.12],
        [585.76, 251.04, 376.56, 711.28],
        [17740.16, 38367.28, 5983.12, 4518.72],
        [962.32, 251.04, 543.92, 920.48],
    ]
).ravel()
_HEAT_CAPACITY = np.append(_HEAT_CAPACITY, 9414.00)

# Basal metabolic heat production of each node, [W]. The sum is 86.45 W.
_Q_BASAL = np.array(
    [
        [14.93, 0.12, 0.13, 0.09],
        [52.78, 5.82, 2.48, 0.47],
        [0.81, 1.10, 0.20, 0.15],
        [0.09, 0.23, 0.03, 0.06],
        [2.59, 3.33, 0.50, 0.37],
        [0.15, 0.02, 0.05, 0.08],
    ]
).ravel()
_Q_BASAL = np.append(_Q_BASAL, 0.0)
_Q_BASAL_TOTAL = 86.45

# Basal blood flow of each node, [L/h]
_BLOOD_FLOW_BASAL = np.array(
    [
        [45.00, 0.12, 0.13, 1.44],
        [210.00, 6.00, 2.56, 2.10],
        [0.84, 1.14, 0.20, 0.50],
        [0.10, 0.24, 0.04, 2.00],
        [2.69, 3.43, 0.52, 2.85],
        [0.16, 0.02, 0.05, 3.00],
    ]
).ravel()
_BLOOD_FLOW_BASAL = np.append(_BLOOD_FLOW_BASAL, 0.0)

# Thermal conductance between a node and the next one outwards, [W/K]. It is 0 for the
# skin, which has no node further out.
_CONDUCTANCE = np.array(
    [
        [1.605, 13.258, 16.049, 0.0],
        [1.593, 5.524, 23.027, 0.0],
        [1.396, 10.351, 30.471, 0.0],
        [6.397, 11.223, 11.514, 0.0],
        [10.467, 14.421, 74.432, 0.0],
        [16.282, 20.585, 16.398, 0.0],
    ]
).ravel()
_CONDUCTANCE = np.append(_CONDUCTANCE, 0.0)

# Set-point temperature of each node, [K]. The simulation starts from these values.
_T_SET = np.array(
    [
        [310.61, 308.69, 308.58, 308.35],
        [310.18, 309.57, 308.87, 307.93],
        [309.29, 307.86, 307.69, 307.34],
        [308.20, 308.17, 307.67, 307.59],
        [309.81, 309.29, 308.46, 307.25],
        [307.89, 307.78, 307.46, 307.39],
    ]
).ravel()
_T_SET = np.append(_T_SET, 310.49)

# Surface area of each segment, [m2]. The sum is 1.889 m2.
_AREA = np.array([0.133, 0.680, 0.254, 0.095, 0.597, 0.130])
_AREA_TOTAL = _AREA.sum()

# Share of each segment in the heat of exercise, the skin temperature signal,
# vasodilation, vasoconstriction, sweating and shivering
_SHARE_WORK = np.array([0.000, 0.300, 0.080, 0.010, 0.600, 0.010])
_SHARE_SKIN_SIGNAL = np.array([0.0695, 0.4935, 0.0686, 0.1845, 0.1505, 0.0334])
_SHARE_DILATION = np.array([0.1320, 0.3220, 0.0950, 0.1210, 0.2300, 0.1000])
_SHARE_CONSTRICTION = np.array([0.0500, 0.1500, 0.0500, 0.3500, 0.0500, 0.3500])
_SHARE_SWEAT = np.array([0.0810, 0.4810, 0.1540, 0.0310, 0.2180, 0.0350])
_SHARE_SHIVERING = np.array([0.0200, 0.8500, 0.0500, 0.0000, 0.0700, 0.0000])

# Heat transfer coefficients of each segment, [W/(m2.K)]. Forced convection is
# hc = a * v ** b. Natural convection when supine is hc = a * abs(t_skin - tdb) ** b.
_AIR_SPEED_FORCED = 0.2  # [m/s]
_HC_FORCED_A = np.array([15.00, 13.67, 17.00, 20.00, 15.02, 15.10])
_HC_FORCED_B = np.array([0.62, 0.57, 0.60, 0.60, 0.68, 0.62])
_HC_STANDING = np.array([4.48, 2.91, 3.59, 3.67, 2.53, 2.04])
_HR_STANDING = np.array([4.89, 4.26, 4.49, 4.21, 5.08, 6.14])
_HC_SITTING = np.array([4.75, 2.49, 3.69, 2.06, 2.98, 2.62])
_HR_SITTING = np.array([4.96, 4.27, 4.59, 4.74, 4.44, 6.36])
_HC_SUPINE_A = np.array([1.11, 1.21, 1.49, 2.18, 0.67, 0.20])
_HC_SUPINE_B = np.array([0.35, 0.05, 0.70, 0.30, 0.49, 0.62])
_HR_SUPINE = np.array([5.48, 3.46, 4.52, 4.12, 5.03, 6.09])

_POSTURE_CODES = {
    Postures.standing.value: 0,
    Postures.sitting.value: 1,
    Postures.supine.value: 2,
}

_BLOOD_HEAT_CAPACITY = 1.163  # [W.h/(L.K)], so blood flow in L/h becomes W/K
_LEWIS_RATIO = 16.5  # [K/kPa]
_CLO_TO_M2K_W = 0.155  # [m2.K/W] per clo
_F_CL_SLOPE = 1.81  # clothing area factor is 1 + 1.81 * clothing resistance
_SHARE_HEAT_OF_EXERCISE = 0.78  # the other 22 % of the extra metabolism is work
_MAX_SKIN_BLOOD_FLOW = 90.0  # [L/h] for each segment
_TIME_STEP = 1  # [s]
_SECONDS_PER_ROW = 60


def stolwijk(
    tdb: NumericInput,
    tr: NumericInput,
    v: NumericInput,
    rh: NumericInput,
    met: NumericInput,
    clo: NumericInput,
    i_clo: NumericInput = 0.38,
    duration: int | list[int] = 60,
    posture: str | list[str] = Postures.standing.value,
    round_output: bool = True,
) -> Stolwijk:
    """Simulate body temperatures through time with the Stolwijk 25-node model.

    The model splits the body into six segments (head, trunk, arms, hands, legs and
    feet). Each segment has four layers (core, muscle, fat and skin), and a 25th node
    is the central blood [Stolwijk1971]_. The model follows the temperature of every
    node through time. It changes the skin blood flow, sweating and shivering in
    response to how far the head core and the skin are from their set points. This
    function is a port of the Python code that [Joshi2025]_ validated against
    measurements on people at rest and during exercise, in warm and hot conditions.

    Unlike most functions in this package, the inputs do not describe independent
    points. They describe one exposure. Pass one value for a condition that stays
    constant. Pass a list to change the conditions over time, with one value per
    phase and the length of each phase in ``duration``. The person is always the
    same, because the model has no input for body mass, height, age or sex. See the
    notes below.

    Parameters
    ----------
    tdb : float or list of floats
        Dry bulb air temperature, [°C].
    tr : float or list of floats
        Mean radiant temperature, [°C].
    v : float or list of floats
        Air speed, [m/s]. At 0.2 m/s or more the model uses forced convection and
        ignores ``posture``.
    rh : float or list of floats
        Relative humidity, [%].
    met : float or list of floats
        Metabolic rate, [met]. The model never produces less than the basal heat of
        86.45 W, which is about 0.79 met.
    clo : float or list of floats
        Clothing insulation, [clo]. The same value applies to every segment.
    i_clo : float or list of floats, optional
        Vapour permeability index of the clothing, [-]. Defaults to 0.38. It has no
        effect when ``clo`` is 0.
    duration : int or list of ints, optional
        Length of the exposure, or of each phase, [min]. Defaults to 60.
    posture : str or list of str, optional
        ``"standing"``, ``"sitting"`` or ``"supine"``. Defaults to ``"standing"``.
    round_output : bool, optional
        If True, rounds output value. If False, it does not round it. Defaults to True.

    Returns
    -------
    Stolwijk
        A dataclass containing one row per minute of the exposure. See
        :py:class:`~pythermalcomfort.classes_return.Stolwijk` for more details. To
        access the core temperature, use the ``t_core`` attribute of the returned
        ``Stolwijk`` instance, e.g., ``result.t_core``.

    Raises
    ------
    ValueError
        If a value is missing, infinite or physically impossible, or if two inputs
        hold a different number of phases.
    TypeError
        If an input has the wrong type, or ``duration`` is not a whole number.

    Notes
    -----
    - The person is fixed. The body has a surface area of 1.889 m2, and the heat
      capacities, blood flows and set points are those of the standard man of
      [Stolwijk1971]_. The model therefore cannot tell a small person from a large
      one.
    - The simulation starts with every node at its set point, which is a person in
      thermal balance. To start from another state, add a first phase that brings the
      person to it.
    - [Joshi2025]_ compared the model with measurements in air temperatures from 21
      to 49.5 °C. The model did not meet their tolerance of 0.5 °C for core
      temperature in the hottest case. Nobody has compared this version with
      measurements in the cold.
    - The model takes steps of one second and returns the state every minute. The
      row for minute 0 is the state one second after the start, because the code of
      [Joshi2025]_ stores each row after the step that begins at that minute.
    - The heat flows are divided by the surface area of 1.889 m2, so that they have
      the same unit as in the other models of this package.

    Examples
    --------
    .. code-block:: python

        from pythermalcomfort.models import stolwijk

        # one hour standing at 40 °C without clothing
        result = stolwijk(tdb=40, tr=40, v=0.1, rh=30, met=1.2, clo=0)
        print(result.t_core[-1])  # 37.57
        print(result.t_skin_mean[-1])  # 36.27

        # 30 minutes of rest, then 60 minutes of exercise in the heat
        result = stolwijk(
            tdb=[28, 40],
            tr=[28, 40],
            v=[0.1, 0.5],
            rh=[50, 30],
            met=[1.0, 4.0],
            clo=0.3,
            duration=[30, 60],
        )
        print(result.time[[0, 30, 90]])  # [ 0 30 90]
        print(result.t_core[[0, 30, 90]])  # [37.03 37.14 38.11]
    """
    StolwijkInputs(
        tdb=tdb,
        tr=tr,
        v=v,
        rh=rh,
        met=met,
        clo=clo,
        i_clo=i_clo,
        duration=duration,
        posture=posture,
        round_output=round_output,
    )

    posture_values = np.atleast_1d(np.asarray(posture, dtype=object))
    posture_codes = np.array(
        [
            _POSTURE_CODES[str(p.value if isinstance(p, Postures) else p).lower()]
            for p in posture_values
        ],
        dtype=np.int64,
    )
    tdb, tr, v, rh, met, clo, i_clo, duration, posture_codes = np.broadcast_arrays(
        np.atleast_1d(np.asarray(tdb, dtype=float)),
        np.atleast_1d(np.asarray(tr, dtype=float)),
        np.atleast_1d(np.asarray(v, dtype=float)),
        np.atleast_1d(np.asarray(rh, dtype=float)),
        np.atleast_1d(np.asarray(met, dtype=float)),
        np.atleast_1d(np.asarray(clo, dtype=float)),
        np.atleast_1d(np.asarray(i_clo, dtype=float)),
        np.atleast_1d(np.asarray(duration, dtype=np.int64)),
        posture_codes,
    )

    r_cl = _CLO_TO_M2K_W * clo  # [m2.K/W]
    r_e_cl = r_cl / (i_clo * _LEWIS_RATIO / 1000)  # [m2.Pa/W]
    phase_end = np.cumsum(duration) * 60  # [s]

    t_nodes, w, e_skin, q_sensible, q_res = _simulate(
        tdb=np.ascontiguousarray(tdb),
        tr=np.ascontiguousarray(tr),
        v=np.ascontiguousarray(v),
        rh=np.ascontiguousarray(rh) / 100,
        met=np.ascontiguousarray(met),
        r_cl=np.ascontiguousarray(r_cl),
        r_e_cl=np.ascontiguousarray(r_e_cl),
        posture=np.ascontiguousarray(posture_codes),
        phase_end=np.ascontiguousarray(phase_end),
    )

    t_skin_mean = t_nodes[:, 3:_BLOOD:4] @ (_AREA / _AREA_TOTAL)
    output = {
        "t_core": t_nodes[:, _TRUNK_CORE],
        "t_skin_mean": t_skin_mean,
        "w": w,
        "e_skin": e_skin / _AREA_TOTAL,
        "q_sensible": q_sensible / _AREA_TOTAL,
        "q_res": q_res / _AREA_TOTAL,
        "t_nodes": t_nodes,
    }
    if round_output:
        decimals = {"e_skin": 1, "q_sensible": 1, "q_res": 1}
        output = {
            key: np.round(value, decimals.get(key, 2)) for key, value in output.items()
        }

    return Stolwijk(time=np.arange(t_nodes.shape[0]), **output)


@jit(nopython=True, cache=True)
def _p_sat(t_k):  # pragma: no cover - compiled by numba
    """Saturation vapour pressure [Pa] at a temperature in kelvin.

    The model keeps the equation of Joshi et al. (2025) so that it reproduces their
    results, rather than the one in :py:mod:`pythermalcomfort.psychrometrics`.
    """
    return np.exp(77.3450 + 0.0057 * t_k - 7235 / t_k) / t_k**8.2


@jit(nopython=True, cache=True)
def _simulate(
    tdb, tr, v, rh, met, r_cl, r_e_cl, posture, phase_end
):  # pragma: no cover - compiled by numba
    """Run the 25-node model and return its state every minute.

    Parameters
    ----------
    tdb, tr : numpy.ndarray
        Air and mean radiant temperature of each phase, [°C].
    v : numpy.ndarray
        Air speed of each phase, [m/s].
    rh : numpy.ndarray
        Relative humidity of each phase as a fraction, [-].
    met : numpy.ndarray
        Metabolic rate of each phase, [met].
    r_cl, r_e_cl : numpy.ndarray
        Thermal [m2.K/W] and evaporative [m2.Pa/W] resistance of the clothing.
    posture : numpy.ndarray
        Posture of each phase: 0 standing, 1 sitting, 2 supine.
    phase_end : numpy.ndarray
        Time at which each phase ends, [s].

    Returns
    -------
    tuple of numpy.ndarray
        Node temperatures [°C], mean skin wettedness [-], and the evaporative,
        sensible and respiratory heat losses [W], with one row per minute.
    """
    n_phases = tdb.shape[0]
    total_seconds = phase_end[-1]
    n_rows = total_seconds // _SECONDS_PER_ROW + 1

    out_t = np.empty((n_rows, _N_NODES))
    out_w = np.empty(n_rows)
    out_e_skin = np.empty(n_rows)
    out_q_sensible = np.empty(n_rows)
    out_q_res = np.empty(n_rows)

    t = _T_SET.copy()
    capacity_rate = _HEAT_CAPACITY / _TIME_STEP  # [W/K]

    h_total = np.zeros(_N_SEGMENTS)
    t_operative = np.zeros(_N_SEGMENTS)
    q_shivering = np.zeros(_N_SEGMENTS)
    q_exercise = np.zeros(_N_SEGMENTS)
    q_evaporation = np.zeros(_N_SEGMENTS)
    wettedness = np.zeros(_N_SEGMENTS)
    blood_flow = np.zeros(_N_NODES)
    matrix = np.zeros((_N_NODES, _N_NODES))
    rhs = np.zeros(_N_NODES)

    phase = 0
    row = 0
    # The loop includes the last second, as the code of Joshi et al. (2025) does. A
    # phase applies from its first second up to, but not including, the first second
    # of the next phase. The last phase also applies at its own end.
    for second in range(total_seconds + 1):
        while phase < n_phases - 1 and second >= phase_end[phase]:
            phase += 1

        t_air = tdb[phase] + c_to_k
        t_radiant = tr[phase] + c_to_k
        p_air = rh[phase] * _p_sat(t_air)  # [Pa]
        air_speed = v[phase]
        r_clothing = r_cl[phase]
        f_cl = 1.0 + _F_CL_SLOPE * r_clothing

        # ---- how far each node is from its set point
        error_head = t[_HEAD_CORE] - _T_SET[_HEAD_CORE]
        warm_skin = 0.0
        cold_skin = 0.0
        for i in range(_N_SEGMENTS):
            error = t[4 * i + 3] - _T_SET[4 * i + 3]
            warm_skin += _SHARE_SKIN_SIGNAL[i] * max(error, 0.0)
            cold_skin += _SHARE_SKIN_SIGNAL[i] * abs(min(error, 0.0))
        skin_signal = warm_skin - cold_skin

        # ---- commands for skin blood flow, shivering and sweating
        dilation = max(117.0 * error_head + 7.5 * skin_signal, 0.0)
        constriction = max(-5.0 * error_head - 5.0 * skin_signal, 0.0)
        # Joshi et al. (2025) set no lower limit of 0 here. A warm head with a cold
        # skin gives a negative value, which removes heat from the muscles.
        shivering = 24.36 * -error_head * cold_skin
        sweating = max(371.2 * error_head + 33.64 * skin_signal, 0.0)

        # ---- metabolic heat above the basal value goes to the working muscles
        q_metabolic = met[phase] * met_to_w_m2 * _AREA_TOTAL
        q_exercise_total = (
            max(q_metabolic - _Q_BASAL_TOTAL, 0.0) * _SHARE_HEAT_OF_EXERCISE
        )

        q_sensible = 0.0
        q_latent = 0.0
        w_mean = 0.0
        for i in range(_N_SEGMENTS):
            core = 4 * i
            skin = core + 3
            error_skin = t[skin] - _T_SET[skin]

            # heat transfer coefficients of the skin surface, [W/(m2.K)]
            if air_speed >= _AIR_SPEED_FORCED:
                h_c = _HC_FORCED_A[i] * air_speed ** _HC_FORCED_B[i]
                h_r = _HR_STANDING[i]
            elif posture[phase] == 1:
                h_c = _HC_SITTING[i]
                h_r = _HR_SITTING[i]
            elif posture[phase] == 2:
                h_c = _HC_SUPINE_A[i] * abs(t[skin] - t_air) ** _HC_SUPINE_B[i]
                h_r = _HR_SUPINE[i]
            else:
                h_c = _HC_STANDING[i]
                h_r = _HR_STANDING[i]

            # dry and evaporative heat transfer through the clothing
            h_total[i] = 1.0 / (r_clothing + 1.0 / (f_cl * (h_c + h_r)))
            t_operative[i] = (h_c * t_air + h_r * t_radiant) / (h_c + h_r)
            h_evaporation = 1.0 / (
                r_e_cl[phase] + 1.0 / (f_cl * h_c * _LEWIS_RATIO / 1000)
            )  # [W/(m2.Pa)]
            q_evaporation_max = h_evaporation * (_p_sat(t[skin]) - p_air) * _AREA[i]

            # sweat evaporates up to what the environment allows
            q_sweat = min(
                _SHARE_SWEAT[i] * sweating * 2.0 ** (error_skin / 10.0),
                q_evaporation_max,
            )
            wettedness[i] = 0.06 + 0.94 * q_sweat / q_evaporation_max
            q_evaporation[i] = wettedness[i] * q_evaporation_max

            q_shivering[i] = _SHARE_SHIVERING[i] * shivering
            q_exercise[i] = _SHARE_WORK[i] * q_exercise_total

            # blood flow: basal in the core and fat, raised by the heat produced in
            # the muscle, and set by the commands in the skin
            blood_flow[core] = _BLOOD_FLOW_BASAL[core]
            blood_flow[core + 1] = (
                _BLOOD_FLOW_BASAL[core + 1]
                + (q_shivering[i] + q_exercise[i]) / _BLOOD_HEAT_CAPACITY
            )
            blood_flow[core + 2] = _BLOOD_FLOW_BASAL[core + 2]
            blood_flow[skin] = min(
                (_BLOOD_FLOW_BASAL[skin] + _SHARE_DILATION[i] * dilation)
                / (1.0 + _SHARE_CONSTRICTION[i] * constriction)
                * 2.0 ** (error_skin / 6.0),
                _MAX_SKIN_BLOOD_FLOW,
            )

            q_sensible += h_total[i] * (t[skin] - t_operative[i]) * _AREA[i]
            q_latent += q_evaporation[i]
            w_mean += wettedness[i] * _AREA[i] / _AREA_TOTAL

        # ---- heat loss by respiration, taken from the trunk core
        q_res = (
            0.0014 * (34.0 + c_to_k - t_air) + 0.0173 * (5.87 - p_air / 1000)
        ) * q_metabolic

        # ---- implicit step: solve matrix @ t_new = rhs. Every node exchanges heat
        # with its neighbours in the segment by conduction, and with the central
        # blood through its blood flow. The skin also exchanges heat with the
        # environment.
        blood_total = 0.0
        for i in range(_N_SEGMENTS):
            core = 4 * i
            for layer in range(4):
                node = core + layer
                blood = _BLOOD_HEAT_CAPACITY * blood_flow[node]
                blood_total += blood
                inwards = _CONDUCTANCE[node - 1] if layer > 0 else 0.0
                outwards = _CONDUCTANCE[node]
                matrix[node, node] = capacity_rate[node] + blood + inwards + outwards
                if layer > 0:
                    matrix[node, node - 1] = -inwards
                if layer < 3:
                    matrix[node, node + 1] = -outwards
                matrix[node, _BLOOD] = -blood
                matrix[_BLOOD, node] = -blood
                rhs[node] = capacity_rate[node] * t[node] + _Q_BASAL[node]
            rhs[core + 1] += q_shivering[i] + q_exercise[i]
            skin = core + 3
            matrix[skin, skin] += h_total[i] * _AREA[i]
            rhs[skin] += h_total[i] * _AREA[i] * t_operative[i] - q_evaporation[i]
        rhs[_TRUNK_CORE] -= q_res
        matrix[_BLOOD, _BLOOD] = capacity_rate[_BLOOD] + blood_total
        rhs[_BLOOD] = capacity_rate[_BLOOD] * t[_BLOOD]

        t = np.linalg.solve(matrix, rhs)

        if second % _SECONDS_PER_ROW == 0:
            out_t[row, :] = t - c_to_k
            out_w[row] = w_mean
            out_e_skin[row] = q_latent
            out_q_sensible[row] = q_sensible
            out_q_res[row] = q_res
            row += 1

    return out_t, out_w, out_e_skin, out_q_sensible, out_q_res
