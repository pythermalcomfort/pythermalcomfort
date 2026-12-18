from __future__ import annotations

import math

import numpy as np
from numba import jit

from pythermalcomfort.classes_input import HavenithTwoNodesInputs, NumericInput
from pythermalcomfort.classes_return import HavenithTwoNodes
from pythermalcomfort.psychrometrics import p_sat_torr
from pythermalcomfort.utilities import Postures, Sex

# Values of the standard person of the original model, from the program listing in
# the appendix of Havenith (1997)
_BSA_STANDARD = 1.965  # body surface area, m2
_LEAN_BODY_MASS_STANDARD = 63.8  # lean body mass, kg


def two_nodes_havenith(
    tdb: NumericInput,
    tr: NumericInput,
    v: NumericInput,
    rh: NumericInput,
    met: NumericInput,
    clo: NumericInput,
    wme: NumericInput = 0,
    weight: NumericInput = 75,
    height: NumericInput = 1.83,
    body_fat: NumericInput = 15,
    age: NumericInput = 25,
    sex: str | list[str] = Sex.male.value,
    vo2_max: NumericInput = 40,
    acclimation_days: NumericInput = 0,
    duration: int = 60,
    body_surface_area: NumericInput | None = None,
    p_atm: NumericInput = 101325,
    position: str = Postures.standing.value,
    w_max: NumericInput | None = None,
    t_core_initial: NumericInput = 36.8,
    t_skin_initial: NumericInput = 33.7,
    round_output: bool = True,
) -> HavenithTwoNodes:
    """Calculate core and skin temperature with the individualized two-node model of
    Havenith [Havenith2001]_.

    The model adapts the control equations of a two-node model to the person: body
    mass, body surface area, body fat, aerobic fitness and heat acclimation change
    the heat capacity of the body, the heat resistance between core and skin,
    sweating and skin blood flow. It returns the state of the person after
    ``duration`` minutes in constant conditions.

    Parameters
    ----------
    tdb : float or list of floats
        Dry bulb air temperature, [°C].
    tr : float or list of floats
        Mean radiant temperature, [°C].
    v : float or list of floats
        Air speed, [m/s].
    rh : float or list of floats
        Relative humidity, [%].
    met : float or list of floats
        Metabolic rate, [met].
    clo : float or list of floats
        Clothing insulation, [clo].
    wme : float or list of floats, optional
        External work, [met]. Defaults to 0.
    weight : float or list of floats, optional
        Body mass, [kg]. Defaults to 75.
    height : float or list of floats, optional
        Height, [m]. Defaults to 1.83.
    body_fat : float or list of floats, optional
        Body fat, [%]. Defaults to 15.
    age : float or list of floats, optional
        Age, [years]. It is only used to estimate the thickness of the skin and fat
        layer from ``body_fat``. Defaults to 25.
    sex : str or list of str, optional
        "male" or "female". It is only used to estimate the thickness of the skin and
        fat layer from ``body_fat``. Defaults to "male".
    vo2_max : float or list of floats, optional
        Maximal oxygen uptake, [mL/kg/min]. The model uses 20 for lower values and 60
        for higher values. Defaults to 40.
    acclimation_days : float or list of floats, optional
        Number of days of heat acclimation. Defaults to 0.
    duration : int, optional
        Length of the exposure, [minutes]. The model advances in steps of one minute.
        Defaults to 60.
    body_surface_area : float or list of floats, optional
        Body surface area, [m2]. If None, it is calculated from ``weight`` and
        ``height`` with the DuBois equation. Defaults to None.
    p_atm : float or list of floats, optional
        Atmospheric pressure, [Pa]. Defaults to 101325.
    position : str, optional
        Select either "sitting" or "standing". Defaults to "standing".
    w_max : float or list of floats, optional
        Maximum skin wettedness, adimensional. If None, it is calculated from the air
        speed as in :py:func:`~pythermalcomfort.models.two_nodes_gagge.two_nodes_gagge`.
        Defaults to None.
    t_core_initial : float or list of floats, optional
        Core temperature at the start of the exposure, [°C]. Defaults to 36.8.
    t_skin_initial : float or list of floats, optional
        Mean skin temperature at the start of the exposure, [°C]. Defaults to 33.7.
    round_output : bool, optional
        If True, rounds output values. If False, it does not round them. Defaults to
        True.

    Returns
    -------
    HavenithTwoNodes
        A dataclass containing the core temperature, the skin temperature, the skin
        blood flow, the sweat rate and the skin wettedness at the end of the exposure.
        See :py:class:`~pythermalcomfort.classes_return.HavenithTwoNodes` for more
        details. To access the core temperature use the `t_core` attribute of the
        returned instance, e.g., `result.t_core`.

    Notes
    -----
    .. warning::
        This implementation has not been validated. No reference values of the
        original program are published. Table 3 of [Havenith2001]_ gives the change in
        core temperature when one characteristic of the person changes. In a rough
        comparison for the same absolute work load, this function reproduced the
        direction of every change, and the size of the changes for body surface area
        and acclimation, but its changes for body mass and body fat were a third of
        the published ones or less. Work loads relative to the maximal oxygen uptake
        were not compared.

    [Havenith2001]_ individualized the two-node model of Lotens, which joins the
    physiological model of Gagge [Gagge1986]_ to a detailed model of clothing. The
    control equations come from the paper and from the program listing in the
    appendix of [Havenith1997]_. The two give different equations for the heat
    resistance of the skin and fat layer, and this function follows the paper. The
    size of the skin compartment comes from the listing, which may have been tuned to
    the resistance of the listing. Neither source gives the heat exchange between the skin and the
    environment, so this function calculates it as
    :py:func:`~pythermalcomfort.models.two_nodes_gagge.two_nodes_gagge` does. The
    clothing model of Lotens is not included.

    The model was developed and validated for heat stress during exercise. A NaN in
    any input returns NaN for that point.

    To simulate an exposure made of several phases, such as rest followed by work,
    call the function once for each phase and pass the `t_core` and `t_skin` of one
    phase as the ``t_core_initial`` and ``t_skin_initial`` of the next.

    Examples
    --------
    .. code-block:: python

        from pythermalcomfort.models import two_nodes_havenith

        # a person of 75 kg and 1.83 m working for one hour in a warm humid room
        result = two_nodes_havenith(
            tdb=35, tr=35, v=0.2, rh=80, met=3.5, clo=0.1, wme=0.5
        )
        print(result.t_core)  # 38.22

        # the same exposure for a lighter and a heavier person
        result = two_nodes_havenith(
            tdb=35, tr=35, v=0.2, rh=80, met=3.5, clo=0.1, wme=0.5, weight=[55, 90]
        )
        print(result.t_core)  # [38.43 38.1 ]

        # 30 minutes of rest followed by 60 minutes of work
        rest = two_nodes_havenith(
            tdb=35, tr=35, v=0.2, rh=80, met=1.0, clo=0.1, duration=30
        )
        work = two_nodes_havenith(
            tdb=35,
            tr=35,
            v=0.2,
            rh=80,
            met=3.5,
            clo=0.1,
            wme=0.5,
            duration=60,
            t_core_initial=rest.t_core,
            t_skin_initial=rest.t_skin,
        )
        print(work.t_core)  # 38.28
    """
    # Validate inputs
    HavenithTwoNodesInputs(
        tdb=tdb,
        tr=tr,
        v=v,
        rh=rh,
        met=met,
        clo=clo,
        wme=wme,
        weight=weight,
        height=height,
        body_fat=body_fat,
        age=age,
        sex=sex,
        vo2_max=vo2_max,
        acclimation_days=acclimation_days,
        duration=duration,
        body_surface_area=body_surface_area,
        p_atm=p_atm,
        position=position,
        w_max=w_max,
        t_core_initial=t_core_initial,
        t_skin_initial=t_skin_initial,
        round_output=round_output,
    )

    tdb = np.asarray(tdb, dtype=float)
    tr = np.asarray(tr, dtype=float)
    v = np.asarray(v, dtype=float)
    rh = np.asarray(rh, dtype=float)
    met = np.asarray(met, dtype=float)
    clo = np.asarray(clo, dtype=float)
    wme = np.asarray(wme, dtype=float)
    weight = np.asarray(weight, dtype=float)
    height = np.asarray(height, dtype=float)
    body_fat = np.asarray(body_fat, dtype=float)
    age = np.asarray(age, dtype=float)
    vo2_max = np.asarray(vo2_max, dtype=float)
    acclimation_days = np.asarray(acclimation_days, dtype=float)
    p_atm = np.asarray(p_atm, dtype=float)
    t_core_initial = np.asarray(t_core_initial, dtype=float)
    t_skin_initial = np.asarray(t_skin_initial, dtype=float)

    is_female = np.char.lower(np.asarray(sex, dtype=str)) == Sex.female.value

    if body_surface_area is None:
        # DuBois equation with the coefficient of the program listing
        body_surface_area = 0.2024 * weight**0.425 * height**0.725
    body_surface_area = np.asarray(body_surface_area, dtype=float)

    # the kernel reads a value that is not positive as "calculate w_max"
    w_max = np.asarray(-1.0 if w_max is None else w_max, dtype=float)

    vapor_pressure = rh * p_sat_torr(tdb=tdb) / 100

    t_core, t_skin, m_bl, m_rsw, w = np.vectorize(_havenith_two_nodes, cache=True)(
        tdb=tdb,
        tr=tr,
        v=v,
        met=met,
        clo=clo,
        vapor_pressure=vapor_pressure,
        wme=wme,
        weight=weight,
        body_surface_area=body_surface_area,
        body_fat=body_fat,
        age=age,
        is_female=is_female,
        vo2_max=vo2_max,
        acclimation_days=acclimation_days,
        duration=duration,
        p_atm=p_atm,
        is_sitting=position == Postures.sitting.value,
        w_max=w_max,
        t_core_initial=t_core_initial,
        t_skin_initial=t_skin_initial,
    )

    output = {
        "t_core": t_core,
        "t_skin": t_skin,
        "m_bl": m_bl,
        "m_rsw": m_rsw,
        "w": w,
    }

    for key, value in output.items():
        if round_output:
            value = np.around(value, 2)  # noqa: PLW2901
        # return a float for scalar inputs and an array for array inputs
        output[key] = value.item() if np.ndim(value) == 0 else value

    return HavenithTwoNodes(**output)


@jit(nopython=True, cache=True)
def _fat_skin_thickness(body_fat, age, is_female):
    """Estimate the thickness of the skin and subcutaneous fat layer, in mm.

    The body density follows from the body fat with the equation of Siri. The sum of
    seven skinfolds is then found by raising it in steps of 1 mm until the density
    equation of Jackson and Pollock gives that body density, as the program listing of
    Havenith (1997) does. The thickness of the layer is half the mean skinfold.
    """
    density = 4.95 / (body_fat / 100.0 + 4.5)
    sum_skinfolds = 0.0
    x = 3.0
    while x > density:
        if is_female:
            x = (
                1.097
                - 0.00046971 * sum_skinfolds
                + 0.00000056 * sum_skinfolds * sum_skinfolds
                - 0.00012828 * age
            )
        else:
            x = (
                1.112
                - 0.00043499 * sum_skinfolds
                + 0.00000055 * sum_skinfolds * sum_skinfolds
                - 0.00028826 * age
            )
        sum_skinfolds += 1.0
        # the quadratic equation may never reach the density, so stop at the largest
        # sum of skinfolds in the data of Jackson and Pollock
        if sum_skinfolds > 280.0:
            x = density
    return sum_skinfolds / 14.0


@jit(nopython=True, cache=True)
def _individual_parameters(
    weight,
    body_surface_area,
    body_fat,
    age,
    is_female,
    vo2_max,
    acclimation_days,
):
    """Calculate the parameters that individualize the model.

    Returns
    -------
    tuple
        ``x_bsa`` and ``x_lbm``, the body surface area and the lean body mass divided
        by those of the standard person; ``c_body``, the specific heat of the body,
        [J/(kg K)]; ``r_fat_skin``, the heat resistance of the skin and fat layer,
        [m2 K/W]; ``offset``, the shift of the core temperature threshold of sweating
        and of skin blood flow, [°C]; ``gain_sweating``, the multiplier of the gain of
        sweating; ``x_sweating_max`` and ``x_blood_flow_max``, the multipliers of the
        maximal sweat rate and of the maximal skin blood flow.
    """
    # the first day of acclimation has no effect (Eq. 10)
    acclim = 1.0 - math.exp(-0.3 * max(acclimation_days - 1.0, 0.0))
    # aerobic fitness, relative to a maximal oxygen uptake of 40 mL/kg/min (Eq. 11)
    fit = min(max(vo2_max - 40.0, -20.0), 20.0)

    x_bsa = body_surface_area / _BSA_STANDARD
    x_lbm = 0.01 * (100.0 - body_fat) * weight / _LEAN_BODY_MASS_STANDARD
    # specific heat of fat and of the other tissues, weighted by mass (Eq. 3)
    c_body = 0.01 * (body_fat * 2510.0 + (100.0 - body_fat) * 3650.0)
    # 2 mm of skin and the rest fat (Eq. 8). A layer thinner than the skin alone
    # would give a resistance below that of the skin, so it is limited to 2 mm
    thickness = max(
        _fat_skin_thickness(body_fat=body_fat, age=age, is_female=is_female), 2.0
    )
    r_fat_skin = (thickness - 2.0) * 0.0048 + 0.0044

    offset = -fit / 10.0 * 0.1 - acclim * 0.25  # Eq. 12
    gain_sweating = (1.0 + fit / 20.0 * 0.35) * (1.0 + acclim * 0.15)  # Eq. 13
    x_sweating_max = 1.0 + fit / 20.0 * 0.25 + acclim * 0.25  # Eq. 14
    x_blood_flow_max = 1.0 + fit / 60.0 + acclim * 0.15  # Eq. 15

    return (
        x_bsa,
        x_lbm,
        c_body,
        r_fat_skin,
        offset,
        gain_sweating,
        x_sweating_max,
        x_blood_flow_max,
    )


@jit(nopython=True, cache=True)
def _thermoregulation(
    t_core,
    t_skin,
    activity,
    r_core_skin,
    x_bsa,
    x_lbm,
    r_fat_skin,
    offset,
    gain_sweating,
    x_sweating_max,
    x_blood_flow_max,
):
    """Calculate the physiological responses for the current body temperatures.

    This is the subroutine THREG of the program listing of Havenith (1997), with the
    resistance of the skin and fat layer of Havenith (2001).

    Returns
    -------
    tuple
        ``m_bl``, skin blood flow, [L/h/m2]; ``alfa``, the fraction of the body mass
        in the skin compartment; ``m_rsw``, regulatory sweating, [g/h/m2]; ``m``, the
        metabolic rate with shivering, [W/m2]; ``r_core_skin``, the heat resistance
        between core and skin, [m2 K/W].
    """
    temp_skin_neutral = 33.7
    temp_core_neutral = 36.8
    c_dil = 45.0  # driving coefficient for vasodilation
    c_str = 0.1  # driving coefficient for vasoconstriction
    c_sw = 170.0  # driving coefficient for regulatory sweating
    max_sweating = 0.222 * 3600.0  # g/h/m2
    max_skin_blood_flow = 90.0  # L/h/m2

    warm_sk = max(t_skin - temp_skin_neutral, 0.0)
    cold_sk = max(temp_skin_neutral - t_skin, 0.0)
    # fitness and acclimation lower the core temperature at which skin blood flow
    # and sweating start to rise
    warm_core = max(t_core - (temp_core_neutral + offset), 0.0)
    cold_core = max((temp_core_neutral + offset) - t_core, 0.0)

    # skin blood flow, with the local effect of a warm skin
    m_bl = (
        x_bsa
        * (6.3 + c_dil * warm_core)
        / (1.0 + c_str * cold_sk)
        * 2.0 ** (warm_sk / 6.0)
    )
    m_bl = max(m_bl, 0.5)
    m_bl = min(m_bl, max_skin_blood_flow * x_blood_flow_max * x_bsa)

    # the skin compartment grows with the heat resistance between core and skin,
    # which was calculated in the previous time step
    alfa = min(max(0.08 + 2.0 * r_core_skin, 0.1), 0.35)

    # sweating responds twelve times more to the core than to the skin
    m_rsw = (
        x_bsa
        * gain_sweating
        * (0.92 * c_sw * (warm_core - cold_core) + 0.08 * c_sw * (warm_sk - cold_sk))
        * math.exp(warm_sk / 10.7)
    )
    m_rsw = max(m_rsw, 3.6)
    m_rsw = min(m_rsw, x_bsa * max_sweating * x_sweating_max)

    # shivering scales with the lean body mass
    met_shivering = min(19.4 * cold_sk * cold_core * x_lbm, 225.0 * x_lbm)
    m = activity + met_shivering

    # countercurrent heat exchange lowers the heat carried by the blood to a cold skin
    efficiency = 0.25
    if t_skin > 15.0:
        efficiency = (t_skin - 15.0) * 0.05 + 0.25
    if t_skin > 25.0:
        efficiency = (t_skin - 25.0) * 0.01 + 0.75
    efficiency = min(efficiency, 0.85)

    # blood flow through the working muscles lowers their resistance (Eq. 7)
    r_muscle = 0.05 / (1.0 + (m - 65.0) / 130.0)
    # Eq. 6, with the thermal capacity of blood of the listing, 1.167 Wh/(L °C)
    r_skin_blood_flow = 1.0 / (1.167 * efficiency * m_bl)
    r_core_skin = 1.0 / (1.0 / r_skin_blood_flow + 1.0 / (r_fat_skin + r_muscle))

    return m_bl, alfa, m_rsw, m, r_core_skin


@jit(nopython=True, cache=True)
def _havenith_two_nodes(
    tdb,
    tr,
    v,
    met,
    clo,
    vapor_pressure,
    wme,
    weight,
    body_surface_area,
    body_fat,
    age,
    is_female,
    vo2_max,
    acclimation_days,
    duration,
    p_atm,
    is_sitting,
    w_max,
    t_core_initial,
    t_skin_initial,
):
    """Run the model for one person and return the state at the end of the exposure.

    ``vapor_pressure`` is in torr. A ``w_max`` that is not positive means that the
    maximum skin wettedness is calculated from the air speed.
    """
    # A missing input gives NaN for every output
    if not (
        math.isfinite(tdb)
        and math.isfinite(tr)
        and math.isfinite(v)
        and math.isfinite(met)
        and math.isfinite(clo)
        and math.isfinite(vapor_pressure)
        and math.isfinite(wme)
        and math.isfinite(weight)
        and math.isfinite(body_surface_area)
        and math.isfinite(body_fat)
        and math.isfinite(age)
        and math.isfinite(vo2_max)
        and math.isfinite(acclimation_days)
        and math.isfinite(p_atm)
        and math.isfinite(w_max)
        and math.isfinite(t_core_initial)
        and math.isfinite(t_skin_initial)
    ):
        nan = math.nan
        return nan, nan, nan, nan, nan

    (
        x_bsa,
        x_lbm,
        c_body,
        r_fat_skin,
        offset,
        gain_sweating,
        x_sweating_max,
        x_blood_flow_max,
    ) = _individual_parameters(
        weight=weight,
        body_surface_area=body_surface_area,
        body_fat=body_fat,
        age=age,
        is_female=is_female,
        vo2_max=vo2_max,
        acclimation_days=acclimation_days,
    )

    # --- heat exchange between the skin and the environment, as in two_nodes_gagge
    air_speed = max(v, 0.1)
    met_factor = 58.2  # met conversion factor
    sbc = 0.000000056697  # Stefan-Boltzmann constant (W/m2K4)
    pressure_in_atmospheres = p_atm / 101325
    r_clo = 0.155 * clo  # thermal resistance of clothing, °C m2/W
    f_a_cl = 1.0 + 0.15 * clo  # increase in body surface area due to clothing
    lr = 2.2 / pressure_in_atmospheres  # Lewis ratio
    activity = met * met_factor  # metabolic rate without shivering, W/m2
    work = wme * met_factor  # external work, W/m2

    i_cl = 1.0  # permeation efficiency of water vapour naked skin
    if clo > 0:
        i_cl = 0.45  # permeation efficiency of water vapour through the clothing layer

    if w_max <= 0:  # the user did not pass a value of w_max
        w_max = 0.38 * pow(air_speed, -0.29)  # critical skin wettedness naked
        if clo > 0:
            w_max = 0.59 * pow(air_speed, -0.08)  # critical skin wettedness clothed

    # h_cc corrected convective heat transfer coefficient
    h_cc = 3.0 * pow(pressure_in_atmospheres, 0.53)
    # h_fc forced convective heat transfer coefficient, W/(m2 °C)
    h_fc = 8.600001 * pow((air_speed * pressure_in_atmospheres), 0.53)
    h_cc = max(h_cc, h_fc)
    if met > 0.85:
        h_c_met = 5.66 * (met - 0.85) ** 0.39
        h_cc = max(h_cc, h_c_met)

    h_r = 4.7  # linearized radiative heat transfer coefficient
    h_t = h_r + h_cc  # sum of convective and radiant heat transfer coefficient
    r_a = 1.0 / (f_a_cl * h_t)  # resistance of air layer to dry heat
    t_op = (h_r * tr + h_cc * tdb) / h_t  # operative temperature
    # ratio between the radiation area of the body and the body area
    f_r = 0.7 if is_sitting else 0.73

    # The listing does not give the unit of the humidity in its respiration term.
    # It is read here as the water vapour concentration of the air in g/m3, because
    # the constants then match those of Gagge in torr. It is calculated from the
    # vapour pressure in Pa and the gas constant of water vapour
    c_a = 1000.0 * vapor_pressure * 133.322 / (461.5 * (tdb + 273.15))

    t_core = t_core_initial
    t_skin = t_skin_initial
    m_bl = 0.0
    m_rsw = 0.0
    w = 0.0

    # the size of the skin compartment in the first step needs the heat resistance
    # between core and skin of the initial state
    (_, _, _, _, r_core_skin) = _thermoregulation(
        t_core=t_core,
        t_skin=t_skin,
        activity=activity,
        r_core_skin=0.0,
        x_bsa=x_bsa,
        x_lbm=x_lbm,
        r_fat_skin=r_fat_skin,
        offset=offset,
        gain_sweating=gain_sweating,
        x_sweating_max=x_sweating_max,
        x_blood_flow_max=x_blood_flow_max,
    )

    for _ in range(duration):
        m_bl, alfa, m_rsw, m, r_core_skin = _thermoregulation(
            t_core=t_core,
            t_skin=t_skin,
            activity=activity,
            r_core_skin=r_core_skin,
            x_bsa=x_bsa,
            x_lbm=x_lbm,
            r_fat_skin=r_fat_skin,
            offset=offset,
            gain_sweating=gain_sweating,
            x_sweating_max=x_sweating_max,
            x_blood_flow_max=x_blood_flow_max,
        )

        # t_cl temperature of the outer surface of clothing
        t_cl = (r_a * t_skin + r_clo * t_op) / (r_a + r_clo)  # initial guess
        n_iterations = 0
        tc_converged = False
        while not tc_converged:
            # 0.95 is the clothing emissivity from ASHRAE fundamentals Ch. 9.7 Eq. 35
            h_r = 4.0 * 0.95 * sbc * ((t_cl + tr) / 2.0 + 273.15) ** 3.0 * f_r
            h_t = h_r + h_cc
            r_a = 1.0 / (f_a_cl * h_t)
            t_op = (h_r * tr + h_cc * tdb) / h_t
            t_cl_new = (r_a * t_skin + r_clo * t_op) / (r_a + r_clo)
            if abs(t_cl_new - t_cl) <= 0.01:
                tc_converged = True
            t_cl = t_cl_new
            n_iterations += 1
            if n_iterations > 150:
                # the clothing temperature did not converge
                nan = math.nan
                return nan, nan, nan, nan, nan

        q_sensible = (t_skin - t_op) / (r_a + r_clo)  # sensible heat loss, W/m2

        e_rsw = 0.68 * m_rsw  # heat lost by vaporization of sweat, W/m2
        r_ea = 1.0 / (lr * f_a_cl * h_cc)  # evaporative resistance air layer
        r_ecl = r_clo / (lr * i_cl)
        e_max = (math.exp(18.6686 - 4030.183 / (t_skin + 235.0)) - vapor_pressure) / (
            r_ea + r_ecl
        )
        if e_max == 0:  # otherwise e_rsw / e_max cannot be calculated
            e_max = 0.001
        p_rsw = e_rsw / e_max  # ratio heat loss sweating to max heat loss sweating
        w = 0.06 + 0.94 * p_rsw  # skin wettedness
        e_diff = w * e_max - e_rsw  # vapor diffusion through skin
        if w > w_max:
            w = w_max
            p_rsw = (w_max - 0.06) / 0.94
            e_rsw = p_rsw * e_max
            e_diff = 0.06 * (1.0 - p_rsw) * e_max
        if e_max < 0:
            e_diff = 0
            e_rsw = 0
            w = w_max
        e_skin = e_rsw + e_diff  # total evaporative heat loss from the skin, W/m2

        # --- heat balance of the two nodes
        # respiratory heat loss, W/m2
        q_res = (0.0014 * (34.0 - tdb) + 0.0025 * (42.0 - c_a)) * m
        # heat flow from core to skin, W/m2
        hf_cs = (t_core - t_skin) / r_core_skin
        s_core = m - work - q_res - hf_cs  # rate of energy storage in the core
        s_skin = hf_cs - q_sensible - e_skin  # rate of energy storage in the skin
        # heat capacity of the two nodes, J/(m2 °C)
        tc_sk = alfa * weight * c_body / body_surface_area
        tc_cr = (1.0 - alfa) * weight * c_body / body_surface_area
        t_skin = t_skin + s_skin * 60.0 / tc_sk
        t_core = t_core + s_core * 60.0 / tc_cr

    return t_core, t_skin, m_bl, m_rsw, w
