from dataclasses import dataclass
import numpy as np
from pythermalcomfort.classes_input import HeatLimInputs, _HeatLimProfiles
from pythermalcomfort.classes_return import HEATLimLivability, HEATLimSurvivability
from pythermalcomfort._internal.validation import _finalize_scalar_or_array

sigma = 5.67E-08 # [W·m⁻²·K⁻⁴] Stefan-Boltzmann constant
LR = 16.5 # [K·kPa⁻¹] Lewis Relation
Lh_vap = 2426 # [J·g⁻¹] Latent heat of vaporisation of sweat at 30⁰C (Wenger, 1972) [Wenger1972]_


@dataclass(frozen=True)
class Profiles:
    """Predefined HEAT-Lim personal profiles.

    Use attributes such as `Profiles.OLDER_ADULT` or `Profiles.YOUNG_ADULT` to
    access reference profile values.

    For further information on the scientific rationale, parameter selection,
    default personal profiles, and guidance on creating custom profiles,
    see the `official HEAT-Lim repository
    <https://github.com/Heat-Futures-Laboratory/HEAT-Lim>`_.
    """

    YOUNG_ADULT = _HeatLimProfiles(
        mass=61.2, height=1.636, f_eff=0.73, Icl=0.36, Re_cl=0.01, wmax=0.75, srmax=0.41
    )
    OLDER_ADULT = _HeatLimProfiles(
        mass=61.2, height=1.595, f_eff=0.73, Icl=0.36, Re_cl=0.01, wmax=0.52, srmax=0.33
    )


def Psa_kPa_from_TaC(tdb: float) -> float:
    """Estimate the saturation vapour pressure of water. Uses the Antoine equation in the natural-log
    form commonly applied in human heat-balance modelling.

    Parameters
    ----------
    tdb : float
        Dry-bulb air temperature [°C]

    Returns
    -------
    float
        Saturated vapour pressure [kPa].
    """

    Psa_kPa = np.exp(18.956 - (4030.18 / (tdb + 235))) / 10
    return Psa_kPa


def Pv_kPa_from_Psa_rh(Psa_kPa: float, rh: float) -> float:
    """Estimate vapour pressure from saturated vapour pressure and relative humidity.

    Parameters
    ----------
    Psa_kPa : float
        Saturated vapour pressure [kPa].
    rh : float
        Relative humidity [%].

    Returns
    -------
    float
        Vapour pressure [kPa].
    """
    Pv_kPa = Psa_kPa * rh / 100
    return Pv_kPa


def get_METadults_conversion_factor(RER: float) -> float:
    """
        Calculate the energy expenditure conversion factor in METx to W/kg  based on the basal metabolic rate (BMR) across life span.
        Approaches are based on the BMR reported on the compendiums of physical activity,
        for adults older than 18 with fixed (VO2) and Respiratory Exchange Ratio (RER).

        Standardized resting metabolic rate is defined as 3.5 ml O2.kg⁻¹.min⁻¹ (Jetté et al., 1990) _[Jette1990]
        for adults 18-60, with a fixed energy yield of 20.38 kJ/L O₂ (i.e. respiratory exchange ratio of ~0.85).
            
        NOTE I: HEAT-Lim V1 assumes a respiratory exchange ratio of ~0.97 (a fixed energy yield of 21 kJ/L O₂). 
        (See Cramer and Jay, 2019) _[CramerJay2019].
            
        NOTE II: future developments will add variations for children and older adults based on Butte, et al. (2017)
        _[Butte2017] and Willis, et al. (2024) _[Willis2024] respectively.
            
        NOTE III: Harris-Benedict RMR equations could be used to reflect more accurate inter-individual variations
        in age, sex, height, and weight in METx estimates (Hermman, 2024) _[Hermman2024], once more data is available
        for a comprenhensive validation of inter-individual physical activity intensity across life span in the heat.
                
        Parameters:
    ----------
    RER: float
        Respiratory Exchange Ratio.

    Returns:
    ----------
    float
        The conversion factor for MET (young adults BMR) in Watts per kilogram (W*kg^-1)
    """

    # Young adults estimates
    Vo2_bmr = 3.5  # 3.5 ml O2.kg⁻¹.min⁻¹ (Jetté et al., 1990)
    # Energy yield in kJ/L of O2 as approximation in Cramer and Jay, when C02 production is not sampled
    # Note if the data was in kcal/L would need to conver to kJ/L first with (1 kcal = 4.186 kJ)
    if RER == 0.97:
        kJ_per_liter = 21  # kJ/l O2
    elif RER == 0.85:
        kJ_per_liter = 20.38  # kJ/l O2

    # Option 1: 21 kJ/l O2 (equivalent to a RER of ~0.97) ---- roughly 90 % carbs, 10% fat
    # Option 2: 20.38 kJ/l O2 (equivalent toa RER of ~0.85) ---- roughly 50% carbs, 10 % fat

    # Convert kJ/L to Joules/mL (multiplied by 1000 for Joules, divided by 1000 for mL, cancels out)
    joules_per_ml = kJ_per_liter

    # Calculate total energy expenditure per minute (J/kg/min)
    # Vo2_bmr is the oxigen expenditure at rest and joules_per_ml say how much heat is produced by that oxygen comsuption
    joules_per_kg_per_min = Vo2_bmr * joules_per_ml

    # Convert minutes to seconds (Joules/sec = Watts) -> W/kg
    watts_per_kg = joules_per_kg_per_min / 60.0
    return round(watts_per_kg, 3)


def MET_to_MetabolicRate_W_mass(MET: float, mass: float) -> float:
    """Convert metabolic heat production from metabolic equivalents to watts.
        The conversion factor is based on standardized resting metabolic rate,
        see: `get_METadults_conversion_factor()` function for details.
    ----------
    METS : float
        Energy expenditure [MET].
    mass : float
        Body mass [kg].

    Returns
    -------
    float
        Metabolic power [W].
    """
    # Here as legacy reference, the conversion factor for adults is based on a fixed energy yield of 21 kJ.l O2⁻¹ (i.e. respiratory exchange ratio of ~0.97).
    # factor_MET_YOUNG_ADULT_OLD = get_METadults_conversion_factor(0.97) #V1/V2
    factor_MET_YOUNG_ADULT_NEW = get_METadults_conversion_factor(0.85)  # V3
    Watts = MET * factor_MET_YOUNG_ADULT_NEW * mass
    return Watts


def MetabolicRate_W_to_MET_mass(Watts: float, mass: float) -> float:
    """Convert metabolic heat production from watts to metabolic equivalents.
        The conversion factor is based on standardized resting metabolic rate,
        see: `get_METadults_conversion_factor()` function for details.

    Parameters
    ----------
    Watts : float
        Metabolic power [W].
    mass : float
        Body mass [kg].

    Returns
    -------
    float
        Energy expenditure [MET].
    """
    # Here as legacy reference, the conversion factor for adults is based on a fixed energy yield of 21 kJ.l O2⁻¹ (i.e. respiratory exchange ratio of ~0.97).
    # factor_MET_YOUNG_ADULT_OLD = get_METadults_conversion_factor(0.97) #V1/V2
    factor_MET_YOUNG_ADULT_NEW = get_METadults_conversion_factor(0.85)  # V3
    MET = Watts / (factor_MET_YOUNG_ADULT_NEW * mass)
    return MET


def AD_from_mass_height(mass: float, Height: float) -> float:
    """Estimate Dubois body surface area from mass and height.

    Parameters
    ----------
    mass : float
        Body mass [kg].
    Height : float
        Body height [m].

    Returns
    -------
    float
        Body surface area [m²].
    """
    ad = 0.202 * (mass**0.425) * (Height**0.725)
    return ad


# =============================================================================
# Dry Heat Loss from the Skin (C+R)
# =============================================================================


def fcl_from_Icl(Icl: float) -> float:
    """Estimate clothing area factor from clothing insulation.

    Parameters
    ----------
    Icl : float
        Clothing insulation [clo].

    Returns
    -------
    float
        Clothing area factor [dimensionless].
    """
    fcl = 1 + (0.31 * Icl)
    return fcl


def hc_cof_from_Av(vr: float) -> float:
    """Estimate convective heat transfer coefficient from air speed following Parsons (2014)
        _[Parsons2014]_.

    Parameters
    ----------
    vr : float
        Air speed [m·s⁻¹].

    Returns
    -------
    float
        Convective heat transfer coefficient [W·m⁻²·K⁻¹].
    """
    hc_cof = np.where(vr < 0.2, 3.1, ((vr**0.6) * 8.3))
    return hc_cof


def Rcl_from_Icl(Icl: float) -> float:
    """Estimate dry clothing heat resistance from clothing insulation.

    Parameters
    ----------
    Icl : float
        Clothing insulation [clo].

    Returns
    -------
    float
        Dry clothing heat resistance [m²·°C·W⁻¹].
    """
    # Intrinsic clothing insulation
    Rcl = 0.155 * Icl
    return Rcl


def hr_cof_from_radiant_features(
    tr: float, tsk: float, Emm_sk: float, f_eff: float
) -> float:
    """Estimate radiative heat transfer coefficient.

    Parameters
    ----------
    tr : float
        Mean radiant temperature [°C].
    tsk : float
        Mean skin temperature [°C].
    Emm_sk : float
        Area-weighted emissivity of the clothed body surface [dimensionless].
    f_eff : float
        Effective radiative area factor [dimensionless].

    Returns
    -------
    float
        Radiative heat transfer coefficient [W·m⁻²·K⁻¹].
    """
    hr_cof = 4 * Emm_sk * sigma * f_eff * ((273.2 + (tsk + tr) / 2) ** 3)

    return hr_cof


def h_cof_from_hc_hr(hc_cof: float, hr_cof: float) -> float:
    """Estimate combined convective and radiative heat transfer coefficient.

    Parameters
    ----------
    hc_cof : float
        Convective heat transfer coefficient [W·m⁻²·K⁻¹].
    hr_cof : float
        Radiative heat transfer coefficient [W·m⁻²·K⁻¹].

    Returns
    -------
    float
        Combined heat transfer coefficient [W·m⁻²·K⁻¹].
    """
    h_cof = hc_cof + hr_cof
    return h_cof


def to_from_hr_tr_hc_ta(hr_cof: float, tr: float, hc_cof: float, tdb: float) -> float:
    """Estimate operative temperature from radiative and convective coefficients.

    Parameters
    ----------
    hr_cof : float
        Radiative heat transfer coefficient [W·m⁻²·K⁻¹].
    tr : float
        Mean radiant temperature [°C].
    hc_cof : float
        Convective heat transfer coefficient [W·m⁻²·K⁻¹].
    tdb : float
        Ambient temperature [°C].

    Returns
    -------
    float
        Operative temperature [°C].
    """
    t_o = ((hr_cof * tr) + (hc_cof * tdb)) / (hr_cof + hc_cof)
    return t_o


def Dry_Heat_Loss_c_plus_r(
    tsk: float, t_o: float, Icl: float, h_cof: float, ad: float
) -> float:
    """Estimate dry heat loss by convection and radiation.

    Parameters
    ----------
    tsk : float
        Mean skin temperature [°C].
    t_o : float
        Operative temperature [°C].
    Icl : float
        Clothing insulation [clo].
    h_cof : float
        Combined heat transfer coefficient [W·m⁻²·K⁻¹].
    ad : float
        Body surface area [m²].

    Returns
    -------
    float
        Dry heat loss [W].
    """
    fcl = fcl_from_Icl(Icl)	# [dimensionless] Clothing area factor (ratio of clothed body surface to nude body surface).
    Rcl = Rcl_from_Icl(Icl)  # [m2·⁰C·W-1] Intrinsic clothing insulation

    Dry_Heat_Loss_AD = (tsk - t_o) / (Rcl + (1 / (h_cof * fcl)))
    Dry_Heat_Loss = Dry_Heat_Loss_AD * ad  # conversion from W·m⁻² to W
    return Dry_Heat_Loss


# =============================================================================
# Heat Loss from Respiration (Cres+Eres)
# =============================================================================

def Cres_from_M_Ta(M:float,Ta_C:float,ad:float) -> float:
    """Estimate respiratory convective heat loss using ANSI/ASHRAE Standard 55 PMV/PPD method.

Parameters
----------
M : float
     Rate of metabolic energy expenditure [W].
Ta_C : float
    Dry-bulb air temperature [°C].
ad : float
    Body surface area [m²].

Returns
-------
float
    Respiratory convective heat loss [W].
"""
    M_m2 = M/ad #Metabolic rate per unit area [W·m⁻²]
    Cres = 0.0014*M_m2*(34-Ta_C)*ad
    return Cres

def Eres_from_M_Pv(M: float, Pv_kPa: float, ad: float) -> float:
    """Estimate respiratory evaporative heat loss using ANSI/ASHRAE Standard 55 PMV/PPD method _[ASHRAE552023].

Parameters
----------
M : float
     Rate of metabolic energy expenditure [W].
Pv_kPa : float
    Ambient vapour pressure [kPa].
ad : float
    Body surface area [m²].

Returns
-------
float
    Respiratory evaporative heat loss [W].
"""
    M_m2 = M/ad #Metabolic rate per unit area [W·m⁻²]
    Eres = 0.0173*M_m2*(5.86618428-Pv_kPa)*ad
    
    return Eres



# =============================================================================
# Estimation of Evaporation required and environmental possible
# =============================================================================


def Ereq(M: float, W: float, Dry_Heat_Loss: float, Cres: float, Eres: float) -> float:
    """Estimate required evaporative heat loss for heat balance.

    Parameters
    ----------
    M : float
        Rate of metabolic energy expenditure [W].
    W : float
        External work [W].
    Dry_Heat_Loss : float
        Dry heat loss by convection and radiation [W].
    Cres : float
        Respiratory convective heat loss [W].
    Eres : float
        Respiratory evaporative heat loss [W].

    Returns
    -------
    float
        Required evaporative heat exchange at skin to attain heat balance [W].
    """

    Hprod = M - W
    CEplus_res = Cres + Eres
    Ereq = Hprod - Dry_Heat_Loss - CEplus_res

    return Ereq


def he_cof(hc_cof: float) -> float:
    """Estimate evaporative heat transfer coefficient using the Lewis relation.

    Parameters
    ----------
    hc_cof : float
        Convective heat transfer coefficient [W·m⁻²·K⁻¹].

    Returns
    -------
    float
        Evaporative heat transfer coefficient [W·m⁻²·kPa⁻¹].
    """
    he_cof = hc_cof * LR
    return he_cof


def Emax_env(
    Psk_s: float, Pv_kPa: float, Re_cl: float, he_cof: float, Icl: float, ad: float
) -> float:
    """Estimate maximum evaporative heat loss at skin constrained by clothing.

        This is  the maximum evaporative heat loss for a given thermal environment
        and clothing, also known as the biophysical evaporative heat loss.

    Parameters
    ----------
    Psk_s : float
        Saturated vapour pressure at the skin [kPa].
    Pv_kPa : float
        Ambient vapour pressure [kPa].
    Re_cl : float
        Evaporative clothing resistance [m²·kPa·W⁻¹].
    he_cof : float
        Evaporative heat transfer coefficient [W·m⁻²·kPa⁻¹].
    Icl : float
        Clothing insulation [clo].
    ad : float
        Body surface area [m²].

    Returns
    -------
    float
        Maximum evaporative heat loss constrained by clothing [W].
    """
    fcl = fcl_from_Icl(
        Icl
    )  # Ratio of clothed body surface to nude body surface (dimensionless)

    Emax_env_AD = (Psk_s - Pv_kPa) / (Re_cl + (1 / (he_cof * fcl)))
    Emax_env = Emax_env_AD * ad
    return Emax_env


def Emax_wettedness(
    wmax: float,
    Psk_s: float,
    Pv_kPa: float,
    Re_cl: float,
    he_cof: float,
    Icl: float,
    ad: float,
) -> float:
    """Estimate maximum (environmental allowed) evaporative heat loss constrained by skin wettedness and clothing.

        This function estimates the biophysical evaporative heat loss accounting as additional
        constraing the capacity to physiologically wet the skin and thus distribute sweat across
        the skin surface in humid environments. This restriction is applied using the maximum skin wettedness.

    Parameters
    ----------
    wmax : float
        Maximum skin wettedness [dimensionless].
    Psk_s : float
        Saturated vapour pressure at the skin [kPa].
    Pv_kPa : float
        Ambient vapour pressure [kPa].
    Re_cl : float
        Evaporative clothing resistance [m²·kPa·W⁻¹].
    he_cof : float
        Evaporative heat transfer coefficient [W·m⁻²·kPa⁻¹].
    Icl : float
        Clothing insulation [clo].
    ad : float
        Body surface area [m²].

    Returns
    -------
    float
        Maximum evaporative heat loss constrained by wettedness [W].
    """

    fcl = fcl_from_Icl(
        Icl
    )  # Ratio of clothed body surface to nude body surface (dimensionless)

    Emax_wettedness_AD = wmax * (Psk_s - Pv_kPa) / (Re_cl + (1 / (he_cof * fcl)))
    Emax_wettedness = Emax_wettedness_AD * ad
    return Emax_wettedness


def Emax_sweat_rate(srmax: float, Lh_vap: float, density: float, r: float) -> float:
    """Estimate maximum evaporative heat loss given maximum sweat rate.

    This function estimates the evaporative heat loss after from the maximum volume
    of sweat that people can release based on their maximum hourly sweat rate (SRmax)
    and accounting sweat efficiency. (r)

    NOTE: 3.6 is the conversion factor to account the time from hours to seconds and the volume of sweat
    to mass, assuming that sweat density is similar to water. This metric implies a constant sweat rate
    and a complete water replenishment.

    Parameters
    ----------
    srmax : float
        Maximum sweat rate [L·h⁻¹].
    Lh_vap : float
        Latent heat of vaporisation of sweat [J·g⁻¹].
    density : float
        Sweat density [dimensionless].
    r : float
        Sweating efficiency [dimensionless].

    Returns
    -------
    float
        Maximum evaporative heat loss constrained by sweat rate [W].
    """
    Emax = ((srmax * Lh_vap * density) / 3.6) * r
    return Emax


# =============================================================================
# Body capacity to sweat
# =============================================================================

def wreq_HSI_skin_wettedness(Ereq: float, Emax_env: float) -> float:
    """Estimate required skin wettedness for heat balance.

    Parameters
    ----------
    Ereq : float
        Required evaporative heat loss at skin to attain heat balance [W].
    Emax_env : float
        Maximum environmental evaporative heat loss constrained by clothing [W].

    Returns
    -------
    float
        Required skin wettedness [dimensionless].
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        wreq = np.divide(
            Ereq,
            Emax_env,
            out=np.full_like(Ereq, np.nan, dtype=float),
            where=Emax_env != 0,
        )
    return wreq


def Sweating_efficiency_r(wreq: float) -> float:
    """Estimate sweating efficiency from required skin wettedness.

    Parameters
    ----------
    wreq : float
        Required skin wettedness [dimensionless].

    Returns
    -------
    float
        Sweating efficiency [dimensionless].
    """

    r = np.where(wreq < 1, 1 - ((wreq**2) / 2), 0.5)
    r = np.where(r > 1, 1, r)
    return r


def SRreq(Ereq: float, r: float, Lh_vap: float) -> float:
    """Estimate required sweat rate for heat balance.

        In this equation 3.6 is the conversion factor to account the time from hours
        to seconds and the volume of sweat to mass, assuming that sweat density like
        water density. (See Equation 21 in Cramer and Jay, 2019) _[CramerJay2019].

        Note that for shorter exercise durations this method will overestimate whole body sweat rate,
        as non-steady-state sweat rates during the earlier stages of  exercise are lower.

    Parameters
    ----------
    Ereq : float
        Required evaporative heat loss [W].
    r : float
        Sweating efficiency [dimensionless].
    Lh_vap : float
        Latent heat of vaporisation of sweat [J·g⁻¹].

    Returns
    -------
    float
        Required sweat rate [L·h⁻¹].
    """
    SRreq = ((Ereq / r) / Lh_vap) * 3.6
    return SRreq


# =============================================================================
# Survivability and livability core functions
# =============================================================================


def Ssurvive_from_Exposure_time(Exp_time: float) -> float:
    """Estimate the critical heat storage rate for the selected exposure time.

    This function estimates the critical rate of heat storage (Ssurvive) before inevitable
    heat stroke death during rest for exposure times of 6 and 3 hours, assuming a linear increase 
    of 6°C (starting temperature of 37 °C) and a human body-specific heat capacity of
    C_p= 2.98 kJ/(kg·°C). (See Xu et al., 2022) _[Xu2023].

    Parameters
    ----------
    Exp_time : float
        Exposure time [h]. Valid values are 3 or 6.

    Returns
    -------
    float
        Critical heat storage rate [W·kg⁻¹].
    """
    valid = {3, 6}
    if Exp_time not in valid:
        message = f"results: status must be one of {valid!r}."
        raise ValueError(message)
    # Estimation of constant power along exposure time
    deltaQ = 2.98 * 6 # C_p·dT (change of temperature of 6 degrees
    Ssurvive = (deltaQ * 1000) / (
        Exp_time * 3600
    )  # 1000 converts from KJ to J, and 3600 from hours to seconds

    return Ssurvive


def Survivability(
    Exp_time: float,
    Ereq: float,
    Emax_wettedness: float,
    Emax_sweat: float,
    SRreq: float,
    SRmax_abs: float,
    mass: float,
) -> tuple:
    """Assess survivability for a given exposure time.

    This function assesses human survivability under resting conditions by determining whether a person
    can avoid a lethal core temperature rise during 3-hour or 6-hour exposures to a constant thermal
    environment. The critical rate of heat storage (Ssurvive) associated with each exposure duration is
    estimated by the Ssurvive_from_Exposure_time() function within this module.

    This assessment recognizes that a person may survive despite experiencing uncompensable heat stress.
    In such cases, heat storage may be positive and body core temperature may continue to rise, provided
    it does not exceed the assumed lethal threshold of 43°C within the specified exposure duration.

    NOTE: See Vanos et al. (2023) _[Vanos2023] for the complete environmental and physiological assumptions
    underlying the model.

    In addition to determining survivability as a Boolean outcome, the algorithm assigns a categorical
    flag describing the physiological mechanism that limits survivability (see Supplemental Material,
    Figure S1: Model workflows for survivability and livability in Vanos et al., 2023 _[Vanos2023]).

    The survivability categories are defined as follows:

    1. Survive while remaining within sweating limits.
    2. Survive despite exceeding sweating limits.
    3. Not survive because the environment restricts heat loss too much (in high humidity).
    4. Not survive because the required sweat rate is not possible (in low humidity).
    5. Not survive due to both critical environmental heat loss restrictions (3rd argument) and a
    required sweat rate that is not possible (4th argument).

    Parameters
    ----------
    Exp_time : float
        Exposure time [h].
    Ereq : float
        Required evaporative heat loss [W].
    Emax_wettedness : float
        Maximum evaporative heat loss constrained by clothing and maximum skin wettedness [W].
    Emax_sweat : float
        Maximum evaporative heat loss allowable by maximum sweat rate [W].
    SRreq : float
        Required sweat rate [L·h⁻¹].
    SRmax_abs : float
        Maximum sweat rate (non surface-area normalized) [L·h⁻¹].
    mass : float
        Body mass [kg].

    Returns
    -------
    tuple
        Boolean survivability flag and survivability class flag.
    """
    valid = {3, 6}
    if Exp_time not in valid:
        message = f"results: status must be one of {valid!r}."
        raise ValueError(message)

    Ssurvive = Ssurvive_from_Exposure_time(Exp_time)

    # Boolean criteria
    condition1 = (Ereq - Emax_wettedness) <= (Ssurvive * mass)
    condition21 = SRreq <= SRmax_abs
    condition22 = (Ereq - Emax_sweat) <= (Ssurvive * mass)

    # Survivability decision
    survivability = np.where(
        condition1,
        np.where(condition21, True, condition22),
        False,
    )

    # Survivability class flag
    flag_survivability = np.where(
        ~condition1,
        np.where(~condition22, 5, 3),
        np.where(
            condition21,
            1,
            np.where(condition22, 2, 4),
        ),
    )

    if np.ndim(survivability) == 0:
        survivability = survivability.item()

    if np.ndim(flag_survivability) == 0:
        flag_survivability = flag_survivability.item()

    return survivability, flag_survivability


def livability_Mmax(
    Ereq: float,
    Emax_wettedness: float,
    Emax_sweat: float,
    Dry_Heat_Loss: float,
    Cres: float,
    Eres: float,
    mass: float,
) -> float:
    """Estimate livability to a given environment.

    Livability is the maximum metabolic rate (Mmax) that can be generated while S≤0,
    or sustained compensable heat stress. The Mmax value indicates the
    sustained activity levels (intensity but not duration) possible without unchecked
    rises in Tcore (i.e., uncompensable heat stress) within a given steady-state
    thermal environment.

    NOTE I: Mmax is capped at 10 METs to prevent unrealistically high estimates under cooler conditions and
    removing the previous recommendation to restrict livability analyses to air temperatures above 25°C.
    This change was already applied in HEAT-Lim V2.

    NOTE II: For V3, we change the equation for Mmax from (M_max = Emax_lim - Ereq + M_ref) to
    (M_max = Emax_lim + Hdry + Cres + Eres) since future developments will solve M_max iteratively
    (instead of always calculating Cres and Eres at 1.5 MET).

    Parameters
    ----------
    Ereq : float or array-like of float
        Required evaporative heat loss at skin for heat balance at 1.5 METs[W].
    Emax_wet : float or list of floats
        Maximum environmental rate of evaporative heat loss at skin constrained by clothing and maximum skin wettedness [W]
    Emax_sweat : float or list of floats
        Maximum environmental rate of evaporative heat loss at skin allowable from maximum sweat rate and sweating efficiency[W]
    Dry_Heat_Loss : float
        Rate of heat exchange, loss (+) or gain (-), at skin via convection and radiation [W]
    Cres : float or list of floats
        Rate of heat loss in respiration through convection at 1.5 METs[W]
    Eres : float or list of floats
        Rate of heat loss in respiration through evaporation at 1.5 METs[W]
    mass : float
        Body mass [kg].

    Returns
    -------
    tuple

    float
        Maximum safe internal heat production in [Wats],
        that a person can generate without a sustained positive rate of heat storage
        in the prevailing environment.
        This estimate is not capped at 10 METs, then this value at the moment can be really high upon cold conditions.
    float
        Capped maximum metabolic rate [MET], translated into relevant physical activity metric with reference to young adults compendium

    """
    Emax_lim = np.min([Emax_wettedness, Emax_sweat], axis=0)
    compensability = np.where(Ereq <= Emax_lim, True, False)
    Mmax = Emax_lim + Dry_Heat_Loss + Cres + Eres

    Mmax_W = np.where(
        compensability, Mmax, np.nan
    )  # This set the minimum value at rest-sedentary as 1.5 METs
    Mmax_MET = MetabolicRate_W_to_MET_mass(Mmax_W, mass)  # Convert to METs
    Mmax_capped = np.where(
        Mmax_MET > 10, 10, Mmax_MET
    )  # if Mmax is greather than 10 METs
    return Mmax_W, Mmax_capped


def non_livable(Mmax: float) -> bool:
    """Determine whether an environment is un-livable because is non-compensable at 1.5 METs.

    When Mmax is nan mean heat stress is non-compensable for sedentary-to-light activities and was set as a non-value.
    In such situation, a person can survive but is not able to live (no activity is possible without storage heat internally).

    This situation is dangerous if sustained over time and that is why a third state:
    "un-livable" is created to account for those exposures in which a person could survive under
    uncompensable heat stress but for limited time.

    An upper limit for this condition can be set with the survivability assesment (for future developments)."""

    non_livable = np.isnan(Mmax)
    return non_livable


# =============================================================================
# Full HEAT-Lim process
# =============================================================================


def heat_survivability(
    tdb: float | np.ndarray,
    tr: float | np.ndarray,
    rh: float | np.ndarray,
    vr: float | np.ndarray,
    profile: _HeatLimProfiles,
) -> HEATLimSurvivability:
    """Assess human survivability to heat stroke death under constant environmental conditions.

    ASU-USYD HEAT-Lim applies partitional calorimetry principles to estimate human-environment heat
    exchange and assess survivability over 3-hour and 6-hour constant exposures, as well as the maximum
    sustainable metabolic rate (Mmax) under the same conditions.

    The model is intended for steady-state analyses in which thermoregulatory responses have reached
    their physiological limits, including maximum skin temperature, maximal sweat rate, and maximum skin
    wettedness.

    The model builds on the physiological survivability and liveability framework described by Vanos
    et al. (2023) _[Vanos2023]. This implementation corresponds to HEAT-Lim V3, which includes subsequent
    scientific and computational updates documented in the HEAT-Lim repository.

    References
    ----------
    Vanos, J. K., Guzman-Echavarria, G., Baldwin, J. W., Bongers, C. C. W. G., Ebi, K. L., & Jay, O.
    (2023). A physiological approach for assessing human survivability and liveability to heat in a
    changing climate. Nature Communications, 14, 7653. https://doi.org/10.1038/s41467-023-43121-5

    HEAT-Lim V3 source code: <GitHub repository URL: https://github.com/Heat-Futures-Laboratory/HEAT-Lim>

    Further information on the scientific formulation, model assumptions, personal profile parameters,
    and version history is available in the `official HEAT-Lim repository
    <https://github.com/Heat-Futures-Laboratory/HEAT-Lim>`_.

    Parameters
    ----------
    tdb : float or array-like
        Dry-bulb air temperature in degrees Celsius (°C).
    tr : float or array-like
        Mean radiant temperature in degrees Celsius (°C).
    rh : float or array-like
        Relative humidity in percent (%). Values must be in the interval [0, 100].
    vr : float or array-like
        Relative air speed in metres per second (m/s). For this model,
        non-relative air speed may also be used. Values must be in the
        interval [0.1, 15].
    profile : _HeatLimProfiles
        HEAT-Lim personal profile. Use one of the predefined profiles from
        :class:`pythermalcomfort.models.heat_lim.Profiles` or create a custom
        ``_HeatLimProfiles`` instance.

        The survivability assessment uses ``mass``, ``height``, ``wmax``,
        and ``srmax`` from the selected profile. Clothing and posture
        parameters are overridden by the fixed survivability assumptions
        described in the Notes section.

    Returns
    -------
    HEATLimSurvivability
        Dataclass containing 3-hour and 6-hour survivability outcomes
        and their corresponding survivability mechanism flags.

        Survivability outcomes are expressed as 1.0 (survivable)
        or 0.0 (non-survivable).

    Raises
    ------
    TypeError
        If ``profile`` is not a ``_HeatLimProfiles`` instance.
    ValueError
        If environmental inputs contain NaN or infinity, dry-bulb air
        temperature or mean radiant temperature is outside [-200, 200],
        relative humidity is outside [0, 100], air speed is outside
        [0.1, 15], or environmental inputs are not broadcastable
        to a common shape.

    Notes
    -----
    To maintain consistency with the Sherwood and Huber 35 °C wet-bulb
    survivability rationale, this assessment represents a nude person in a
    seated posture. Therefore, ``heat_survivability()`` uses fixed values of
    ``Icl = 0 clo``, ``Re_cl = 0 m²·kPa·W⁻¹``, and ``f_eff = 0.70``.

    These fixed assumptions override ``Icl``, ``Re_cl``, and ``f_eff`` stored
    in the supplied personal profile. The profile-specific morphology and
    physiological capacity parameters are retained.

    The assessment assumes a metabolic rate of 1.5 METs.

    These assumptions apply only to the survivability assessment and are not
    automatically applied to the independent livability assessment.

    The environmental temperature validation thresholds are intended to
    reject erroneous inputs, such as dataset sentinel values, and do not
    represent scientifically established model applicability limits.

    Examples
    --------
    Scalar input:

    .. code-block:: python

        from pythermalcomfort.models import heat_survivability
        from pythermalcomfort.models.heat_lim import Profiles

        results = heat_survivability(
            tdb=38,
            tr=45,
            rh=20,
            vr=0.8,
            profile=Profiles.YOUNG_ADULT,
        )

        print(results.survive3H)
        print(results.flag_survivability_3H)
        print(results.survive6H)
        print(results.flag_survivability_6H)

    Array input:

    .. code-block:: python

        import numpy as np
        from pythermalcomfort.models import heat_survivability
        from pythermalcomfort.models.heat_lim import Profiles

        temperature = np.arange(25, 60, 0.1)
        humidity = np.arange(0.5, 100.5, 0.5)
        tdb, rh = np.meshgrid(temperature, humidity)
        vr = np.ones(tdb.shape)
        tr = tdb.copy()

        results = heat_survivability(
            tdb=tdb,
            tr=tr,
            rh=rh,
            vr=vr,
            profile=Profiles.YOUNG_ADULT,
        )

        print(results.survive3H.shape)
        print(results.survive3H[0, 0])
        print(results.flag_survivability_3H[0, 0])
        print(results.survive6H.shape)
        print(results.survive6H[0, 0])
        print(results.flag_survivability_6H[0, 0])

    """
    HeatLimInputs(
        tdb=tdb,
        tr=tr,
        rh=rh,
        vr=vr,
        profile=profile,
    )

    tdb = np.asarray(tdb, dtype=float)
    tr = np.asarray(tr, dtype=float)
    rh = np.asarray(rh, dtype=float)
    vr = np.asarray(vr, dtype=float)

    tdb, tr, rh, vr = np.broadcast_arrays(tdb, tr, rh, vr)

    # ---------------------------------------------------------------------------
    #   Setting personal profile, clothing and activity / utility constants
    # ---------------------------------------------------------------------------

    mass = profile.mass  # [kg] Body mass
    ad = AD_from_mass_height(profile.mass, profile.height)  # [m²] Body surface area
    wmax = profile.wmax  # [dimensionless] Maximum skin wettedness
    srmax_rel = profile.srmax  # [l·h⁻¹.m⁻²] Maximum sweat rate relative to surface area
    srmax_abs = srmax_rel * ad  # [l·h⁻¹] Maximum sweat rate
    tsk_max = 36  # [°C] Maximum skin temperature (Informed by Fisher et al. (2025)).
    Emm_sk = 0.98  # [dimensionless] Emissivity of human skin

    # Fixed survivability assumptions: nude and sitting
    f_eff = 0.70  # [dimensionless] Effective radiative area factor (Relative to corporal posture)
    Icl = 0.0  # [clo] Clothing insulation
    Re_cl = 0.0  # [m²·kPa·W⁻¹] Evaporative clothing resistance

    # Estimations
    Psa_kPa = Psa_kPa_from_TaC(tdb=tdb)  # [kPa] Saturated vapour pressure.
    Pv_kPa = Pv_kPa_from_Psa_rh(
        Psa_kPa=Psa_kPa, rh=rh
    )  # [kPa] Ambient vapour pressure.

    # =============================================================================
    #  Metabolic Heat Flux (Hprod = M-W)
    # =============================================================================
    M_ref_W = MET_to_MetabolicRate_W_mass(
        MET=1.5, mass=mass
    )  # [W] Reference metabolic power assuming 1.5 METs (~1.8 W·kg⁻¹).
    W = 0  # no work done.
    # =============================================================================
    # Dry Heat Loss from the Skin (C+R)
    # =============================================================================
    hc_cof = hc_cof_from_Av(vr)  # [W·m⁻²·K⁻¹] Convective heat transfer coefficient.
    hr_cof = hr_cof_from_radiant_features(
        tr=tr, tsk=tsk_max, Emm_sk=Emm_sk, f_eff=f_eff
    )  # [W·m⁻²·K⁻¹] Linear radiative heat transfer coefficient.
    h_cof = h_cof_from_hc_hr(
        hc_cof, hr_cof
    )  # [W·m⁻²·K⁻¹] Combined heat transfer coefficient.
    t_o = to_from_hr_tr_hc_ta(
        hr_cof=hr_cof, tr=tr, hc_cof=hc_cof, tdb=tdb
    )  # [°C] Operative temperature.
    Dry_Heat_Loss = Dry_Heat_Loss_c_plus_r(
        tsk=tsk_max, t_o=t_o, Icl=Icl, h_cof=h_cof, ad=ad
    )  # [W] Dry heat loss by convection and radiation.
    # =============================================================================
    #  Heat Loss from Respiration (Cres+Eres)
    # =============================================================================
    Cres = Cres_from_M_Ta(
        M=M_ref_W, tdb=tdb, ad=ad
    )  # [W] Respiratory convective heat loss.
    Eres = Eres_from_M_Pv(
        M=M_ref_W, Pv_kPa=Pv_kPa, ad=ad
    )  # [W] Respiratory evaporative heat loss.
    # =============================================================================
    # Estimation of Evaporation required and environmental possible
    # =============================================================================
    #  evaporation required for heat balance per unit area.
    Ereq_aux = Ereq(
        M=M_ref_W, W=W, Dry_Heat_Loss=Dry_Heat_Loss, Cres=Cres, Eres=Eres
    )  # [W] Required evaporative heat loss for survivability.
    # =============================================================================
    # Estimation  Byophisical (Env + clothing) and accouting wettedness(wettedness)
    # maximum evaporative heat loss
    # =============================================================================
    Psk_s = Psa_kPa_from_TaC(
        tdb=tsk_max
    )  # [kPa] Saturated vapour pressure at the skin. Assumption of saturated water rh=100% at skin surface.
    he_cof_aux = he_cof(
        hc_cof=hc_cof
    )  # [W·m⁻²·kPa⁻¹] Evaporative heat transfer coefficient.
    # Byophisical Emax (Env + clothing)
    Emax_env_aux = Emax_env(
        Psk_s=Psk_s, Pv_kPa=Pv_kPa, Re_cl=Re_cl, he_cof=he_cof_aux, Icl=Icl, ad=ad
    )  # [W] Maximum evaporative heat loss constrained by clothing.
    Emax_env_aux = np.maximum(Emax_env_aux, 0)  # Most conditions are non-negative

    # Physiological Emax (Env + clothing + wettedness)
    Emax_wettedness_aux = Emax_wettedness(
        wmax=wmax,
        Psk_s=Psk_s,
        Pv_kPa=Pv_kPa,
        Re_cl=Re_cl,
        he_cof=he_cof_aux,
        Icl=Icl,
        ad=ad,
    )  # [W] Maximum evaporative heat loss constrained by wettedness.
    Emax_wettedness_aux = np.maximum(
        Emax_wettedness_aux, 0
    )  # Most conditions are non-negative
    # =============================================================================
    # Estimation of Sweat requirements and Emax constrained to the possible sweat rate
    # =============================================================================
    # Skin wettedness and sweating efficiency
    wreq_surv = wreq_HSI_skin_wettedness(
        Ereq=Ereq_aux, Emax_env=Emax_env_aux
    )  # [dimensionless] Required skin wettedness.
    r = Sweating_efficiency_r(wreq_surv)  # [dimensionless] Sweating efficiency.
    SRreq_aux = SRreq(
        Ereq=Ereq_aux, r=r, Lh_vap=Lh_vap
    )  # [L·h⁻¹] Required sweat rate for heat balance.

    SRmax = np.ones(tdb.shape) * srmax_abs  # [L·h⁻¹] Maximum sweat rate from profile.
    Emax_sweat_aux = Emax_sweat_rate(
        srmax=SRmax, Lh_vap=Lh_vap, density=1, r=r
    )  # [W] Maximum evaporative heat loss constrained by maximum sweat rate.

    # =============================================================================
    # Survivability assessment
    # =============================================================================
    survivability_6H, flag_survivability_6H = Survivability(
        Exp_time=6,
        Ereq=Ereq_aux,
        Emax_wettedness=Emax_wettedness_aux,
        Emax_sweat=Emax_sweat_aux,
        SRreq=SRreq_aux,
        SRmax_abs=SRmax,
        mass=mass,
    )
    survivability_3H, flag_survivability_3H = Survivability(
        Exp_time=3,
        Ereq=Ereq_aux,
        Emax_wettedness=Emax_wettedness_aux,
        Emax_sweat=Emax_sweat_aux,
        SRreq=SRreq_aux,
        SRmax_abs=SRmax,
        mass=mass,
    )

    return HEATLimSurvivability(
        survive6H=_finalize_scalar_or_array(survivability_6H),
        survive3H=_finalize_scalar_or_array(survivability_3H),
        flag_survivability_6H=flag_survivability_6H,
        flag_survivability_3H=flag_survivability_3H,
    )


def heat_livability(
    tdb: float | np.ndarray,
    tr: float | np.ndarray,
    rh: float | np.ndarray,
    vr: float | np.ndarray,
    profile: _HeatLimProfiles,
) -> HEATLimLivability:
    """Assess human livability to heat under constant environmental conditions.

    ASU-USYD HEAT-Lim applies partitional calorimetry principles to estimate human-environment heat
    exchange and assess survivability over 3-hour and 6-hour constant exposures, as well as the maximum
    sustainable metabolic rate (Mmax) under the same conditions.

    The model is intended for steady-state analyses in which thermoregulatory responses have reached their
    physiological limits, including maximum skin temperature, maximal sweat rate, and maximum skin
    wettedness.

    The model builds on the physiological survivability and liveability framework described by Vanos et
    al. (2023) _[Vanos2023]. This implementation corresponds to HEAT-Lim V3, which includes subsequent
    scientific and computational updates documented in the HEAT-Lim repository.

    Further information on the scientific formulation, model assumptions, personal profile parameters,
    and version history is available in the `official HEAT-Lim repository
    <https://github.com/Heat-Futures-Laboratory/HEAT-Lim>`_.

    Parameters
    ----------
    tdb : float or array-like
        Dry-bulb air temperature in degrees Celsius (°C).
    tr : float or array-like
        Mean radiant temperature in degrees Celsius (°C).
    rh : float or array-like
        Relative humidity in percent (%). Values must be in the interval [0, 100].
    vr : float or array-like
        Relative air speed in metres per second (m/s). For this model,
        non-relative air speed may also be used. Values must be in the
        interval [0.1, 15].
    profile : _HeatLimProfiles
        HEAT-Lim personal profile. Use one of the predefined profiles from
        :class:`pythermalcomfort.models.heat_lim.Profiles` or create a custom
        ``_HeatLimProfiles`` instance.

        Unlike the survivability assessment, the livability assessment uses
        all parameters from the supplied personal profile, including clothing
        and posture.

    Returns
    -------
    HEATLimLivability
        Dataclass containing uncompensable heat stress status at 1.5 metabolic equivalents (MET)
        (``UHS_1p5MET``) and maximum sustainable metabolic rate in watts
        (``Mmax_W``) and translated into MET (``Mmax``).

    Raises
    ------
    TypeError
        If ``profile`` is not a ``_HeatLimProfiles`` instance.
    ValueError
        If environmental inputs contain NaN or infinity, dry-bulb air
        temperature or mean radiant temperature is outside [-200, 200],
        relative humidity is outside [0, 100], air speed is outside
        [0.1, 15], or environmental inputs are not broadcastable
        to a common shape.

    Notes
    -----
    When heat balance is compensable at 1.5 METs, HEAT-Lim returns
    ``Mmax_W`` as the maximum sustainable metabolic rate in watts
    and converts it to ``Mmax`` in METs using the standardized adult
    resting metabolic rate reference.

    The reported MET value is capped at 10 METs, whereas ``Mmax_W``
    remains uncapped.

    When heat balance cannot be maintained at 1.5 METs, both values
    are undefined (NaN) and ``UHS_1p5MET`` is 1.0, indicating
    uncompensable heat stress. Otherwise, ``UHS_1p5MET`` is 0.0.

    The livability assessment is independent of the survivability assessment.
    Livability outcomes are not constrained by survivability thresholds.

    The environmental temperature validation thresholds are intended to
    reject erroneous inputs, such as dataset sentinel values, and do not
    represent scientifically established model applicability limits.

    Examples
    --------
    Scalar input:

    .. code-block:: python

        from pythermalcomfort.models import heat_livability
        from pythermalcomfort.models.heat_lim import Profiles

        results = heat_livability(
            tdb=38,
            tr=45,
            rh=20,
            vr=0.8,
            profile=Profiles.YOUNG_ADULT,
        )

        print(f"UHS_1p5MET: {results.UHS_1p5MET}")
        print(f"Mmax: {results.Mmax:.2f} METs")
        print(f"Mmax_W: {results.Mmax_W:.2f} W")

    Array input:

    .. code-block:: python

        import numpy as np
        from pythermalcomfort.models import heat_livability
        from pythermalcomfort.models.heat_lim import Profiles

        temperature = np.arange(25, 60, 0.1)
        humidity = np.arange(0.5, 100.5, 0.5)
        tdb, rh = np.meshgrid(temperature, humidity)
        vr = np.ones(tdb.shape)
        tr = tdb.copy()

        results = heat_livability(
            tdb=tdb,
            tr=tr,
            rh=rh,
            vr=vr,
            profile=Profiles.YOUNG_ADULT,
        )

        print(results.Mmax.shape)
        print(results.Mmax[0, 0])
        print(results.Mmax_W[0, 0])

    """

    HeatLimInputs(
        tdb=tdb,
        tr=tr,
        rh=rh,
        vr=vr,
        profile=profile,
    )

    tdb = np.asarray(tdb, dtype=float)
    tr = np.asarray(tr, dtype=float)
    rh = np.asarray(rh, dtype=float)
    vr = np.asarray(vr, dtype=float)

    tdb, tr, rh, vr = np.broadcast_arrays(tdb, tr, rh, vr)

    # ---------------------------------------------------------------------------
    #   Setting personal profile, clothing and activity / utility constants
    # ---------------------------------------------------------------------------

    mass = profile.mass  # [kg] Body mass
    ad = AD_from_mass_height(profile.mass, profile.height)  # [m²] Body surface area
    wmax = profile.wmax  # [dimensionless] Maximum skin wettedness
    srmax_rel = profile.srmax  # [l·h⁻¹.m⁻²] Maximum sweat rate relative to surface area
    srmax_abs = srmax_rel * ad  # [l·h⁻¹] Maximum sweat rate
    f_eff = (
        profile.f_eff
    )  # [dimensionless] Effective radiative area factor (Relative to corporal posture)
    Icl = profile.Icl  # [clo] Clothing insulation
    Re_cl = profile.Re_cl  # [m²·kPa·W⁻¹] Evaporative clothing resistance
    tsk_max = 36  # [°C] Maximum skin temperature (Informed by Fisher et al. (2025)).
    Emm_sk = 0.98  # [dimensionless] Emissivity of human skin

    # Estimations
    Psa_kPa = Psa_kPa_from_TaC(tdb=tdb)  # [kPa] Saturated vapour pressure.
    Pv_kPa = Pv_kPa_from_Psa_rh(
        Psa_kPa=Psa_kPa, rh=rh
    )  # [kPa] Ambient vapour pressure.

    # =============================================================================
    #  Metabolic Heat Flux (Hprod = M-W)
    # =============================================================================
    M_ref_W = MET_to_MetabolicRate_W_mass(
        MET=1.5, mass=mass
    )  # [W] Reference metabolic power assuming 1.5 METs (~1.8 W·kg⁻¹).
    W = 0  # no work done.
    # =============================================================================
    # Dry Heat Loss from the Skin (C+R)
    # =============================================================================
    hc_cof = hc_cof_from_Av(vr)  # [W·m⁻²·K⁻¹] Convective heat transfer coefficient.
    hr_cof = hr_cof_from_radiant_features(
        tr=tr, tsk=tsk_max, Emm_sk=Emm_sk, f_eff=f_eff
    )  # [W·m⁻²·K⁻¹] Linear radiative heat transfer coefficient.
    h_cof = h_cof_from_hc_hr(
        hc_cof, hr_cof
    )  # [W·m⁻²·K⁻¹] Combined heat transfer coefficient.
    t_o = to_from_hr_tr_hc_ta(
        hr_cof=hr_cof, tr=tr, hc_cof=hc_cof, tdb=tdb
    )  # [°C] Operative temperature.
    Dry_Heat_Loss = Dry_Heat_Loss_c_plus_r(
        tsk=tsk_max, t_o=t_o, Icl=Icl, h_cof=h_cof, ad=ad
    )  # [W] Dry heat loss by convection and radiation.
    # =============================================================================
    #  Heat Loss from Respiration (Cres+Eres)
    # =============================================================================
    Cres = Cres_from_M_Ta(
        M=M_ref_W, tdb=tdb, ad=ad
    )  # [W] Respiratory convective heat loss.
    Eres = Eres_from_M_Pv(
        M=M_ref_W, Pv_kPa=Pv_kPa, ad=ad
    )  # [W] Respiratory evaporative heat loss.
    # =============================================================================
    # Estimation of Evaporation required and environmental possible
    # =============================================================================
    #  evaporation required for heat balance per unit area.
    Ereq_aux = Ereq(
        M=M_ref_W, W=W, Dry_Heat_Loss=Dry_Heat_Loss, Cres=Cres, Eres=Eres
    )  # [W] Required evaporative heat loss for survivability.
    # =============================================================================
    # Estimation  Byophisical (Env + clothing) and accouting wettedness(wettedness)
    # maximum evaporative heat loss
    # =============================================================================
    Psk_s = Psa_kPa_from_TaC(
        tdb=tsk_max
    )  # [kPa] Saturated vapour pressure at the skin. Assumption of saturated water rh=100% at skin surface.
    he_cof_aux = he_cof(
        hc_cof=hc_cof
    )  # [W·m⁻²·kPa⁻¹] Evaporative heat transfer coefficient.
    # Byophisical Emax (Env + clothing)
    Emax_env_aux = Emax_env(
        Psk_s=Psk_s, Pv_kPa=Pv_kPa, Re_cl=Re_cl, he_cof=he_cof_aux, Icl=Icl, ad=ad
    )  # [W] Maximum evaporative heat loss constrained by clothing.
    Emax_env_aux = np.maximum(Emax_env_aux, 0)  # Most conditions are non-negative

    # Physiological Emax (Env + clothing + wettedness)
    Emax_wettedness_aux = Emax_wettedness(
        wmax=wmax,
        Psk_s=Psk_s,
        Pv_kPa=Pv_kPa,
        Re_cl=Re_cl,
        he_cof=he_cof_aux,
        Icl=Icl,
        ad=ad,
    )  # [W] Maximum evaporative heat loss constrained by wettedness.
    Emax_wettedness_aux = np.maximum(
        Emax_wettedness_aux, 0
    )  # Most conditions are non-negative
    # =============================================================================
    # Estimation of Sweat requirements and Emax constrained to the possible sweat rate
    # =============================================================================
    # Skin wettedness and sweating efficiency
    wreq_surv = wreq_HSI_skin_wettedness(
        Ereq=Ereq_aux, Emax_env=Emax_env_aux
    )  # [dimensionless] Required skin wettedness.
    r = Sweating_efficiency_r(wreq_surv)  # [dimensionless] Sweating efficiency.
    # SRreq_aux = SRreq(Ereq_aux, r, Lh_vap)  # [L·h⁻¹] Required sweat rate for heat balance. (commented bc is not output of this implementation)
    SRmax = np.ones(tdb.shape) * srmax_abs  # [L·h⁻¹] Maximum sweat rate from profile.
    Emax_sweat_aux = Emax_sweat_rate(
        srmax=SRmax, Lh_vap=Lh_vap, density=1, r=r
    )  # [W] Maximum evaporative heat loss constrained by maximum sweat rate.

    # =============================================================================
    # Livability assessment
    # =============================================================================
    Mmax_W, Mmax_MET = livability_Mmax(
        Ereq=Ereq_aux,
        Emax_wettedness=Emax_wettedness_aux,
        Emax_sweat=Emax_sweat_aux,
        Dry_Heat_Loss=Dry_Heat_Loss,
        Cres=Cres,
        Eres=Eres,
        mass=mass,
    )

    # =============================================================================
    # Identification of non-livable exposures
    # =============================================================================
    UHS_1p5MET = non_livable(Mmax_MET)

    return HEATLimLivability(
        UHS_1p5MET=np.asarray(UHS_1p5MET, dtype=float),
        Mmax=Mmax_MET,
        Mmax_W=Mmax_W,
    )
