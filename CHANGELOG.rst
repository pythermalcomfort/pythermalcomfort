Changelog
=========

Unreleased
----------

* **Breaking:** ``solar_gain`` now has ``limit_inputs``, ``True`` by default as in the
  other models.
  Inputs outside the ranges of Table C-2 of ASHRAE 55 return NaN with a warning:
  ``sol_radiation_dir`` 200 to 1000 W/m², ``asw`` 0.2 to 0.9, and
  ``sol_transmittance``, ``f_svv`` and ``f_bes`` 0 to 1. This includes
  ``sol_radiation_dir=0`` (no direct sun), which used to return 0. Pass
  ``limit_inputs=False`` for the previous results
  (`#476 <https://github.com/pythermalcomfort/pythermalcomfort/issues/476>`_).

* ``AdaptiveEN``, the result of ``adaptive_en``, is now a frozen dataclass like every
  other result class, so assigning to one of its fields raises
  ``dataclasses.FrozenInstanceError``. Code that changed a field of the result in
  place must now build a new value instead, for example with
  ``dataclasses.replace``. ``repr()`` of the result now shows the same aligned
  table as ``print()``, as it does for the other results. The examples in the
  ``adaptive_en``, ``adaptive_ashrae`` and ``ankle_draft`` docstrings showed a
  ``print()`` output these functions never give, and now show the real output. The
  ``adaptive_ashrae`` example also gave its running mean temperature limit as only
  "higher than 10 °C", and now gives the range the code checks, 10 °C to 33.5 °C.
  Thanks to `lucas-santos-f <https://github.com/lucas-santos-f>`_, who first
  proposed this fix in
  `#538 <https://github.com/pythermalcomfort/pythermalcomfort/pull/538>`_
  (`#533 <https://github.com/pythermalcomfort/pythermalcomfort/issues/533>`_).

4.9.1 (2026-12-16)
------------------

* With the default ``limit_inputs=True``, ``ankle_draft`` and ``vertical_tmp_grad_ppd``
  now return NaN when the average air speed is above 0.1 m/s (20 fpm), instead of
  when ``vr`` is above 0.2 m/s (40 fpm), and ``ankle_draft`` raises ``ValueError``
  when every value is above it. With ``limit_inputs=False`` they skip this check.
  ASHRAE 55-2023 applies the ankle draft and vertical gradient limits only in still
  air, because above an average air speed of 0.1 m/s it uses the elevated air speed
  method (Sections 5.3.5.3 and 5.3.5.4, exceptions, and Normative Appendix D1).
  0.2 m/s was the 2020 threshold. The functions take the relative air speed ``vr``,
  so they compare ``vr``, rounded to 3 decimals as ``v_relative`` rounds, with
  ``v_relative(v=0.1, met=met)``. At 1.2 met they accept ``vr`` up to 0.16 m/s.
  ``ankle_draft`` also returned a value for a ``vr`` above the limit when another
  element of the same array was within it, and now returns NaN for that element. The
  warning for such values now names ``vr`` instead of the internal name ``v_limited``
  (`#588 <https://github.com/pythermalcomfort/pythermalcomfort/issues/588>`_).

* Docstring fixes found while reviewing the release. ``phs`` now gives its metabolic
  rate limits in W/m2 with correctly rounded met values (for example 0.96, not 0.97,
  met for 56 W/m2), and says that passing ``t_re=None`` or ``t_cr_eq=None`` gives
  ``t_cr`` in both standards, while omitting them gives 36.8 °C in the 2023 standard.
  ``pmv_e`` now says it checks the ISO 7730 limits again after lowering ``met``, so
  a ``met`` within the limits can still give NaN
  (`#591 <https://github.com/pythermalcomfort/pythermalcomfort/pull/591>`_).

* Corrected docstrings and code comments: class names that do not exist, applicability
  limits written as open intervals although both bounds are included, examples whose
  shown outputs differ from what the calls return, and wrong units, defaults and
  wording. The limit notes of ``adaptive_ashrae``, ``pmv_ppd_ashrae``,
  ``ankle_draft`` and ``vertical_tmp_grad_ppd`` now say which edition and section of
  ASHRAE 55 each limit comes from. Most come from the 2023 edition, but the 1 met
  lower limit is from the 2020 edition.
  No code changed
  (`#528 <https://github.com/pythermalcomfort/pythermalcomfort/issues/528>`_,
  `#529 <https://github.com/pythermalcomfort/pythermalcomfort/issues/529>`_,
  `#530 <https://github.com/pythermalcomfort/pythermalcomfort/issues/530>`_,
  `#531 <https://github.com/pythermalcomfort/pythermalcomfort/issues/531>`_,
  `#532 <https://github.com/pythermalcomfort/pythermalcomfort/issues/532>`_).

4.9.0 (2026-12-15)
------------------

* ``set_tmp`` no longer returns NaN outside 10-40 °C for ``tdb`` and ``tr``, above
  2 m/s for ``v``, or outside 1-4 met and 0-1.5 clo. These ranges are the sensor
  measurement ranges of ASHRAE 55-2023 Table 7-1 and the scope of that standard, not
  limits of the SET model, and they made SET NaN outdoors in the sun. ``set_tmp`` now
  returns the same SET as ``two_nodes_gagge``. Its ``limit_inputs`` argument is
  deprecated, has no effect, and emits a ``DeprecationWarning`` when passed. It will
  be removed in version 4.11 or 5.0, whichever is released first
  (`#582 <https://github.com/pythermalcomfort/pythermalcomfort/issues/582>`_). The
  ``set_tmp`` and ``two_nodes_gagge`` docstrings now explain outdoor use
  (`#580 <https://github.com/pythermalcomfort/pythermalcomfort/issues/580>`_).

* Added a ``round_output`` argument to ``sports_heat_stress_risk``. It defaults to
  ``True``, which leaves results unchanged. With ``False`` the thresholds, the risk
  level and the temperature where the extreme level starts are not rounded
  (`#568 <https://github.com/pythermalcomfort/pythermalcomfort/issues/568>`_).

* Avoid division by zero in the PHS radiative heat transfer coefficient when
  clothing and radiant temperatures are equal. This also fixes threshold searches
  in ``sports_heat_stress_risk``
  (`#563 <https://github.com/pythermalcomfort/pythermalcomfort/issues/563>`_).

* Tests for ``at``, ``esi``, ``pmv_ppd_iso`` and ``vertical_tmp_grad_ppd`` now assert
  their comparisons. Before, six checks discarded the result and passed whatever the
  model returned. Corrected the expected values of ``test_at_q`` and
  ``test_esi_boundary_conditions``, which were wrong
  (`#527 <https://github.com/pythermalcomfort/pythermalcomfort/issues/527>`_).
* Added tests of ``use_fans_heatwaves`` with ``limit_inputs=False``, for scalar and
  array inputs inside and outside the applicability limits
  (`#526 <https://github.com/pythermalcomfort/pythermalcomfort/issues/526>`_).
* ``ridge_regression_predict_t_re_t_sk`` with scalar inputs and ``duration=1`` now
  returns ``t_re`` and ``t_sk`` of shape ``(1,)``, as documented. Before, they were
  0-d arrays
  (`#521 <https://github.com/pythermalcomfort/pythermalcomfort/issues/521>`_).
* ``clo_tout`` now returns NaN for a NaN ``tout``, and ``humidex`` returns a NaN
  ``discomfort`` where ``humidex`` is NaN. Before, a NaN input fell through to the
  last branch and gave a plausible result: ``clo_tout`` returned 0.46 and ``humidex``
  returned "Heat stroke probable"
  (`#522 <https://github.com/pythermalcomfort/pythermalcomfort/issues/522>`_).
* Added ``clo_individual_garment_groups``, which lists the keys of
  ``clo_individual_garments`` under the headings of the ASHRAE 55 garment table, in
  table order, with the chairs as a last group. Added the five rows the dictionary
  lacked: ``"Sweater vest (thin)"`` 0.13, ``"Sweater vest (thick)"`` 0.22,
  ``"Sandals/thongs"`` 0.02, ``"Net chair"`` 0.0 and ``"Wooden side arm chair"`` 0.0.
  Existing keys and values are unchanged
  (`#478 <https://github.com/pythermalcomfort/pythermalcomfort/issues/478>`_).
* ``phs`` now returns NaN for a point where any input is NaN or infinite, and for
  inputs whose temperature loops do not converge, such as ``weight=1e-300``. Inputs
  that fail the existing range checks, such as ``weight=np.inf``, still raise
  ``ValueError``. Before,
  the call never returned, and in an array call one such point stopped every point
  from returning
  (`#524 <https://github.com/pythermalcomfort/pythermalcomfort/issues/524>`_).
* ``sports_heat_stress_risk`` now returns NaN for every output, ``recommendation``
  included, at a point where ``tdb``, ``tr``, ``rh`` or ``vr`` is NaN.
  The other points of an array are still calculated. Before, a NaN ``tr``, ``rh`` or
  ``vr`` never returned, and a NaN ``tdb`` raised "Risk level could not be determined
  due to NaN thresholds". ``recommendation`` is now an object array rather than a
  string array, so it can hold NaN
  (`#524 <https://github.com/pythermalcomfort/pythermalcomfort/issues/524>`_).
* ``phs`` now raises ``ValueError`` when ``height``, ``i_mst`` or ``met`` is 0 or
  below, and with ``limit_inputs=False`` returns a value for ``clo=0``. Before, a
  negative ``met`` such as -1000 never returned, and the other inputs divided by zero
  inside the kernel and returned uninitialised memory, for example ``t_re=4.6e-310``
  (`#523 <https://github.com/pythermalcomfort/pythermalcomfort/issues/523>`_).

4.8.1 (2026-11-05)
------------------

* ``two_nodes_gagge``, and so ``set_tmp`` and ``use_fans_heatwaves``, now return NaN
  for a point where ``tdb``, ``tr``, ``v``, ``rh``, ``met`` or ``clo`` is NaN or
  infinite. Before, one such point raised ``StopIteration`` ("Max iterations
  exceeded") and no results were returned for any point.
* Corrected the ``scale_wind_speed_log`` docstring. Sharples and Baron-Hay (2023)
  recommend a zero-plane displacement of 0 for scaling 10 m wind to 2 m, and the
  0.5 m values in their Table 1 are a cap, not a displacement height for urban areas.
  Removed three roughness lengths (0.4, 0.6 and 1.6 m) that are not in the cited
  report, and noted that the profile does not describe wind inside a building or tree
  canopy.
* Fixed the UTCI panel of ``examples/manuscript-v4/example-1.py``: since 4.8.0 the
  legend has an extra "Out of model limits" entry, and its third row covered the panel
  title.

4.8.0 (2026-10-31)
------------------

* **Breaking:** every yes/no model output is now a float: 1.0 if the condition holds,
  0.0 if not, and NaN where the inputs are outside the model's applicability limits.
  Before, the same outputs were booleans in some models and in some settings, floats
  or object arrays in others, and the adaptive models returned ``False`` instead of
  NaN outside their limits. This affects ``acceptability_80`` and ``acceptability_90``
  of ``adaptive_ashrae``, the three ``acceptability_cat_*`` of ``adaptive_en``,
  ``acceptability`` of ``ankle_draft`` and ``vertical_tmp_grad_ppd``, ``compliance``
  of ``pmv_ppd_ashrae`` and the four ``heat_strain*`` outputs of
  ``use_fans_heatwaves``. Code that uses one of them as a boolean mask, for example
  ``df[result.acceptability_80]`` or ``np.select([result.acceptability_80], ...)``,
  should compare with 1 instead: ``result.acceptability_80 == 1``. That comparison
  also works with earlier versions
  (`#484 <https://github.com/pythermalcomfort/pythermalcomfort/issues/484>`_).
* Removed the ``temp_core_neutral`` keyword argument of ``two_nodes_gagge_sleep``. The
  model always derived core temperature from the Yan et al. (2022) time polynomial and
  ignored the value passed. Passing it now raises ``TypeError`` instead of being
  silently ignored
  (`#387 <https://github.com/pythermalcomfort/pythermalcomfort/issues/387>`_).
* ``solar_gain`` no longer rounds the rotated solar angles to three decimals before it
  looks up the projected area factor of a supine person, so supine results match the
  CBE Thermal Comfort Tool. The change is in the fourth or fifth significant figure
  (`#451 <https://github.com/pythermalcomfort/pythermalcomfort/issues/451>`_).
* Fixed ``two_nodes_gagge_sleep`` returning negative skin wettedness and an implausibly
  low ``disc`` when the air is more humid than the skin, for example at 38 °C and 90 %
  RH. It now uses the same guards as ``two_nodes_gagge``: no sweat evaporates and
  wettedness is ``w_max`` when the maximum evaporative capacity is zero or negative, and
  ``disc`` is 6 when sweating can no longer cope. In that example ``wet`` changes from
  -1.69 to 0.71, ``disc`` from 1.32 to 6.0 and ``set`` from 52.6 °C to 42.4 °C
  (`#501 <https://github.com/pythermalcomfort/pythermalcomfort/issues/501>`_).
* ``adaptive_ashrae`` now rounds reported IP temperatures to one decimal place
  when ``round_output=True``
  (`#428 <https://github.com/pythermalcomfort/pythermalcomfort/issues/428>`_).
* ``round_output`` no longer changes ``acceptability_80`` and ``acceptability_90`` in
  ``adaptive_ashrae``. It used to round ``t_cmf`` before the comfort limits were
  calculated, so an operative temperature within 0.05 °C of a limit could be accepted
  with ``round_output=True`` and rejected with ``round_output=False``. The limits and
  acceptability now always come from unrounded values, as in jsthermalcomfort, and only
  the five reported temperatures are rounded. For example, ``tdb=tr=21.11``,
  ``t_running_mean=22`` and ``v=0.1`` is now outside the 80 % band for both settings
  (`#500 <https://github.com/pythermalcomfort/pythermalcomfort/issues/500>`_).
* Refined the default look of ``PsychrometricPlot``. The humidity-ratio axis is now on
  the right, a band between two thresholds is drawn green between blue and
  terracotta, and out-of-model areas use a lighter gray. Explicit ``labels``,
  ``colors`` and ``invalid_color`` still take precedence
  (`#417 <https://github.com/pythermalcomfort/pythermalcomfort/issues/417>`_).
* The default region labels of ``ThresholdPlot`` and ``PsychrometricPlot`` now show on
  which side of a threshold a value exactly on it falls, as the model classifies it.
  For example, ``pmv_ppd_ashrae`` gives ``-0.5 < PMV ≤ 0.5`` and ``pmv_ppd_iso`` gives
  ``-0.5 ≤ PMV < 0.5``. Before, every label read ``a ≤ X < b``.
* Added ``SummaryPlot.set_regions(preset=...)`` with the presets ``"pmv_iso"``,
  ``"pmv_ashrae"``, ``"utci"`` and ``"heat_index"``. Each preset takes its thresholds,
  labels and boundary rule from the model, so a summary matches the model's own
  categories. UTCI and Heat Index values must be in °C. Column names, labels and colors
  can be overridden
  (`#458 <https://github.com/pythermalcomfort/pythermalcomfort/issues/458>`_).

4.7.0 (2026-10-27)
------------------

* Fixed a discontinuity in SET from ``two_nodes_gagge``, ``set_tmp`` and
  ``two_nodes_gagge_sleep``. When skin wettedness reached its maximum ``w_max``, the
  model set the regulatory sweating fraction to ``w_max / 0.94`` instead of
  ``(w_max - 0.06) / 0.94``, so the skin lost about 8 % more heat by evaporation than
  just below the cap. SET could jump by up to 0.5 °C for a 0.001 °C change in air
  temperature. The new formula follows Gagge et al. (1986) and JOS-3, and deliberately
  departs from the ASHRAE 55 reference code, which has the same error. Results change
  only where wettedness reaches ``w_max``, mostly hot conditions with high metabolic
  rates. For example, ``cooling_effect`` returns 5.11 °C instead of 5.14 °C at
  35 °C, 90 % RH, 1.5 m/s, 2.5 met and 0.2 clo, and ``disc`` is now exactly 4.7 at
  the cap instead of 5.3-6.0.
  ``pmv_ppd_ashrae`` (through the cooling effect) and ``use_fans_heatwaves`` results
  change in the same conditions.
  ``two_nodes_gagge`` now rejects a user-supplied ``w_max`` of 0.06 or less, above 1,
  NaN or ``True``, also inside a list such as ``[True, 0.5]``. Below 0.06 the
  sweating rate at the cap would be negative, and at exactly 0.06 ``disc`` divided by
  zero. ``False`` and ``0`` still mean that the model computes ``w_max`` from ``v``
  and ``clo`` (`#489
  <https://github.com/pythermalcomfort/pythermalcomfort/issues/489>`_).
* Fixed the IP cooling effect conversion to use the Celsius-to-Fahrenheit
  temperature difference factor of 1.8 (`#473
  <https://github.com/pythermalcomfort/pythermalcomfort/issues/473>`_).
* ``JOS3.t_core`` now has a setter, like ``t_skin``: ``model.t_core = 38.0`` sets the
  core temperatures of all 17 segments (a scalar, an array of 17 values, or a dict of
  body parts). Before, it raised ``AttributeError``. The ``t_core`` and ``t_skin``
  docstrings now say that the returned arrays are copies, so ``model.t_core[:] = x``
  does not change the model (`#481
  <https://github.com/pythermalcomfort/pythermalcomfort/issues/481>`_).
* Matplotlib plotting classes now accept ``font_family`` in ``plot()`` for a
  per-chart font override while continuing to respect the global Matplotlib
  ``font.family`` setting (#454).
* Dropped support for Python 3.10, which reached end of life in October 2026.
  pythermalcomfort now requires Python 3.11 or later. Users on Python 3.10 keep
  getting 4.6.2 from pip.
* ``AdaptivePlot.plot()`` now hides background grid lines by default. Pass
  ``grid=True`` to display them (`#433
  <https://github.com/pythermalcomfort/pythermalcomfort/issues/433>`_).
* Fixed the applicability limit of ``adaptive_en``: with ``limit_inputs=True`` it
  now returns NaN for running mean outdoor temperatures above 30 °C (EN 16798-1),
  as its docstring already stated, instead of the ASHRAE 55 limit of 33.5 °C. The
  default x-axis range of ``AdaptivePlot`` for ``adaptive_en`` is now 10-30 °C.
* Added an example to the ``AdaptivePlot`` notebook that computes the running mean
  outdoor temperature (EN 16798) and the prevailing mean outdoor air temperature
  (ASHRAE 55) from hourly outdoor temperatures with
  ``running_mean_outdoor_temperature`` and overlays hourly indoor temperatures on
  both charts (`#457 <https://github.com/pythermalcomfort/pythermalcomfort/issues/457>`_).
* Fixed ``solar_gain`` for ``posture="supine"``: the floor-reflected term used the
  transposed (body-relative) altitude instead of the solar altitude. The transposed
  angles are now used only for the projected area factor lookup, which matches the
  CBE Thermal Comfort Tool. Supine ``erf`` and ``delta_mrt`` values change
  (`#438 <https://github.com/pythermalcomfort/pythermalcomfort/pull/438>`_).

4.6.2 (2026-10-15)
------------------

* Removed the ``numpy<2.3`` upper bound from the install requirements. numba already
  pins the numpy versions it supports, so pythermalcomfort now accepts the same range.
  Installing it no longer downgrades numpy 2.3 or later
  (`#479 <https://github.com/pythermalcomfort/pythermalcomfort/issues/479>`_).
* ``setuptools`` is no longer an install requirement: pythermalcomfort only uses it to
  build the package, not at runtime. Installing pythermalcomfort no longer pins or
  upgrades it. Raised the docs-build minimums flagged by Snyk to ``mistune>=3.3.3``,
  ``soupsieve>=2.9.2`` and ``tornado>=6.5.2``
  (`#379 <https://github.com/pythermalcomfort/pythermalcomfort/issues/379>`_).
* Fixed ``work_capacity_hothaps`` and ``work_capacity_dunne`` rejecting a
  ``WorkIntensity`` member (e.g. ``WorkIntensity.MODERATE``) as ``work_intensity`` with
  "must be one of", while the same value as a string worked
  (`#470 <https://github.com/pythermalcomfort/pythermalcomfort/issues/470>`_).
* Internal calls between package functions now pass arguments by keyword, so two
  same-typed arguments (e.g. ``tdb`` and ``tr``) cannot be swapped silently. A new test
  checks every call in the package for this. The ``pmv_e`` and ``ankle_draft``
  docstring examples now use keyword arguments. Public function signatures and results
  are unchanged
  (`#441 <https://github.com/pythermalcomfort/pythermalcomfort/issues/441>`_).
* Fixed the ``heat_index_lu`` docstring example, which showed 25.9 instead of the 25.0
  the call returns, and updated the Lu and Romps reference to the published 2022 paper
  (`#257 <https://github.com/pythermalcomfort/pythermalcomfort/issues/257>`_).
* Fixed ``JOS3`` initialization for low metabolic rates by allowing its internal
  neutral-temperature search outside ISO 7730's comfort applicability limits. This
  prevents discontinuous or NaN core and skin set points and resulting NaN simulations.
  Previously affected set points change; the public ``pmv_ppd_iso()`` applicability
  limits remain unchanged
  (`#435 <https://github.com/pythermalcomfort/pythermalcomfort/issues/435>`_).
* Fixed ``utci()`` missing humidity applicability checks. With ``limit_inputs=True``
  (the default), relative humidity outside 0-100 % or water vapour pressure outside
  0-5 kPa now gives NaN values and stress categories with a warning, instead of
  misleading polynomial extrapolation in extreme humid heat (e.g. -326 °C at 50 °C and
  100 % RH). These limits match the input checks of the official UTCI program.
  ``limit_inputs=False`` keeps the previous values
  (`#410 <https://github.com/pythermalcomfort/pythermalcomfort/issues/410>`_).
* Fixed the ``solar_gain`` docstring example, which showed ``erf`` 42.9 and
  ``delta_mrt`` 10.3 instead of the 43.3 and 10.4 the call returns
  (`#449 <https://github.com/pythermalcomfort/pythermalcomfort/issues/449>`_).
* Sped up ``sports_heat_stress_risk`` by roughly 3-9x (depending on the sport's
  duration) (`#396 <https://github.com/pythermalcomfort/pythermalcomfort/issues/396>`_).
  The ``brentq`` threshold solvers now call the PHS scalar kernel directly instead of
  the public ``phs()``, skipping its input validation and the ``numba`` parallel array
  dispatch on every solver iteration. Results are unchanged.

4.6.1 (2026-10-06)
------------------

* Fixed ``AdaptivePlot.plot()``'s default x-axis label to use the terminology of
  the active standard: ``Prevailing Mean Outdoor Air Temperature [°C]`` for
  ASHRAE 55 (previously missing "Air") and ``Running Mean Outdoor Temperature
  [°C]`` for EN 16798 (previously used the ASHRAE wording) (#418).
* Fixed ``vertical_tmp_grad_ppd`` returning negative ``ppd_vg`` values for small
  gradients or warm thermal sensation; the result is now set to 0 when the
  logistic model is below the 34.5 % baseline (Liu et al. 2020, eq. 3).
* Fixed ``AdaptivePlot`` losing or mislabeling legend entries for comfort bands and
  the center line when the legend is rebuilt after adding measured data (#415).
* ``PsychrometricPlot`` draws constant-RH background curves at 25 % intervals
  instead of 10 %, and RH labels use Matplotlib's default font size instead of a
  fixed 8 pt, for readability on charts of different sizes.
* Fixed ``AdaptivePlot.plot()`` showing Matplotlib's internal auto-generated
  label (e.g. ``_child0``) in the legend when ``fill_kws`` or
  ``center_line_kws`` explicitly passed ``label=None``, instead of falling
  back to the band's or center line's configured default label.

4.6.0 (2026-09-17)
------------------

* Standardized the default plot palette: cooler regions progress from pale to muted
  blue, warmer regions from pale to muted terracotta, and a true central comfort
  region uses neutral gray. Out-of-model-limit areas use a contrasting neutral gray,
  and plots limit each axis to six major tick labels by default.
* Added an annual PMV heatmap-and-summary Matplotlib recipe to the plotting examples.
* Deprecated the following legacy public import paths. They continue to work for two
  minor releases and emit ``DeprecationWarning`` pointing to their new locations;
  this is not an immediate breaking change.

  * Environment calculations:

    * ``pythermalcomfort.utilities.mean_radiant_tmp`` →
      ``pythermalcomfort.environment.mean_radiant_tmp``
    * ``pythermalcomfort.utilities.operative_tmp`` →
      ``pythermalcomfort.environment.operative_tmp``
    * ``pythermalcomfort.utilities.running_mean_outdoor_temperature`` →
      ``pythermalcomfort.environment.running_mean_outdoor_temperature``
    * ``pythermalcomfort.utilities.transpose_sharp_altitude`` →
      ``pythermalcomfort.environment.transpose_sharp_altitude``
    * ``pythermalcomfort.utilities.f_svv`` →
      ``pythermalcomfort.environment.f_svv``
    * ``pythermalcomfort.utilities.v_relative`` →
      ``pythermalcomfort.environment.v_relative``
    * ``pythermalcomfort.utils.scale_wind_speed_log`` →
      ``pythermalcomfort.environment.scale_wind_speed_log``

  * Psychrometric calculations:

    * ``pythermalcomfort.utilities.p_sat`` →
      ``pythermalcomfort.psychrometrics.p_sat``
    * ``pythermalcomfort.utilities.p_sat_torr`` →
      ``pythermalcomfort.psychrometrics.p_sat_torr``
    * ``pythermalcomfort.utilities.antoine`` →
      ``pythermalcomfort.psychrometrics.antoine``
    * ``pythermalcomfort.utilities.psy_ta_rh`` →
      ``pythermalcomfort.psychrometrics.psy_ta_rh``
    * ``pythermalcomfort.utilities.hr_to_rh`` →
      ``pythermalcomfort.psychrometrics.hr_to_rh``
    * ``pythermalcomfort.utilities.wet_bulb_tmp`` →
      ``pythermalcomfort.psychrometrics.wet_bulb_tmp``
    * ``pythermalcomfort.utilities.dew_point_tmp`` →
      ``pythermalcomfort.psychrometrics.dew_point_tmp``
    * ``pythermalcomfort.utilities.enthalpy_air`` →
      ``pythermalcomfort.psychrometrics.enthalpy_air``

  * Clothing calculations:

    * ``pythermalcomfort.utilities.clo_dynamic_ashrae`` →
      ``pythermalcomfort.clothing.clo_dynamic_ashrae``
    * ``pythermalcomfort.utilities.clo_dynamic_iso`` →
      ``pythermalcomfort.clothing.clo_dynamic_iso``
    * ``pythermalcomfort.utilities.clo_intrinsic_insulation_ensemble`` →
      ``pythermalcomfort.clothing.clo_intrinsic_insulation_ensemble``
    * ``pythermalcomfort.utilities.clo_area_factor`` →
      ``pythermalcomfort.clothing.clo_area_factor``
    * ``pythermalcomfort.utilities.clo_insulation_air_layer`` →
      ``pythermalcomfort.clothing.clo_insulation_air_layer``
    * ``pythermalcomfort.utilities.clo_total_insulation`` →
      ``pythermalcomfort.clothing.clo_total_insulation``
    * ``pythermalcomfort.utilities.clo_correction_factor_environment`` →
      ``pythermalcomfort.clothing.clo_correction_factor_environment``

* Moved internal-only ``valid_range`` and ``mapping`` from
  ``pythermalcomfort.shared_functions`` to
  ``pythermalcomfort._internal.validation`` as ``_valid_range`` and ``_mapping``.
  These private helpers were never public API, so no compatibility aliases are
  provided.
* Fixed ``validate_type`` so NumPy scalar inputs are returned as native Python
  scalars, and updated input dataclasses to store those normalized values.
* **Breaking (plots only):** ``ThresholdPlot`` (and therefore
  ``PsychrometricPlot``) now finds region boundaries by root-finding instead of
  contouring a raster grid. For every row of the plot it bisects to the exact
  place where the output crosses a threshold, and where the model leaves its
  applicability limits, then fills between the resulting curves. Region edges
  and the out-of-model-limits area follow smooth curves rather than grid steps.
  Where a boundary lies no longer depends on ``resolution`` at all; sampling
  only decides whether a feature is *found*, so a model that turns sharply
  enough to hide a crossing between two samples still needs a finer setting.
  Charts where
  several limits clip each other -- ``pmv_ppd_iso``, whose PMV, dry-bulb and
  vapour-pressure limits used to leave a staircase of grey squares -- benefit
  most.

  A threshold may be crossed more than once along a row, and each crossing gets
  its own curve. ``ppd`` is the usual case: it falls to a minimum at neutrality
  and rises again, so "PPD below 10" is a strip with "above 10" on both sides.
  Such a chart used to be drawn on the raster path and came out jagged; it is
  now solved like any other.

  The boundaries come back as coordinate arrays in ``result.boundaries``, one
  ``BoundaryCurve`` per threshold per branch, with ``.threshold``, ``.branch``,
  ``.x`` and ``.y``, so they can be re-used, exported or re-styled directly.

  **The contour backend is gone**, along with ``plot()``'s ``backend`` argument
  and ``result.backend``. Geometry that cannot be laid out the same way in
  every row -- an internal hole in the model's valid area, or a pair of
  crossings that only appears partway up the chart -- now raises ``ValueError``
  rather than silently falling back to a grid-stepped rendering. Narrowing the
  axis ranges to where the model is well behaved is usually the fix;
  ``utci()``, for instance, needs ``tdb`` capped near 42 degC before its
  polynomial stops diverging (see #410).

  ``result.fills`` is consequently a list of one ``fill_between`` polygon per
  band rather than a single ``ContourSet``, and ``fill_kws`` reaches
  ``ax.fill_between`` rather than ``ax.contourf``. Code testing
  ``isinstance(artist, QuadContourSet)`` no longer matches.

* ``resolution`` is now optional on ``set_x_axis`` and ``set_y_axis``. It never
  set the precision of a boundary -- bisection does -- so it only matters for a
  model that turns sharply enough to step over a feature between samples. Both
  axes have sampling floors, so omitting it gives a chart that is already
  smooth.

* Threshold boundary lines are now hidden by default (``show_lines=True``
  brings them back): the region fills meet exactly on the boundary, so the
  colour change already marks it and the extra line mostly added weight. The
  out-of-model-limits shading is a light neutral gray (``#C4C9CC``).
  The grid and the top and right spines are now set on the axis rather than
  through ``rc_context``, which fixes charts drawn on a caller-supplied ``ax``
  keeping whatever frame and grid the caller's ``rcParams`` gave them --
  multi-panel figures were previously styled inconsistently. Call
  ``result.ax.grid(True)`` to put the grid back.

* Threshold and psychrometric charts evaluate their model with
  ``round_output=False``. Models round for display -- ``pmv_ppd_iso`` to 0.01
  PMV -- which turns the output into a staircase, and bisecting
  ``output >= threshold`` on a staircase parks the boundary on the edge of a
  quantisation plateau instead of the real crossing: about 0.03 degC of
  dry-bulb at a typical PMV slope. Setting ``round_output`` through
  ``set_params`` still overrides this.

* Threshold and psychrometric charts no longer relay the models'
  out-of-applicability-limits warnings. Sweeping across those limits is how the
  chart finds the out-of-model-limits area, so the warning fired on every grid
  evaluation and said nothing the chart was not about to shade -- one
  129-point sweep of ``pmv_ppd_iso`` raises two warnings of about 500
  characters each, and a notebook full of charts drowned in them. Calling a
  model directly still warns exactly as before, and only that one message is
  filtered -- warnings reporting a calculation going wrong, such as
  ``cooling_effect``'s solver returning zero, still reach the caller.

* A chart title now sits above however many rows its legend needs, instead of
  at a fixed height: a five-region chart wrapped its legend onto two rows and
  the title landed in the middle of it. The fixed height was marginally too low
  even for a one-row legend, so titles were always very slightly clipped.

* ``PsychrometricPlot`` writes each constant-RH label on its curve, rotated to
  follow it and set in a gap left in the curve, rather than parking it at the
  curve's end. The curves fan out, and a label beside the bundle is easy to
  read against the wrong line.

* Fixed ``heat_index_rothfusz`` and ``heat_index_schoen`` classifying heat stress
  from the rounded heat index. Categories now use the unrounded SI value, so
  ``round_output`` only affects the returned numeric heat index (#381).
* Sped up ``two_nodes_gagge_ji`` by compiling its per-simulation time loop with
  Numba and parallelizing independent array inputs.

4.5.0 (2026-09-15)
------------------

* **Breaking (plots only):** ``PsychrometricPlot``'s y-axis is now expressed in
  **g of water per kg of dry air** instead of kg/kg. Typical indoor humidity
  ratios are 5-20 g/kg, which is far easier to read than 0.005-0.020 kg/kg.
  Pass ``.set_y_axis("hr", 0.0, 30.0, resolution=1.0)`` where you previously
  passed ``.set_y_axis("hr", 0.0, 0.030, resolution=0.001)``. A y-axis whose
  upper bound is below 1 g/kg now emits a ``UserWarning`` explaining the
  change, so an un-migrated call is flagged rather than silently rendering a
  blank chart. It warns rather than raises because humidity ratios below
  1 g/kg are physically real in cold or very dry air (at -20 degC, 0.5 g/kg is
  roughly 80 % RH), which this package supports
  (`#338 <https://github.com/pythermalcomfort/pythermalcomfort/issues/338>`_).

  This does **not** change the psychrometric utilities. ``psy_ta_rh(...).hr``
  still *returns* kg/kg dry air, and ``hr_to_rh()`` and ``enthalpy_air()``
  still *accept* it, which is the SI convention and matches ASHRAE
  Fundamentals. So multiply by 1000 when plotting ``psy_ta_rh(...).hr`` on
  this chart, and divide by 1000 when passing a value read off this chart to
  ``hr_to_rh()`` or ``enthalpy_air()``.
* ``PsychrometricPlot`` now labels its own y-axis. Previously it inherited
  ``ThresholdPlot``'s behaviour of labelling the axis with the raw parameter
  name, so the axis read ``hr`` unless the caller set a label. Every caller
  therefore wrote its own and they disagreed with each other about the units.
  Override with ``result.ax.set_ylabel(...)`` if needed.
* Fixed ``two_nodes_gagge_sleep`` silently truncating or coercing a non-integer
  ``ltime`` keyword argument (e.g. ``1.5`` became one iteration, ``"1"`` was
  accepted as a string) instead of raising. Non-``int`` values now raise
  ``TypeError``, and values below 1 now raise ``ValueError`` rather than
  running zero iterations.
* Fixed invalid Numba annotations on the vectorised helpers in
  ``heat_index_lu``, ``heat_index_rothfusz``, ``heat_index_schoen``, and
  ``utci``. The scalar kernels keep ordinary ``float`` annotations and the
  ``vectorize`` decorators are now typed to reflect that they accept both
  scalars and arrays. The explicit Numba signatures are unchanged, so results
  are unaffected
  (`#393 <https://github.com/pythermalcomfort/pythermalcomfort/issues/393>`_).
* Documentation: clarified the ``pmv_ppd_iso`` model parameters, distinguished
  the ASHRAE and EN acceptability outputs of the adaptive models, and
  documented the air-speed assumptions behind ``AdaptivePlot`` scatter
  overlays.

4.4.3 (2026-09-14)
------------------

* Fixed ``JOS3.dict_results()`` returning body part names instead of simulated
  values (`#264 <https://github.com/pythermalcomfort/pythermalcomfort/issues/264>`_).
  Each per-segment column was built by zipping its keys against a ``JOS3BodyParts``
  ``__dict__``; iterating a dict yields its keys, so roughly 570 of the 577 columns
  held strings such as ``"head"`` rather than temperatures. Only the aggregate
  scalars (``t_skin_mean`` and similar) were correct. ``JOS3.to_csv()`` is affected
  too, since it is built on ``dict_results()``.
* Fixed per-segment values for variables defined on only part of the body
  (``t_muscle``, ``t_fat``) in ``JOS3.dict_results()``. Their column names came from
  ``VINDEX`` while their values were taken as the first *n* entries of a full
  17-segment container, so ``t_muscle_pelvis`` carried the neck's value. Names and
  values are now selected with the same indices. Note ``t_superficial_vein`` remains
  mislabelled: it packs 12 limb values into the container's first 12 slots, and
  relabelling requires confirming the intended segment mapping.
* Fixed ``examples/calc_jos3.py`` setting ``model.icl``, which ``JOS3`` does not
  define. Clothing insulation is exposed as ``clo``, so the assignment created an
  unused attribute and the Stolwijk & Hardy validation ran at 0 clo, i.e. a nude
  subject, rather than the intended 0.3 clo pattern.
* The JOS-3 human-subject reference data ships as CSV instead of ``.xlsx``. Reading
  it previously required ``openpyxl``, which is not a dependency of this package, so
  ``validation_simulation()`` failed for anyone running the examples as documented.
  The values are unchanged; read them with
  ``pd.read_csv(..., float_precision="round_trip")``.
* Added ``examples/manuscript-v4/``, the reproducible scripts behind the figures in
  the *Building Simulation* manuscript describing this package, including a new
  JOS-3 transient example comparing simulated rectal and mean skin temperature
  against Stolwijk & Hardy (1966) human-subject data.
* Sped up ``two_nodes_gagge_sleep`` by compiling its stateful simulation loop
  with Numba while preserving its public output values and shapes. Empty
  ``tdb``/``tr``/``v``/``rh``/``clo``/``thickness_quilt`` inputs now raise a
  clear ``ValueError`` instead of failing with an unrelated ``TypeError``.
* Addressed Copilot review feedback on the 4.4.1 ``phs`` fix: pass ``param_name``
  explicitly to ``valid_range()`` for the ``(tr - tdb)`` check, and added regression
  tests for the applicability-limit and minute-1 skin-temperature behavior.
* Fixed the saturation vapour pressure calculation in ``utci``
  (`#372 <https://github.com/pythermalcomfort/pythermalcomfort/issues/372>`_): the
  Hardy/Wexler equation's ``ln(T)`` term used ``np.log1p`` (which computes
  ``ln(1 + T)``) instead of ``np.log``, inflating the saturation vapour pressure by
  ~1%. The resulting UTCI error is negligible in mild conditions (~0.03 °C at 25 °C,
  50% RH) but grows to ~0.7 °C at 40 °C, 80% RH, where UTCI matters most for heat
  stress assessment. Updated the affected hard-coded test expectations and added a
  regression test cross-checking ``utci``'s vapour pressure against ``p_sat``.

4.4.2 (2026-09-02)
------------------

* Pinned ``tests/conftest.py``'s ``validation-data-comfort-models`` fixture URL to the
  ``v1.0.0`` tag instead of ``main``, so upstream fixture changes can't silently affect
  CI before the pin is deliberately bumped and reviewed. See ``CONTRIBUTING.rst``'s
  "Keeping the validation-data-comfort-models pin current" section.

4.4.1 (2026-08-18)
------------------

* Fixed the ``phs`` applicability limits (`#225 <https://github.com/pythermalcomfort/pythermalcomfort/issues/225>`_):
    - the ``tr`` limit is now checked against ``ISO 7933 Annex A, Table A.1``'s actual
      ``0 < (tr - tdb) < 60`` range, instead of checking raw ``tr`` against ``(0, 60)``.
    - the metabolic rate limit is now standard-specific: ``100-450 W/m2`` (1.7-7.5 met)
      for the 2004 standard, ``56-250 W/m2`` (0.96-4.3 met) for the 2023 standard,
      instead of always using the 2004 range.
* Added the ISO 7933:2023 Annex E minute-1 skin temperature special case to the
  ``phs`` 2023 model (``t_sk`` is forced to its equilibrium value on the first
  minute), matching the standard's own reference program. This special case is
  not present in the 2004 edition.

4.4.0 (2026-07-25)
------------------

* Added ``ireq`` model to calculate Required Clothing Insulation (IREQ) and
  Duration Limited Exposure (DLE) based on ISO 11079.

4.3.0 (2026-07-24)
------------------

* Added ``SummaryPlot.set_categories()`` for summarizing an already-classified
  per-row category array — e.g. adaptive comfort's per-row acceptability
  bands, which can't be reduced to one continuous column plus fixed
  thresholds the way ``set_regions()`` handles PMV/UTCI-style outputs. See
  the ``set_categories()`` docstring for an ``np.select``-based recipe.

4.2.0 (2026-07-24)
------------------

* Added a ``pa`` (water vapour partial pressure) applicability check to
  ``pmv_ppd_iso``, per the ISO 7730 Clause 4 limit of 0 Pa to 2 700 Pa. Inputs
  outside this range (e.g. ``tdb=30``, ``rh=100`` gives ``pa`` ~4 243 Pa) now
  return ``nan`` instead of a value outside the standard's applicability.
* Fixed ``clo_dynamic_iso`` to estimate walking speed using the ISO 7730
  Annex C / ISO 9920 formula for undefined walking speed
  (``v_walk = 0.0052 * (met * 58.15 - 58)``, clipped to 0-0.7 m/s) instead of
  reusing ``v_relative``'s activity-generated-air-speed formula, which is a
  distinct formula intended for the whole-body PMV heat balance rather than
  the clothing dynamic insulation correction.
* Corrected the initial guess for clothing surface temperature in
  ``pmv_ppd_iso`` to match the corrected Annex D formula in ISO 7730:2025
  (``3.5 * (6.45 * icl + 0.1)``, missing the ``6.45 *`` factor present in the
  ISO 7730:2005 Annex D listing). This only affects the starting point of the
  iterative solver and does not change any output value.
* Added ``"7730-2025"`` as a supported ``model`` value for ``pmv_ppd_iso``
  and made it the default, since ISO 7730:2025 is now the current edition of
  the standard. ``"7730-2005"`` remains supported for backwards
  compatibility; both currently return identical results since the PMV/PPD
  formulae are unchanged between editions.

4.1.1 (2026-07-20)
------------------

* Sped up ``cooling_effect`` (~10x) by calling the already numba-jitted Gagge
  two-node kernel directly instead of the full ``set_tmp()`` public API on
  every root-finding iteration.
* Sped up ``solar_gain`` (~100x+) with numba: table-based interpolation and
  posture handling converted to JIT-compiled code.
* Pinned ``pillow>=10.3.0`` in docs requirements to resolve a transitive
  Snyk-flagged vulnerability.
* Reduced the ``build-test-publish-testPyPI.yml`` CI matrix to speed up
  TestPyPI release checks.

4.1.0 (2026-07-20)
------------------

* Added ``heat_index_schoen``, the Temperature-Humidity Index (THI) heat
  index model in accordance with Schoen (2005).
* Sped up ``heat_index_rothfusz``, ``heat_index_schoen``, and
  ``heat_index_lu`` with numba JIT compilation. ``heat_index_lu`` (an
  iterative root-solver) sees the largest gain, roughly 29x faster.

4.0.3 (2026-07-20)
------------------

* Added a ``Sports.CROQUET`` preset to ``sports_heat_stress_risk``
  (``clo=0.7, met=4.5, vr=0.5, duration=90``).
* Fixed the extreme-risk interpolation segment so it reaches a risk level of
  4.9 exactly 5 °C above the extreme threshold, instead of reaching it early
  at +4.5 °C and leaving the last 0.5 °C of the range dead.
* Fixed an inconsistency in ``sports_heat_stress_risk``'s extreme-risk
  interpolation: the upper anchor temperature used internally to scale the
  risk level was the raw, unrounded solver output, while the ``t_extreme``
  value returned to callers is rounded to one decimal. This could produce a
  risk level inconsistent with the documented/returned thresholds. The
  interpolation now uses the same rounded ``t_extreme`` that is returned.

4.0.2 (2026-06-23)
------------------

* Improved sports heat stress risk interpolation within the extreme range: the
  upper anchor temperature (where risk reaches 4.9) is now computed dynamically
  as ``t_extreme + 5 °C``. This makes the extreme-range scale consistent across
  humidity conditions — the risk always spans exactly 5 °C above the
  humidity-dependent extreme threshold regardless of ambient conditions.

4.0.1 (2026-06-17)
------------------

* Added Python 3.14 support. Removed ``pytest-travis-fold`` (unmaintained,
  incompatible with Python 3.14) and lifted the ``pytest<7`` cap.
* Fixed duplicate parametrize IDs in the ridge-regression test suite,
  which pytest 9 now rejects (``ast.Str`` was removed in Python 3.14).

4.0.0 (2026-06-16)
------------------

.. note::
    Version 4.0.0 introduces a new **Matplotlib plotting API** under
    ``pythermalcomfort.plots.matplotlib``. All four plot classes follow a
    fluent builder pattern — chain setter calls and finish with ``.plot()``
    to receive standard Matplotlib ``Figure`` / ``Axes`` handles for full
    customisation.

**New plotting module** (``pythermalcomfort.plots.matplotlib``)

* ``ThresholdPlot`` — shade comfort/stress regions on any two-axis chart
  (e.g. operative temperature vs. relative humidity, temperature vs. air
  speed). Configure regions via ``set_regions(thresholds, labels, colors)``.
* ``SummaryPlot`` — horizontal or vertical bar-summary chart built from a
  ``pandas.DataFrame``; useful for comparing multiple spaces or scenarios at
  a glance.
* ``AdaptivePlot`` — ready-made adaptive comfort chart for ASHRAE 55 and
  EN 16798, with configurable comfort bands.
* ``PsychrometricPlot`` — psychrometric chart with overlaid comfort regions.

All classes share a common ``BasePlot`` base and centralised visual defaults
(``_shared.py``), making it easy to apply a consistent house style.

**Other changes**

* Refactored type hints across model function signatures to use a
  ``NumericInput`` alias (``float | int | np.floating | np.integer``),
  improving IDE auto-complete and static-analysis accuracy.
* Added ``hr_to_rh`` utility for humidity-ratio → relative-humidity
  conversion.
* Minor cooling-effect calculation streamlining and constant centralisation.

3.9.8 (2026-05-25)
------------------

* Added optional ``round_output`` parameter to ``adaptive_ashrae`` and ``adaptive_en``
  to control rounding of output values.
* Added ``limit_inputs`` parameter to ``ankle_draft`` and ``vertical_tmp_grad_ppd``,
  consistent with other model functions.
* ``ankle_draft`` and ``vertical_tmp_grad_ppd`` now raise ``UserWarning`` when inputs
  exceed model applicability limits.
* Fixed ``compliance`` attribute being included in non-ASHRAE PMV model outputs;
  it is now only returned by ``pmv_ppd_ashrae``.
* Fixed UTCI stress category mapping when ``units="IP"``; categories were
  incorrectly mapped before IP unit conversion.

3.9.3 (2026-05-01)
------------------

* Maintenance release: internal CI pipeline improvements and dependency updates.
  No user-facing changes.

3.9.2 (2026-04-14)
------------------

* Updated `sports_heat_stress_risk` so `risk_level_interpolated` now uses `1.0-4.0` instead of `0.0-3.0`.
* Updated `sports_heat_stress_risk` to enforce the sport-specific minimum air speed (`sport.vr`).

3.9.1 (2026-02-25)
------------------

* Improved speed of PHS model.

3.9.0 (2026-02-03)
------------------

* Added `sports_heat_stress_risk` function to assess heat stress risk for athletes during outdoor sports activities based on environmental conditions. Addresses issue #237.

3.7.0 (2025-10-28)
------------------

* Added machine learning model to predict skin and rectal temperature `ridge_regression_predict_t_re_t_sk`.

3.6.1 (2025-10-07)
------------------

* Fix issue with `disc` calculation in the two_nodes_gagge model and limiting its value to 6. Close #251
* Improve documentation for the `disc` function.
* PMV ASHRAE model returns the `compliance` boolean value with the ASHRAE 55:2023 standard. Close #253
* Improve formatting of models outputs to the console.

3.6.0 (2025-09-22)
------------------

.. warning::
    breaking change for the `phs` function:
    - the `phs` function now returns all the outputs needed to use the outputs of a previous calculation as inputs for a new calculation.
    - removed outputs: ``water_loss``, ``water_loss_watt``
    - added outputs (with units):

        * ``sweat_loss_g`` [g] — cumulative sweat mass per person (not area‑normalised)
        * ``sweat_rate_watt`` [W·m⁻²] — instantaneous evaporative heat flux at skin
        * ``evap_load_wm2_min`` [W·min·m⁻²] — accumulated evaporative load for chaining

    Migration:

    .. code-block:: python

        # <= 3.5.x
        grams = res.water_loss
        w_m2 = res.water_loss_watt
        # >= 3.6.0
        grams = res.sweat_loss_g
        w_m2 = res.sweat_rate_watt
        carry = res.evap_load_wm2_min  # for multi‑segment runs


3.5.1 (2025-09-15)
------------------

* Improved documentation on how to contribute to the project

3.5.0 (2025-09-10)
------------------

* Added the `scale_winds_speed_log` function to scale wind speed.

3.4.3 (2025-07-31)
------------------

* fix: wind chill temperature was not imported in pythermalcomfort.models

3.4.2 (2025-07-22)
------------------

* fixed unit of `sweat_rate` in the PHS model

3.4.1 (2025-07-14)
------------------

.. warning::
    removed support for Python 3.8 and 3.9
    pythermalcomfort now requires Python 3.10 or higher.
    Added support for Python 3.13


* fixed some typo in the documentation
* better formatted the code

3.4.0 (2025-06-08)
------------------

* Added the `work_capacity_dunne`.
* Added the `work_capacity_hothaps`.
* Added the `work_capacity_iso`.
* Added the `work_capacity_niosh`.

3.3.0 (2025-06-05)
------------------

* Added the `two_nodes_gagge_ji` function to calculate the two-node model for older individuals
* Added the `Temperature-Humidity Index (THI)`.

3.2.0 (2025-05-20)
------------------

* Added the `two_nodes_gagge_sleep` function to calculate the two-node model for sleeping individuals
* Added the `ESI` function to calculate the Environmental Stress Index.

3.1.0 (2025-04-28)
-------------------
* Updated the PHS model in compliance with the ISO 7933:2023 standard
    - Added default‑kwarg overrides for 2023 mode (f_r, t_re, t_cr_eq)
    - removed unused variable `round` from `default_kwargs`
* Included test cases according to the ISO 7933:2023 standard
* Added `AutoStrMixin` to provide a formatted `__str__` representation for result classes

.. note::
    By default the ISO 7933:2023 standard will now be used for the PHS model.
    The 2004 standard can still be specified as an optional parameter

.. warning::
    The third ISO 7933:2023 test case is currently failing and has been marked xfail while the discrepancy is investigated.

3.0.1 (2025-04-14)
-------------------

* allow np.float and np.int as inputs to all functions
* fixed documentation for phs - met units

3.0.0 (2025-02-03)
-------------------

.. warning::
    pythermalcomfort version 3.0.0 introduces some breaking changes.

    **How functions return results:**
    as the functions now return dataclass instances with the calculation results.
    This change enhances the structure and accessibility of the results.
    For example:

    .. code-block:: python

        from pythermalcomfort.models import pmv_ppd_iso

        result = pmv_ppd_iso(
            tdb=[22, 25], tr=25, vr=0.1, rh=50, met=1.4, clo=0.5, model="7730-2005"
        )
        print(result.pmv)  # [-0.  0.41]

    This update aims to make the package more user-friendly and to provide a more organized way to access all calculation results.

    **Moved functions**
    Moved all the functions that were in the `psychrometrics.py` file to the `utilities.py` file.

    **Changed function names**
    All the PMV functions have been renamed using the following format: `pmv_XXX` where XXX is the standard or the model name.

    **PMV function**
    The pmv_ppd function now has been split into two functions: pmv_ppd_iso and pmv_ppd_ashrae.

.. note::
    We have updated all functions to accept Numpy arrays as inputs, allowing you to pass multiple values at once for faster results.
    Single values are still accepted, and the functions will return results as before.
    Additionally, we have synchronized the tests with the R comf package to ensure consistent calculation results across both packages.

    Other improvements include:

    * Enhanced documentation with more examples.
    * Better described the models.
    * Added more tests to ensure calculation accuracy.
    * Implemented input validation to ensure inputs are within model applicability limits.
    * Harmonized input names across all functions.
    * Added surveys to assess thermal comfort to the documentation.
    * Added a detailed section about clothing insulation.

2.10.0 (2024-03-18)
-------------------

* allow n-dimensional arrays for ``pet_steady`` and speedup ``p_sat`` calculation


2.9.1 (2024-01-19)
-------------------

* Fixed error calculation of mass sweating in PET mode, the unit was incorrect

2.9.0 (2024-01-15)
-------------------

.. warning::
    pythermalcomfort 2.9.0 is no longer compatible with Python 3.8

* The PHS model accepts arrays as inputs

2.8.11 (2023-10-26)
-------------------

* wrote more test and improved code

2.8.11 (2023-10-26)
-------------------

* fixed issues with the documentation and sorted the models in alphabetical order

2.8.7 (2023-10-23)
-------------------

* Adaptive ASHRAE now returns a dataclass

2.8.6 (2023-10-09)
-------------------

* re-structured and linted the code

2.8.4 (2023-09-20)
-------------------

* calculation of cooling effect in pmv (standard='ashrae') triggered only when v>0.1 m/s

2.8.3 (2023-09-14)
-------------------

* general improvements in the JOS3 model

2.8.2 (2023-09-04)
-------------------

* general improvements in the JOS3 model
* fixed error when e_max == 0

2.8.1 (2023-07-05)
-------------------

* pythermalcomfort needs Python version > 3.8
* fixed issue in Cooling Effect calculation

2.8.0 (2023-07-03)
-------------------

* allowing the cooling effect to range from 0 to 40
* fixed PHS documentation
* improved JOS3 documentation

2.7.0 (2023-02-16)
-------------------

* changed coefficient of vasodilation in set_tmp() to 120 to match ASHRAE 55 2020 code
* slightly modified value in validation tables

2.6.0 (2023-01-17)
-------------------

* max sweating rate can be passed to two node model
* max skin wettedness can be passed to two node model
* rounding w to two decimals
* use_fans_heatwave function accepts arrays
* fixed typos unit documentation

2.5.4 (2022-10-12)
-------------------

* PHS model accepts all required inputs to be run on a minute by minute basis
* fix error check compliance PHS model

2.5.0 (2022-06-13)
-------------------

* Added the adaptive thermal heat balance (ATHB) model

2.4.0 (2022-06-10)
-------------------

* Added e_pmv model - Adjusted Predicted Mean Votes with Expectancy Factor
* Added a_pmv model - Adaptive Predicted Mean Vote

2.3.0 (2022-06-01)
-------------------

* Added discomfort index

2.2.0 (2022-05-17)
-------------------

* Implemented a better equation to calculate the mean radiant temperature

2.1.1 (2022-05-17)
-------------------

* Fixed how DISC is calculated

2.1.0 (2022-04-20)
-------------------

* Added Physiological Equivalent Temperature (PET) model
* In PMV and PPD function you can specify if occupants has control over airspeed

2.0.2 (2022-04-12)
-------------------

* UTCI accepts lists as inputs

2.0.0 (2022-04-07)
-------------------

.. warning::
    Version 2.0.0 introduces some breaking changes. Now the default behaviour of most of the function is that they return a ``np.nan`` if the inputs are outside the model applicability limits.

    For most functions we are no longer printing ``Warnings``. If you want the function to return a value even if your inputs are outside the model applicability limits then you can set the variable ``limit_input = False``. Please note that you should refrain from doing this.


.. note::
    Starting from Version 2.0.0 of pythermalcomfort now most of the functions (see detailed list below) accept Numpy arrays or lists as inputs. This allows you to write more concise and faster code since we optimized vectorization, where possible using Numba.

* Allowing users to pass Numpy arrays or lists as input to the pmv_ppd, pmv, clo_tout, both adaptive models, utci, set_tmp, two_nodes
* Changed the input variable from return_invalid to limit_input
* Increased speed by using Numba @vectorize decorator
* Changed ASHRAE 55 2020 limits to match new addenda
* Improved documentation

1.11.0 (2022-03-16)
-------------------

* Allowing users to pass a Numpy array as input into the UTCI function
* Numpy is now a requirement of pythermalcomfort
* Improved PMV, JOS-3, and UTCI documentation
* Testing PMV, SET, and solar gains models using online reference tables

1.10.0 (2021-11-15)
-------------------

* Added JOS-3 model

1.9.0 (2021-10-07)
------------------

* Added Normal Effective Temperature (NET)
* Added Apparent Temperature (AT)
* Added Wind Chill Index (WCI)

1.8.0 (2021-09-28)
------------------

* Gagge's two-node model
* Added WBGT equation
* Added Heat index (HI)
* Added humidex index

1.7.1 (2021-09-08)
------------------

* Added ASHRAE equation to calculate the operative temperature

1.7.0 (2021-07-29)
------------------

* Implemented function to calculate the if fans are beneficial during heatwaves
* Fixed error in the SET equation to calculated radiative heat transfer coefficient
* Fixed error in SET definition
* Moved functions optimized with Numba to new file

1.6.2 (2021-07-08)
------------------

* Updated equation clo_dynamic based on ANSI/ASHRAE Addendum f to ANSI/ASHRAE Standard 55-2020
* Fixed import errors in examples

1.6.1 (2021-07-05)
------------------

* optimized UTCI function with Numba

1.6.0 (2021-05-21)
------------------

* (BREAKING CHANGE) moved some of the functions from psychrometrics to utilities
* added equation to calculate body surface area

1.5.2 (2021-05-05)
------------------

* return stress category UTCI

1.5.1 (2021-04-29)
------------------

* optimized phs with Numba

1.5.0 (2021-04-21)
------------------

* added Predicted Heat Strain (PHS) index from ISO 7933:2004

1.4.6 (2021-03-30)
------------------

* changed equation to calculate convective heat transfer coefficient in set_tmp() as per Gagge's 1986
* fixed vasodilation coefficient in set_tmp()
* docs changed term air velocity with air speed and improved documentation
* added new tests for comfort functions

1.3.6 (2021-02-04)
------------------

* fixed error calculation solar_altitude and sharp for supine person in solar_gain

1.3.5 (2021-02-02)
------------------

* not rounding SET temperature when calculating cooling effect

1.3.3 (2020-12-14)
------------------

* added function to calculate sky-vault view fraction

1.3.2 (2020-12-14)
------------------

* replaced input solar_azimuth with sharp in the solar_gain() function
* fixed small error in example pmv calculation

1.3.1 (2020-10-30)
------------------

* Fixed error calculation of cooling effect with elevated air temperatures

1.3.0 (2020-10-19)
------------------

* Changed PMV elevated air speed limit from 0.2 to 0.1 m/s

1.2.3 (2020-09-09)
------------------

* Fixed error in the calculation of erf
* Updated validation table erf

1.2.2 (2020-08-21)
------------------

* Changed default diameter in mean_radiant_tmp
* Improved documentation


1.2.0 (2020-07-29)
------------------

* Significantly improved calculation speed using numba. Wrapped set and pmv functions

1.0.6 (2020-07-24)
------------------

* Minor speed improvement changed math.pow with **
* Added validation PMV validation table from ISO 7730

1.0.4 (2020-07-20)
------------------

* Improved speed calculation of the Cooling Effect
* Bisection has been replaced with Brentq function from scipy

1.0.3 (2020-07-01)
------------------

* Annotated variables in the SET code.

1.0.2 (2020-06-11)
------------------

* Fixed an error in the bisection equation used to calculated Cooling Effect.


1.0.0 (2020-06-09)
------------------

* Major stable release.

0.7.0 (2020-06-09)
------------------

* Added equation to calculate the dynamic clothing insulation

0.6.3 (2020-04-11)
------------------

* Fixed error in calculation adaptive ASHRAE
* Added some examples

0.6.3 (2020-03-17)
------------------

* Renamed function to_calc to t_o
* Fixed error calculation of relative air speed
* renamed input parameter ta to tdb
* Added function to calculate mean radiant temperature from black globe temperature
* Added function to calculate solar gain on people
* Added functions to calculate vapour pressure, wet-bulb temperature, dew point temperature, and psychrometric data from dry bulb temperature and RH
* Added authors
* Added dictionaries with reference clo and met values
* Added function to calculate enthalpy_air

0.5.2 (2020-03-11)
------------------

* Added function to calculate the running mean outdoor temperature

0.5.1 (2020-03-06)
------------------

* There was an error in version 0.4.2 in the calculation of PMV and PPD with elevated air speed, i.e. vr > 0.2 which has been fixed in this version
* Added function to calculate the cooling effect in accordance with ASHRAE

0.4.1 (2020-02-17)
------------------

* Removed compatibility with python 2.7 and 3.5

0.4.0 (2020-02-17)
------------------

* Created adaptive_EN, v_relative, t_clo, vertical_tmp_gradient, ankle_draft functions and wrote tests.
* Added possibility to decide with measuring system to use SI or IP.

0.3.0 (2020-02-13)
------------------

* Created set_tmp, adaptive_ashrae, UTCI functions and wrote tests.
* Added warning to let the user know if inputs entered do not comply with Standards applicability limits.

0.1.0 (2020-02-11)
------------------

* Created pmv, pmv_ppd functions and wrote tests.
* Documented code.

0.0.0 (2020-02-11)
------------------

* First release on PyPI.
