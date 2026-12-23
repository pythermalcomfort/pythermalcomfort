"""Typing of categorical model outputs (#392).

``CategoricalOutput`` is the shared alias of the return-dataclass fields that hold
labels, such as ``UTCI.stress_category``. These tests check that every such field is
annotated with it, and that what the models return at runtime, for scalar and for
array inputs, is one of the types the alias names.
"""

from __future__ import annotations

import types
import typing

import numpy as np
import pytest

from pythermalcomfort import classes_return
from pythermalcomfort.models import (
    discomfort_index,
    heat_index_lu,
    heat_index_rothfusz,
    heat_index_schoen,
    humidex,
    pmv_ppd_ashrae,
    pmv_ppd_iso,
    sports_heat_stress_risk,
    utci,
)
from pythermalcomfort.models.sports_heat_stress_risk import Sports
from pythermalcomfort.utilities import CategoricalOutput, NumericInput

# (return dataclass, categorical field, may the field be None)
CATEGORICAL_FIELDS = [
    (classes_return.DI, "discomfort_condition", False),
    (classes_return.HI, "stress_category", True),
    (classes_return.Humidex, "discomfort", False),
    (classes_return.PMVPPD, "tsv", False),
    (classes_return.PMVPPDAshrae, "tsv", False),
    (classes_return.UTCI, "stress_category", False),
    (classes_return.SportsHeatStressRisk, "recommendation", False),
]

# A scalar call and an array call for every model with a categorical output.
MODEL_CALLS = [
    (discomfort_index, "discomfort_condition", {"tdb": 25, "rh": 50}),
    (heat_index_rothfusz, "stress_category", {"tdb": 30, "rh": 60}),
    (heat_index_schoen, "stress_category", {"tdb": 30, "rh": 60}),
    (humidex, "discomfort", {"tdb": 25, "rh": 50}),
    (
        pmv_ppd_iso,
        "tsv",
        {"tdb": 25, "tr": 25, "vr": 0.1, "rh": 50, "met": 1.2, "clo": 0.5},
    ),
    (
        pmv_ppd_ashrae,
        "tsv",
        {"tdb": 25, "tr": 25, "vr": 0.1, "rh": 50, "met": 1.2, "clo": 0.5},
    ),
    (utci, "stress_category", {"tdb": 25, "tr": 25, "v": 1.0, "rh": 50}),
    (
        sports_heat_stress_risk,
        "recommendation",
        {"tdb": 35, "tr": 35, "rh": 40, "vr": 2.0, "sport": Sports.RUNNING},
    ),
]


def _members(alias: object) -> set[object]:
    """Return the members of a union, with ``list[str]`` reduced to ``list``."""
    return {typing.get_origin(m) or m for m in typing.get_args(alias)}


def _runtime_types(alias: object) -> tuple[type, ...]:
    return tuple(m for m in _members(alias) if isinstance(m, type))


def _field_type(cls: type, name: str) -> object:
    # classes_return imports the aliases under TYPE_CHECKING only, so they are passed
    # in here to resolve the string annotations.
    hints = typing.get_type_hints(
        cls,
        localns={"CategoricalOutput": CategoricalOutput, "NumericInput": NumericInput},
    )
    return hints[name]


def test_alias_covers_scalar_sequence_and_array() -> None:
    assert isinstance(CategoricalOutput, types.UnionType)
    assert _members(CategoricalOutput) == {str, float, list, np.ndarray}


@pytest.mark.parametrize(("cls", "name", "optional"), CATEGORICAL_FIELDS)
def test_categorical_fields_use_the_alias(cls: type, name: str, optional: bool) -> None:
    expected = CategoricalOutput | None if optional else CategoricalOutput
    assert _field_type(cls, name) == expected


@pytest.mark.parametrize(("model", "name", "kwargs"), MODEL_CALLS)
def test_scalar_output_matches_the_alias(model, name: str, kwargs: dict) -> None:
    value = getattr(model(**kwargs), name)
    assert isinstance(value, _runtime_types(CategoricalOutput))
    # one label, whether it comes back as a str or as a 0-d array
    assert np.ndim(value) == 0
    assert isinstance(np.asarray(value, dtype=object).item(), str)


@pytest.mark.parametrize(("model", "name", "kwargs"), MODEL_CALLS)
def test_array_output_matches_the_alias(model, name: str, kwargs: dict) -> None:
    array_kwargs = {**kwargs, "tdb": [kwargs["tdb"], kwargs["tdb"] + 1]}
    value = getattr(model(**array_kwargs), name)
    assert isinstance(value, np.ndarray)
    assert value.shape == (2,)
    assert all(isinstance(label, str) for label in value)


@pytest.mark.parametrize(("model", "name", "kwargs"), MODEL_CALLS)
def test_nan_scalar_output_matches_the_alias(model, name: str, kwargs: dict) -> None:
    """Where no label applies, a scalar call gives a float NaN (or a 0-d array)."""
    value = getattr(model(**{**kwargs, "tdb": np.nan}), name)
    assert isinstance(value, _runtime_types(CategoricalOutput))
    assert np.ndim(value) == 0
    item = np.asarray(value, dtype=object).item()
    assert isinstance(item, float)
    assert np.isnan(item)


@pytest.mark.parametrize(("model", "name", "kwargs"), MODEL_CALLS)
def test_nan_array_output_matches_the_alias(model, name: str, kwargs: dict) -> None:
    value = getattr(model(**{**kwargs, "tdb": [kwargs["tdb"], np.nan]}), name)
    assert isinstance(value, np.ndarray)
    assert value.shape == (2,)
    assert isinstance(value[0], str)
    assert isinstance(value[1], float)
    assert np.isnan(value[1])


def test_heat_index_lu_has_no_category() -> None:
    assert heat_index_lu(tdb=30, rh=60).stress_category is None
