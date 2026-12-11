"""EXACT_SURFACE_SYNONYMS: whole labels only, through both gates.

The table exists because the keyword gate dropped real room labels that no
taxonomy table placed (plan/sft_readiness_check_2026-12-10_taxonomy_expansion.md).
Its promise is exactness: a synonym admits and types only the whole label,
never a longer one that merely contains it.
"""
import pytest

from preprocessing_annotations.automation.sft_validator import SemanticRoomValidator
from preprocessing_annotations.automation.taxonomy import (
    EXACT_SURFACE_SYNONYMS,
    VALID_TYPES,
    resolve_mandatory,
)


def _kept(name: str) -> bool:
    room = {"name": name, "bbox": [0, 0, 120, 40], "source": "ocr_only"}
    return bool(SemanticRoomValidator().filter_rooms([room]))


@pytest.mark.parametrize("label,expected", sorted(EXACT_SURFACE_SYNONYMS.items()))
def test_each_synonym_passes_the_gate_and_resolves(label, expected):
    assert expected in VALID_TYPES
    assert _kept(label)
    assert resolve_mandatory(label) == expected
    assert resolve_mandatory(label.lower()) == expected


@pytest.mark.parametrize("label", ["WATER TREATMENT", "EXAM 104", "BOUTIQUE 2", "TREATMENT PLANT"])
def test_a_longer_label_is_not_captured(label):
    assert not _kept(label)
    assert resolve_mandatory(label) is None
