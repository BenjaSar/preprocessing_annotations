"""A room whose name keys hold an explicit None is read as nameless, never crashes.

The merge and the VLM path can store ``room_name``/``name`` as None. Before
2026-12-02 ``room.get("room_name") or room.get("name", "")`` returned that
None and the next ``.strip()``/``.upper()`` raised AttributeError, which
STEP 4's except turned into a silently lost page.
"""

import pytest

from preprocessing_annotations.automation.sft_validator import (
    POST_PROCESSING_FAILED,
    SemanticRoomValidator,
    failed_page_record,
    filter_by_confidence,
    validate_for_sft,
)

NAMELESS = [
    {"room_name": None, "name": None},
    {"room_name": None},
    {"name": None},
    {},
]


def _room(names, **extra):
    return {"bbox": [100, 100, 200, 200], **names, **extra}


@pytest.mark.parametrize("names", NAMELESS)
def test_validate_for_sft_reports_a_nameless_room_as_invalid(names):
    is_valid, checks = validate_for_sft(_room(names))

    assert checks["has_name"] is False
    assert is_valid is False


@pytest.mark.parametrize("names", NAMELESS)
def test_filter_rooms_drops_a_nameless_room(names):
    assert SemanticRoomValidator().filter_rooms([_room(names)]) == []


@pytest.mark.parametrize("names", NAMELESS)
def test_filter_by_confidence_judges_a_nameless_ocr_room_by_the_strict_threshold(names):
    low = _room(names, confidence=0.6)
    high = _room(names, confidence=0.9)

    assert filter_by_confidence([low, high], min_confidence=0.85, keyword_min_confidence=0.5) == [high]


def test_the_vlm_name_wins_over_the_ocr_name_when_both_are_set():
    is_valid, checks = validate_for_sft(_room({"room_name": "OFFICE", "name": None}))

    assert checks["has_name"] is True


def test_failed_page_record_names_the_page_the_reason_and_the_error():
    record = failed_page_record("doc_page003.png", AttributeError("boom"))

    assert record == {
        "image_file": "doc_page003.png",
        "page_reason": POST_PROCESSING_FAILED,
        "error": "AttributeError: boom",
    }
