"""layout_marker_zones: zones over logos and revision/reference tables, for the
room-combine step's xmarva boxes only; the label path's zones are unchanged.

Tokens are real OCR output from the shipped run's STEP 3 annotations
(text and position; only the first and third corners are used by the zone code).
"""

import pytest

from preprocessing_annotations.config import PipelineConfig
from preprocessing_annotations.ingestion.ocr_extractor import (
    MEPTextExtractor,
    TextDetection,
    _is_excluded_token,
    layout_marker_zones,
)


def _det(text, x1, y1, x2, y2):
    return TextDetection([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], text, 0.99)


# Bradley Fair_Avi-on Submittal page000 (2200 x 1700): logo and revision table
# sit next to each other, the MAIL ROOM box [1578, 1235, 1818, 1397] beside them.
BRADLEY_LOGO = [
    _det("Layout Done By", 1835, 1498, 1932, 1513),
    _det("Bluetooth  Lighting Controis", 1793, 1604, 1970, 1618),
]
BRADLEY_REVISIONS = [
    _det("REVISIONS", 2081, 1326, 2117, 1333),
    _det("03/15/21", 2046, 1289, 2075, 1299),
    _det("08/06/21", 2047, 1308, 2074, 1315),
    _det("OWER C REVISION 1", 2083, 1281, 2153, 1288),
    _det("E2.00C", 2060, 1549, 2150, 1573),
]
BRADLEY_MAIL_ROOM = (1578, 1235, 1818, 1397)

# BP-1 Masonic Heights Elementary FLAT page001 (3000 x 4500): the logo's
# "Lighting Controls" line is read as the fragment "hoLighting".
MASONIC_LOGO = [
    _det("ayout Done By:", 2621, 4054, 2656, 4275),
    _det("hoLighting", 2872, 4099, 2899, 4272),
]


def _extractor():
    return MEPTextExtractor(PipelineConfig().ocr)


def _overlaps(zone, box):
    return min(zone[2], box[2]) > max(zone[0], box[0]) and min(zone[3], box[3]) > max(zone[1], box[1])


def _contains(zone, det):
    xs = [p[0] for p in det.bbox]
    ys = [p[1] for p in det.bbox]
    return zone[0] <= min(xs) and zone[1] <= min(ys) and max(xs) <= zone[2] and max(ys) <= zone[3]


# --- the label path is unchanged -------------------------------------------

@pytest.mark.parametrize("text", [d.text for d in BRADLEY_LOGO + BRADLEY_REVISIONS + MASONIC_LOGO[1:]])
def test_layout_text_is_not_an_excluded_label_token(text):
    """Label candidates are filtered by _is_excluded_token; the new phrases never reach it."""
    assert not _is_excluded_token(text)


def test_pipeline_zones_ignore_layout_markers():
    detections = BRADLEY_LOGO + BRADLEY_REVISIONS
    assert _extractor().compute_exclusion_zones(detections, 2200, 1700) == []


# --- positive --------------------------------------------------------------

def test_bradley_logo_and_revision_table_are_separate_zones():
    zones = layout_marker_zones(BRADLEY_LOGO + BRADLEY_REVISIONS, min_cluster_tokens=3)
    assert len(zones) == 2
    logo_zone = next(z for z in zones if _contains(z, BRADLEY_LOGO[0]))
    assert all(_contains(logo_zone, d) for d in BRADLEY_LOGO)
    assert not any(_contains(logo_zone, d) for d in BRADLEY_REVISIONS[:4])


def test_bradley_zones_leave_the_mail_room_alone():
    """A merged logo+revision cluster covered part of the MAIL ROOM (measured)."""
    zones = layout_marker_zones(BRADLEY_LOGO + BRADLEY_REVISIONS, min_cluster_tokens=3)
    assert not any(_overlaps(z, BRADLEY_MAIL_ROOM) for z in zones)


def test_masonic_logo_fragment_widens_the_logo_zone():
    (zone,) = layout_marker_zones(MASONIC_LOGO, min_cluster_tokens=3)
    assert all(_contains(zone, d) for d in MASONIC_LOGO)


def test_one_logo_token_is_enough():
    (zone,) = layout_marker_zones(BRADLEY_LOGO[:1], min_cluster_tokens=3)
    assert _contains(zone, BRADLEY_LOGO[0])


# --- negative / boundary ---------------------------------------------------

def test_logo_fragment_alone_forms_no_zone():
    assert layout_marker_zones(MASONIC_LOGO[1:], min_cluster_tokens=3) == []


@pytest.mark.parametrize("count,zones", [(2, 0), (3, 1)])
def test_table_fields_need_min_cluster_tokens(count, zones):
    fields = BRADLEY_REVISIONS[:count]
    assert len(layout_marker_zones(fields, min_cluster_tokens=3)) == zones


@pytest.mark.parametrize("name", [
    # most frequent room names on the shipped run's 58 pages
    "STORAGE", "TOILET", "CLASSROOM", "CORRIDOR", "CLOSET", "OFFICE", "STAFF TOILET",
    "SCIENCE CLASSROOM", "VESTIBULE", "CUSTODIAL", "JANITOR",
])
def test_room_names_form_no_layout_zone(name):
    rooms = [_det(name, 100 + 40 * i, 100, 180 + 40 * i, 120) for i in range(5)]
    assert layout_marker_zones(rooms, min_cluster_tokens=1) == []


def test_no_detections():
    assert layout_marker_zones([]) == []
