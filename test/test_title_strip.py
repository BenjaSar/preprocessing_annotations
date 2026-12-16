"""Title-strip zones (deploy/title_strip.py) and their pass in the room combine
(deploy/combine_rooms.py) and the release step (deploy/combine_step.py).
Synthetic pages; no model, no GPU."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "deploy"))
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

from combine_rooms import (  # noqa: E402
    FINAL_DIR, PRE_STEP4_DIR, applied_zones, combine_page, combine_run, title_strip_zones_for,
)
from combine_step import COMBINE_DIR, Detector, run_room_combine, title_strip_images  # noqa: E402
from title_strip import (  # noqa: E402
    FrameLines, field_anchor_zones, find_frame_lines, strip_zones, title_strip_zones,
)
from preprocessing_annotations.automation.sft_validator import TABLE_BORDER_MAX_WIDTH_FRAC  # noqa: E402
from preprocessing_annotations.config import RoomFilterConfig  # noqa: E402
from preprocessing_annotations.ingestion.ocr_extractor import TextDetection  # noqa: E402

SIZE = 1000
INK = RoomFilterConfig().ink_binarise_max
SPAN = int(SIZE * TABLE_BORDER_MAX_WIDTH_FRAC)   # the shortest run that is a frame line
BORDER = (10, 990)                               # sheet border, inside the page edge
TOP_RULE = 120                                   # interior rule under a top title block
TOP_ANCHOR = [400.0, 30.0, 600.0, 90.0]          # a field zone above it


def _c(y):
    """Where a 3-px rule drawn at y (rows y-1..y+1) has its centre: top + height / 2."""
    return y + 0.5


def _page(h_lines=(), v_lines=(), value=0):
    """A white page with a full sheet border and the given full-span interior rules."""
    image = Image.new("L", (SIZE, SIZE), 255)
    draw = ImageDraw.Draw(image)
    lo, hi = BORDER
    for y in (lo, hi, *h_lines):
        draw.rectangle([lo, y - 1, hi, y + 1], fill=value if y not in BORDER else 0)
    for x in (lo, hi, *v_lines):
        draw.rectangle([x - 1, lo, x + 1, hi], fill=value if x not in BORDER else 0)
    return image


def _lines(image):
    return find_frame_lines(np.asarray(image), INK, TABLE_BORDER_MAX_WIDTH_FRAC)


def _strips(image, anchors):
    return strip_zones(_lines(image), SIZE, SIZE, anchors)


# --- frame lines ---------------------------------------------------------------

def test_full_span_rules_are_frame_lines_and_text_strokes_are_not():
    image = _page(h_lines=[TOP_RULE])
    ImageDraw.Draw(image).rectangle([300, 500, 700, 502], fill=0)   # a long stroke, not a frame line
    lines = _lines(image)
    assert lines.horizontal == (_c(10), _c(120), _c(990))
    assert lines.vertical == (_c(10), _c(990))


@pytest.mark.parametrize("length, is_line", [(SPAN, True), (SPAN - 1, False)])
def test_a_line_is_a_frame_line_from_the_border_fraction_of_the_page(length, is_line):
    image = Image.new("L", (SIZE, SIZE), 255)
    ImageDraw.Draw(image).rectangle([50, 500, 50 + length - 1, 502], fill=0)   # clear of the image edge
    assert (_lines(image).horizontal == (_c(501),)) is is_line


def test_a_short_run_touching_the_page_edge_is_not_a_frame_line():
    """Measured on 5 of 612 corpus pages: drawing lines cut off at the image edge (57-89 % of the width)."""
    image = Image.new("L", (SIZE, SIZE), 255)
    ImageDraw.Draw(image).rectangle([0, 500, SPAN - 2, 502], fill=0)
    assert _lines(image).horizontal == ()


@pytest.mark.parametrize("value, is_ink", [(INK, True), (INK + 1, False)])
def test_ink_is_gray_up_to_the_configured_threshold(value, is_ink):
    assert (_c(TOP_RULE) in _lines(_page(h_lines=[TOP_RULE], value=value)).horizontal) is is_ink


# --- strips ----------------------------------------------------------------------

def test_a_top_title_block_gets_the_band_down_to_its_rule():
    assert _strips(_page(h_lines=[TOP_RULE]), [TOP_ANCHOR]) == [[0.0, 0.0, 1000.0, _c(TOP_RULE)]]


def test_each_edge_gets_its_own_band():
    image = _page(h_lines=[880], v_lines=[120, 880])
    assert _strips(image, [[400, 920, 600, 970]]) == [[0.0, _c(880), 1000.0, 1000.0]]   # bottom
    assert _strips(image, [[920, 400, 970, 600]]) == [[_c(880), 0.0, 1000.0, 1000.0]]   # right
    assert _strips(image, [[30, 400, 90, 600]]) == [[0.0, 0.0, _c(120), 1000.0]]        # left


def test_the_thinnest_band_around_an_anchor_wins():
    image = _page(h_lines=[TOP_RULE], v_lines=[300])
    assert _strips(image, [[100, 30, 200, 90]]) == [[0.0, 0.0, 1000.0, _c(TOP_RULE)]]


def test_the_sheet_border_alone_makes_no_strip():
    assert _strips(_page(), [TOP_ANCHOR]) == []


def test_a_band_reaching_the_page_centre_is_not_a_margin():
    assert _strips(_page(h_lines=[600]), [TOP_ANCHOR]) == []


def test_no_anchor_no_strip_and_the_image_is_not_read(tmp_path):
    assert title_strip_zones(tmp_path / "absent.png", []) == []


def test_anchors_sharing_a_strip_give_it_once():
    assert _strips(_page(h_lines=[TOP_RULE]), [TOP_ANCHOR, [700, 30, 800, 90]]) == [
        [0.0, 0.0, 1000.0, _c(TOP_RULE)]]


def test_strip_zones_takes_the_lines_it_is_given():
    lines = FrameLines(horizontal=(10.0, 547.0, 560.0, 3990.0), vertical=())
    assert strip_zones(lines, 3000, 4000, [[2015, 197, 2298, 583 - 100]]) == [[0.0, 0.0, 3000.0, 547.0]]


# --- anchors -----------------------------------------------------------------------

def _det(text, x, y):
    return TextDetection(bbox=[[x, y], [x + 60, y], [x + 60, y + 15], [x, y + 15]], text=text, confidence=0.9)


def test_anchors_are_clusters_of_field_tokens():
    fields = [_det("DATE:", 400, 40), _det("ISSUED FOR BID", 470, 40), _det("E-201.00", 540, 40)]
    (zone,) = field_anchor_zones(fields)
    assert zone[0] < 400 and zone[2] > 600


def test_too_few_field_tokens_or_a_logo_make_no_anchor():
    assert field_anchor_zones([_det("DATE:", 400, 40), _det("ISSUED FOR BID", 470, 40)]) == []
    assert field_anchor_zones([_det("Layout Done By", 400, 40)]) == []


# --- the combine pass ----------------------------------------------------------------

ROOM = {"id": 1, "name": "OFFICE", "type": "OFFICE",
        "coordinates": {"bbox": [440, 440, 460, 460], "box_convention": "label"}}
ROOM_BOX = {"bbox": [300, 300, 600, 600], "label": "room", "score": 0.9}
TITLE_BOX = {"bbox": [650, 20, 900, 110], "label": "room", "score": 0.9}   # an empty title cell
FIELD_TOKENS = [{"text": t, "bbox": [[x, 40], [x + 60, 40], [x + 60, 55], [x, 55]], "confidence": 0.9}
                for t, x in (("DATE:", 400), ("ISSUED FOR BID", 470), ("E-201.00", 540))]
PREDICTIONS = {"model": "stub", "pages": {"doc_page000.png": [ROOM_BOX, TITLE_BOX]}}


def _run(tmp_path, tokens=FIELD_TOKENS, image=True):
    run = tmp_path / "run"
    (run / "images").mkdir(parents=True)
    (run / FINAL_DIR).mkdir()
    (run / PRE_STEP4_DIR).mkdir()
    if image:
        _page(h_lines=[TOP_RULE]).convert("RGB").save(run / "images" / "doc_page000.png")
    (run / FINAL_DIR / "doc_page000.json").write_text(json.dumps({
        "image_size": {"width": SIZE, "height": SIZE}, "exclusion_zones": [], "roomsRecognized": [ROOM]}))
    annotation = {"exclusion_zones": []}
    if tokens is not None:
        annotation["ocrTextDetections"] = list(tokens)
    (run / PRE_STEP4_DIR / "doc_page000.json").write_text(json.dumps(annotation))
    return run


def test_the_strip_pass_drops_a_title_cell_and_counts_it_apart():
    page = combine_page([], [ROOM], [ROOM_BOX, TITLE_BOX], title_strip_zones=[[0, 0, 1000, 120]])
    assert page["counts"]["title_strip_dropped"] == 1 and page["counts"]["kept"] == 1
    assert page["title_strip_zones"] == [[0, 0, 1000, 120]]
    assert page["rooms"][0]["extent"]["bbox"] == ROOM_BOX["bbox"]


def test_without_strips_the_page_keeps_every_box():
    page = combine_page([], [ROOM], [ROOM_BOX, TITLE_BOX])
    assert page["title_strip_zones"] is None and page["counts"]["title_strip_dropped"] == 0
    assert page["counts"]["kept"] == 2


def test_applied_zones_end_with_the_title_strips():
    page = {"exclusion_zones": [[0, 0, 1, 1]], "layout_zones": [[2, 2, 3, 3]], "title_strip_zones": [[4, 4, 5, 5]]}
    assert applied_zones(page) == [[0, 0, 1, 1], [2, 2, 3, 3], [4, 4, 5, 5]]


def test_strips_come_from_the_tokens_and_the_image(tmp_path):
    run = _run(tmp_path)
    assert title_strip_zones_for(run, "doc_page000", run / "images" / "doc_page000.png") == [
        [0.0, 0.0, 1000.0, _c(TOP_RULE)]]


def test_no_tokens_means_no_strips_computed(tmp_path):
    run = _run(tmp_path, tokens=None)
    assert title_strip_zones_for(run, "doc_page000", run / "images" / "doc_page000.png") is None


def test_combine_run_applies_strips_only_when_given_the_images(tmp_path):
    run = _run(tmp_path)
    off = combine_run(run, PREDICTIONS, "room", 0.5, tmp_path / "off")
    on = combine_run(run, PREDICTIONS, "room", 0.5, tmp_path / "on", title_strip_images=run / "images")
    assert off["totals"]["title_strip_dropped"] == 0 and "title_strip_images" not in off
    assert "pages_without_ocr_tokens" not in off
    assert on["totals"]["title_strip_dropped"] == 1 and on["pages_without_ocr_tokens"] == []


def test_a_page_without_tokens_is_listed_not_filtered_in_silence(tmp_path):
    run = _run(tmp_path, tokens=None)
    summary = combine_run(run, PREDICTIONS, "room", 0.5, tmp_path / "out", title_strip_images=run / "images")
    assert summary["pages_without_ocr_tokens"] == ["doc_page000.png"]
    assert summary["totals"]["title_strip_dropped"] == 0


def test_a_missing_image_fails_the_combine(tmp_path):
    run = _run(tmp_path, image=False)
    with pytest.raises(FileNotFoundError):
        combine_run(run, PREDICTIONS, "room", 0.5, tmp_path / "out", title_strip_images=run / "images")


# --- the release step --------------------------------------------------------------------

SPEC = {"detector": {}, "label": "room", "score_threshold": 0.5, "draw_max_side": 200}
DETECTOR = Detector(Path("/py"), Path("/repo"), Path("/repo/c.py"), Path("/repo/w.pth"))


def _predict(spec, detector, images, out_json, log_path):
    log_path.write_text("")
    out_json.write_text(json.dumps(PREDICTIONS))
    return 0


def _passing(spec, detector):
    return {"ok": True}


def test_the_release_finds_strips_on_its_run_images_only_when_declared(tmp_path):
    run = tmp_path / "r"
    assert title_strip_images({**SPEC, "title_strip_zones": True}, run) == run / "images"
    assert title_strip_images(SPEC, run) is None
    assert title_strip_images({**SPEC, "title_strip_zones": False}, run) is None


def test_the_step_applies_strips_when_declared(tmp_path):
    run = _run(tmp_path)
    block = run_room_combine({**SPEC, "title_strip_zones": True}, run, DETECTOR, check=_passing, predict=_predict)
    assert block["status"] == "ok", block
    assert block["totals"]["title_strip_dropped"] == 1
    page = json.loads((run / COMBINE_DIR / "doc_page000.json").read_text())
    assert page["title_strip_zones"] == [[0.0, 0.0, 1000.0, _c(TOP_RULE)]]


def test_a_release_without_the_setting_combines_as_before(tmp_path):
    run = _run(tmp_path)
    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_predict)
    assert block["totals"]["title_strip_dropped"] == 0 and block["totals"]["kept"] == 2
