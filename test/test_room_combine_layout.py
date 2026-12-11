"""Layout-marker zones in the room combine (deploy/combine_rooms.py) and the release step
(deploy/combine_step.py): logos and revision/reference tables, from STEP 3's OCR tokens.
Synthetic fixtures; no model, no GPU."""

import json
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "deploy"))
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

from combine_rooms import (  # noqa: E402
    FINAL_DIR, PRE_STEP4_DIR, applied_zones, combine_page, combine_run, layout_zones_for,
)
from combine_step import COMBINE_DIR, INPUT_DIR, INPUT_RECORD_FILE, Detector, run_room_combine  # noqa: E402
from room_combine_eval import evaluate  # noqa: E402,F401  (the scorer imports applied_zones)


def _box(x1, y1, x2, y2, score=0.9, label="room"):
    return {"bbox": [x1, y1, x2, y2], "label": label, "score": score}


def _token(text, x1, y1, x2, y2):
    return {"text": text, "bbox": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], "confidence": 0.99}


LOGO_TOKEN = _token("Layout Done By", 800, 900, 900, 915)   # zone (750, 850, 950, 965)
ROOM = {"id": 1, "name": "OFFICE", "type": "OFFICE",
        "coordinates": {"bbox": [140, 140, 160, 160], "box_convention": "label"}}
ROOM_BOX = _box(100, 100, 200, 200)
LOGO_BOX = _box(780, 880, 920, 940)


def _run(tmp_path, tokens=(LOGO_TOKEN,), step3=True):
    run = tmp_path / "run"
    (run / "images").mkdir(parents=True)
    (run / FINAL_DIR).mkdir()
    (run / PRE_STEP4_DIR).mkdir()
    Image.new("RGB", (1000, 1000), "white").save(run / "images" / "doc_page000.png")
    (run / FINAL_DIR / "doc_page000.json").write_text(json.dumps({
        "image_size": {"width": 1000, "height": 1000}, "exclusion_zones": [],
        "roomsRecognized": [ROOM]}))
    if step3:
        annotation = {"exclusion_zones": []}
        if tokens is not None:
            annotation["ocrTextDetections"] = list(tokens)
        (run / PRE_STEP4_DIR / "doc_page000.json").write_text(json.dumps(annotation))
    return run


PREDICTIONS = {"model": "stub", "pages": {"doc_page000.png": [ROOM_BOX, LOGO_BOX]}}


# --- combine_page ------------------------------------------------------------

def test_a_box_in_a_layout_zone_is_dropped_and_counted_apart():
    page = combine_page([], [ROOM], [ROOM_BOX, LOGO_BOX], layout_zones=[[750, 850, 950, 965]])
    assert page["counts"]["zone_dropped"] == 0 and page["counts"]["layout_zone_dropped"] == 1
    assert page["counts"]["kept"] == 1 and page["unnamed_rooms"] == []
    assert page["rooms"][0]["extent"]["bbox"] == ROOM_BOX["bbox"]


def test_without_layout_zones_the_page_is_what_it_was():
    page = combine_page([], [ROOM], [ROOM_BOX, LOGO_BOX])
    assert page["layout_zones"] is None and page["counts"]["layout_zone_dropped"] == 0
    assert len(page["unnamed_rooms"]) == 1


def test_a_box_both_passes_would_drop_is_counted_once_by_the_saved_zones():
    page = combine_page([[750, 850, 950, 965]], [], [LOGO_BOX], layout_zones=[[750, 850, 950, 965]])
    assert (page["counts"]["zone_dropped"], page["counts"]["layout_zone_dropped"]) == (1, 0)


def test_applied_zones_are_the_saved_then_the_layout_zones():
    assert applied_zones({"exclusion_zones": [[0, 0, 1, 1]], "layout_zones": [[2, 2, 3, 3]]}) == [
        [0, 0, 1, 1], [2, 2, 3, 3]]
    assert applied_zones({"exclusion_zones": None}) == []     # a page combined before layout zones


# --- layout_zones_for --------------------------------------------------------

def test_layout_zones_come_from_the_step3_tokens(tmp_path):
    (zone,) = layout_zones_for(_run(tmp_path), "doc_page000")
    assert zone == [750, 850, 950, 965]


def test_no_tokens_means_no_layout_zones(tmp_path):
    assert layout_zones_for(_run(tmp_path, tokens=None), "doc_page000") is None
    assert layout_zones_for(_run(tmp_path / "b", step3=False), "doc_page000") is None


def test_room_text_alone_makes_no_layout_zone(tmp_path):
    run = _run(tmp_path, tokens=[_token("OFFICE", 140, 140, 160, 160)])
    assert layout_zones_for(run, "doc_page000") == []


# --- combine_run -------------------------------------------------------------

def test_combine_run_applies_layout_zones_only_when_asked(tmp_path):
    run = _run(tmp_path)
    off = combine_run(run, PREDICTIONS, "room", 0.5, tmp_path / "off", sources=(FINAL_DIR,), require_source=True)
    on = combine_run(run, PREDICTIONS, "room", 0.5, tmp_path / "on", sources=(FINAL_DIR,), require_source=True,
                     layout_markers=True)
    assert off["totals"]["layout_zone_dropped"] == 0 and "pages_without_ocr_tokens" not in off
    assert on["totals"]["layout_zone_dropped"] == 1 and on["pages_without_ocr_tokens"] == []
    assert on["totals"]["unnamed_rooms"] == 0 and off["totals"]["unnamed_rooms"] == 1


def test_a_page_without_tokens_is_listed_and_keeps_the_saved_zones(tmp_path):
    run = _run(tmp_path, tokens=None)
    summary = combine_run(run, PREDICTIONS, "room", 0.5, tmp_path / "out", sources=(FINAL_DIR,),
                          require_source=True, layout_markers=True)
    assert summary["pages_without_ocr_tokens"] == ["doc_page000.png"]
    assert summary["totals"]["layout_zone_dropped"] == 0


# --- the release step ----------------------------------------------------------

SPEC = {"detector": {}, "label": "room", "score_threshold": 0.5, "draw_max_side": 200}
DETECTOR = Detector(Path("/py"), Path("/repo"), Path("/repo/c.py"), Path("/repo/w.pth"))


def _stub_predict(seen):
    def predict(spec, detector, images, out_json, log_path):
        seen.append(sorted(p.name for p in images.iterdir()))
        seen.append(images)
        log_path.write_text("")
        out_json.write_text(json.dumps(PREDICTIONS))
        return 0
    return predict


def _passing(spec, detector):
    return {"ok": True}


def test_the_step_stages_rendered_input_and_applies_layout_zones(tmp_path):
    run = _run(tmp_path)
    (run / "pipeline_config.json").write_text(json.dumps({"pdf": {"dpi": 72}}))
    spec = {**SPEC, "input_render": {"pdf_annotations": False}, "layout_marker_zones": True}
    seen = []

    block = run_room_combine(spec, run, DETECTOR, check=_passing, predict=_stub_predict(seen))

    assert block["status"] == "ok", block
    assert seen[0] == ["doc_page000.png"] and seen[1].name == INPUT_DIR
    assert block["input_render"]["pages_by_input"] == {"no_source_pdf": 1}   # no manifest: no PDF to render
    assert block["input_render"]["record"] == INPUT_RECORD_FILE
    assert (run / COMBINE_DIR / INPUT_RECORD_FILE).is_file()
    assert not (run / COMBINE_DIR / INPUT_DIR).exists()                       # staged copies are removed
    assert block["totals"]["layout_zone_dropped"] == 1 and block["pages_without_ocr_tokens"] == []


def test_a_release_without_the_new_settings_reads_the_run_images(tmp_path):
    run = _run(tmp_path)
    seen = []

    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_stub_predict(seen))

    assert seen[1] == run / "images"
    assert block["input_render"] is None and block["pages_without_ocr_tokens"] is None
    assert block["totals"]["layout_zone_dropped"] == 0


def test_a_relative_run_directory_reaches_the_predictor_absolute(tmp_path, monkeypatch):
    """The predictor runs from the detector's repository: a relative path would name nothing there."""
    run = _run(tmp_path)
    monkeypatch.chdir(tmp_path)
    seen = []

    block = run_room_combine(SPEC, Path("run"), DETECTOR, check=_passing, predict=_stub_predict(seen))

    assert block["status"] == "ok" and seen[1].is_absolute() and seen[1] == run.resolve() / "images"


# --- pages set aside by the pipeline -------------------------------------------

def _set_aside_everything(run):
    (run / "skipped_pages").mkdir()
    for image in (run / "images").iterdir():
        image.rename(run / "skipped_pages" / image.name)


def _never_called(*args, **kwargs):
    raise AssertionError("xmarva must not start when no page is left")


def test_a_run_with_every_page_set_aside_does_not_start_xmarva(tmp_path):
    run = _run(tmp_path)
    _set_aside_everything(run)

    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_never_called)

    assert block["status"] == "ok" and block["detector_ran"] is False
    assert block["pages"] == 0 and block["pages_set_aside"] == ["doc_page000.png"]
    assert block["seconds_per_page"] is None
    summary = json.loads((run / COMBINE_DIR / "summary.json").read_text())
    assert summary["pages"] == 0                             # the service's summary route still has its file


def test_a_mixed_run_lists_its_set_aside_pages_and_runs_xmarva(tmp_path):
    run = _run(tmp_path)
    (run / "skipped_pages").mkdir()
    Image.new("RGB", (10, 10), "white").save(run / "skipped_pages" / "doc_page001.png")
    seen = []

    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_stub_predict(seen))

    assert block["detector_ran"] is True and block["pages"] == 1
    assert block["pages_set_aside"] == ["doc_page001.png"]


def test_a_run_without_skipped_pages_lists_none(tmp_path):
    block = run_room_combine(SPEC, _run(tmp_path), DETECTOR, check=_passing, predict=_stub_predict([]))
    assert block["pages_set_aside"] == []


def test_only_non_image_files_in_images_count_as_no_page(tmp_path):
    run = _run(tmp_path)
    _set_aside_everything(run)
    (run / "images" / "notes.txt").write_text("not a page")

    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_never_called)

    assert block["status"] == "ok" and block["detector_ran"] is False


def test_a_run_without_an_images_directory_still_fails(tmp_path):
    run = _run(tmp_path)
    for image in (run / "images").iterdir():
        image.unlink()
    (run / "images").rmdir()

    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_never_called)

    assert block["status"] == "failed" and "images/ is missing" in block["reason"]


def test_the_step_reads_the_image_suffixes_the_predictor_reads():
    import ast
    from combine_step import IMAGE_SUFFIXES

    tree = ast.parse((PROJECT_ROOT / "eval" / "xmarva_predict.py").read_text())
    declared = next(ast.literal_eval(node.value) for node in ast.walk(tree)
                    if isinstance(node, ast.Assign)
                    and any(getattr(t, "id", None) == "IMAGE_SUFFIXES" for t in node.targets))
    assert IMAGE_SUFFIXES == declared
