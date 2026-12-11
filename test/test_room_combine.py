"""deploy/combine_rooms.py (the rule the release runs) + eval/room_combine_eval.py:
pipeline names + xmarva extents. Synthetic fixtures only; no GPU, no model."""

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
sys.path.insert(0, str(Path(__file__).parent.parent / "deploy"))

from combine_rooms import (  # noqa: E402
    FINAL_DIR, combine_page, combine_run, in_exclusion_zone, page_inputs, split_by_zones,
)
from room_combine_eval import RESULTS, detection_metrics, evaluate, filter_metrics  # noqa: E402
from room_gt_eval import LocalizationScore  # noqa: E402


def _box(x1, y1, x2, y2, score=0.9, label="room"):
    return {"bbox": [x1, y1, x2, y2], "label": label, "score": score}


def _room(name, label_bbox, rid=1):
    return {"id": rid, "name": name, "type": "OFFICE",
            "coordinates": {"bbox": label_bbox, "box_convention": "label"}}


def _annotation(rooms, zones):
    return {"roomsRecognized": rooms, "exclusion_zones": zones}


def _combine(rooms, zones, boxes):
    return combine_page(zones, rooms, boxes)


# --- zone filter: the pipeline's FIX-9 rule ---------------------------------

@pytest.mark.parametrize("bbox, zones, expected", [
    ([10, 10, 20, 20], [[0, 0, 30, 30]], True),      # centre inside
    ([30, 0, 40, 10], [[0, 0, 30, 10]], False),      # touches the edge only: no overlap area
    ([25, 0, 35, 10], [[0, 0, 30, 10]], True),       # centre (30,5) on the zone edge: inclusive
    ([0, 0, 100, 100], [[0, 0, 60, 10]], True),      # zone mostly inside the box (> zone frac)
    ([0, 0, 100, 100], [[90, 90, 200, 200]], False),  # small overlap both ways
    ([5, 5, 5, 20], [[0, 0, 30, 30]], False),         # zero-width box is never "in" a zone
])
def test_in_exclusion_zone_follows_the_pipeline_rule(bbox, zones, expected):
    assert in_exclusion_zone(bbox, zones) is expected


def test_overlap_above_the_box_fraction_drops_a_box_whose_centre_is_outside():
    # box 0..10 x 0..10; zone covers x 6..20 -> 40% of the box, centre (5,5) outside
    assert in_exclusion_zone([0, 0, 10, 10], [[6, 0, 20, 10]]) is True


def test_no_zones_keeps_everything():
    boxes = [_box(0, 0, 10, 10)]
    assert split_by_zones(boxes, None) == (boxes, [])
    assert split_by_zones(boxes, []) == (boxes, [])


# --- combine_page -----------------------------------------------------------

def test_a_room_takes_the_box_around_its_label_and_keeps_its_label_box():
    page = _combine([_room("OFFICE 1", [18, 18, 22, 22])], [], [_box(10, 10, 30, 30, 0.8)])

    assert page["rooms"][0]["extent"] == {"bbox": [10, 10, 30, 30], "score": 0.8, "source": "xmarva"}
    assert page["rooms"][0]["label_bbox"] == [18, 18, 22, 22]
    assert page["unnamed_rooms"] == []


def test_a_box_holding_two_labels_names_neither_but_stays_as_an_unnamed_room():
    rooms = [_room("A", [12, 12, 14, 14], 1), _room("B", [26, 26, 28, 28], 2)]
    page = _combine(rooms, [], [_box(10, 10, 30, 30)])

    assert [r["extent"] for r in page["rooms"]] == [None, None]
    assert page["unnamed_rooms"] == [{"bbox": [10, 10, 30, 30], "score": 0.9, "source": "xmarva", "labels_inside": 2}]


def test_the_smallest_containing_box_names_the_room_and_the_outer_one_stays_unnamed():
    page = _combine([_room("CL", [19, 19, 21, 21])], [], [_box(0, 0, 100, 100), _box(15, 15, 25, 25)])

    assert page["rooms"][0]["extent"]["bbox"] == [15, 15, 25, 25]
    assert [(r["bbox"], r["labels_inside"]) for r in page["unnamed_rooms"]] == [([0, 0, 100, 100], 1)]


def test_every_kept_box_is_emitted_exactly_once():
    rooms = [_room("A", [12, 12, 14, 14], 1), _room("B", [62, 62, 64, 64], 2)]
    boxes = [_box(10, 10, 20, 20), _box(60, 60, 70, 70), _box(80, 80, 90, 90), _box(0, 0, 100, 100)]
    page = _combine(rooms, [], boxes)
    emitted = [r["extent"]["bbox"] for r in page["rooms"] if r["extent"]] + [r["bbox"] for r in page["unnamed_rooms"]]
    assert sorted(emitted) == sorted(b["bbox"] for b in boxes)


def test_a_box_without_any_label_becomes_an_unnamed_room():
    page = _combine([], [], [_box(50, 50, 80, 80, 0.7)])
    assert page["unnamed_rooms"] == [{"bbox": [50, 50, 80, 80], "score": 0.7, "source": "xmarva", "labels_inside": 0}]


def test_a_box_in_an_exclusion_zone_is_dropped_before_attaching():
    page = _combine([_room("LOGO?", [18, 18, 22, 22])], [[0, 0, 40, 40]], [_box(10, 10, 30, 30)])

    assert page["rooms"][0]["extent"] is None and page["unnamed_rooms"] == []
    assert page["counts"]["zone_dropped"] == 1 and page["counts"]["kept"] == 0


def test_unknown_zones_leave_the_page_unfiltered_and_say_so():
    page = _combine([], None, [_box(10, 10, 30, 30)])
    assert page["exclusion_zones"] is None and len(page["unnamed_rooms"]) == 1


def test_page_inputs_prefer_final_rooms_then_zones_only_then_nothing(tmp_path):
    (tmp_path / "processed_annotations").mkdir()
    (tmp_path / "annotations").mkdir()
    (tmp_path / "processed_annotations" / "a.json").write_text(json.dumps(_annotation([_room("X", [0, 0, 1, 1])], [[1, 1, 2, 2]])))
    (tmp_path / "annotations" / "b.json").write_text(json.dumps(_annotation([_room("PRE", [0, 0, 1, 1])], [[3, 3, 4, 4]])))

    assert page_inputs(tmp_path, "a")[0:2] == ("processed_annotations", [[1, 1, 2, 2]])
    assert page_inputs(tmp_path, "b") == ("annotations", [[3, 3, 4, 4]], [])   # pre-STEP-4 rooms not used
    assert page_inputs(tmp_path, "c") == (None, None, [])


# --- combine_run + evaluate -------------------------------------------------

def _run(tmp_path: Path):
    run = tmp_path / "run"
    (run / "processed_annotations").mkdir(parents=True)
    (run / "processed_annotations" / "doc_page000.json").write_text(json.dumps(
        _annotation([_room("OFFICE", [28, 28, 32, 32])], [[80, 0, 100, 20]])))
    images = tmp_path / "images"
    images.mkdir()
    for name in ("doc_page000.png", "doc_page001.png"):
        Image.new("RGB", (100, 100), "white").save(images / name)
    coco = tmp_path / "gt.json"
    coco.write_text(json.dumps({
        "images": [{"id": 1, "file_name": "doc_page000.png", "width": 100, "height": 100}],
        "annotations": [{"id": 1, "image_id": 1, "segmentation": [[10, 10, 50, 10, 50, 50, 10, 50]]}]}))
    predictions = {"model": "stub", "pages": {
        "doc_page000.png": [_box(10, 10, 50, 50), _box(82, 2, 98, 18), _box(60, 60, 70, 70, 0.2)],
        "doc_page001.png": [_box(10, 10, 20, 20)],  # skipped page: no annotation, no GT
    }}
    return run, images, coco, predictions


def test_combine_run_writes_one_file_per_page_and_lists_unannotated_pages(tmp_path):
    run, _, _, predictions = _run(tmp_path)
    before = sorted(p.relative_to(run) for p in run.rglob("*"))

    summary = combine_run(run, predictions, "room", 0.5, tmp_path / "combined")

    assert sorted(p.relative_to(run) for p in run.rglob("*")) == before
    assert summary["pages_by_zones_source"] == {"processed_annotations": 1, "None": 1}
    assert summary["totals"]["zone_dropped"] == 1 and summary["totals"]["rooms_with_extent"] == 1
    assert (tmp_path / "combined" / "doc_page000.json").exists()
    assert "pages_not_combined" not in summary   # the eval output keeps its measured shape


def test_the_release_scope_combines_only_final_pages_and_lists_the_rest(tmp_path):
    run, _, _, predictions = _run(tmp_path)

    summary = combine_run(run, predictions, "room", 0.5, tmp_path / "combined",
                          sources=(FINAL_DIR,), require_source=True)

    assert summary["pages"] == 1 and summary["pages_not_combined"] == ["doc_page001.png"]
    assert summary["pages_by_zones_source"] == {"processed_annotations": 1}
    assert not (tmp_path / "combined" / "doc_page001.json").exists()


def test_an_unknown_annotation_source_is_refused(tmp_path):
    run, _, _, predictions = _run(tmp_path)
    with pytest.raises(ValueError, match="unknown annotation source"):
        combine_run(run, predictions, "room", 0.5, tmp_path / "combined", sources=("elsewhere",))


def test_evaluate_scores_three_results_and_draws_each(tmp_path):
    run, images, coco, predictions = _run(tmp_path)
    combine_run(run, predictions, "room", 0.5, tmp_path / "combined")

    report = evaluate(tmp_path / "combined", predictions, images, coco, "room", 0.5, 0.5, 100, tmp_path / "out")
    results = report["results"]

    assert results["pipeline"]["label_recall"] == 1.0           # label centre inside the GT room
    assert results["xmarva"]["predictions"] == 1                 # zone box dropped, low score cut
    assert results["combined"]["extent_recall"] == 1.0 and results["combined"]["extent_precision"] == 1.0
    assert report["metrics"]["pipeline"]["extent"] is None            # label boxes are not extents
    assert report["metrics"]["combined"]["extent"]["fp_boxes"] == 0
    assert report["zone_filter"] == {"room_boxes": 1, "room_boxes_dropped": 0, "non_room_boxes": 1,
                                     "non_room_boxes_dropped": 1, "fpr": 0.0, "tpr": 1.0}
    assert report["named_extent"] == {"named_rooms_with_extent": 1, "extent_on_own_gt_room": 1,
                                      "gt_rooms_named_and_extended": 1, "gt_rooms": 1}
    for result in RESULTS:
        assert (tmp_path / "out" / result / "doc_page000.png").exists()
    assert not (tmp_path / "out" / "pipeline" / "doc_page001.png").exists()  # no GT, not scored


def test_evaluate_refuses_a_gt_page_missing_from_the_combination(tmp_path):
    run, images, coco, predictions = _run(tmp_path)
    (tmp_path / "combined").mkdir()
    with pytest.raises(SystemExit, match="not in the combination"):
        evaluate(tmp_path / "combined", predictions, images, coco, "room", 0.5, 0.5, 100, tmp_path / "out")


# --- metrics ----------------------------------------------------------------

def test_detection_metrics_count_tp_fp_fn_and_derive_the_rates():
    score = LocalizationScore(predictions=10, predictions_center_in_gt=8, predictions_iou_match=6,
                              gt_rooms=20, gt_rooms_located=9, gt_rooms_iou_matched=5)
    m = detection_metrics(score, score, pages=2)

    assert (m["extent"]["tp_boxes"], m["extent"]["fp_boxes"], m["extent"]["tp_gt"], m["extent"]["fn_gt"]) == (6, 4, 5, 15)
    assert m["extent"]["precision"] == 0.6 and m["extent"]["recall"] == 0.25
    assert m["extent"]["f1"] == pytest.approx(2 * 0.6 * 0.25 / 0.85)
    assert m["extent"]["fdr"] == pytest.approx(0.4) and m["extent"]["fp_per_page"] == 2.0
    assert m["label"]["precision"] == 0.8 and m["label"]["fnr"] == pytest.approx(0.55)


def test_metrics_with_nothing_to_count_are_none_not_a_division_error():
    m = detection_metrics(LocalizationScore(), LocalizationScore(), pages=0)
    assert m["extent"]["precision"] is None and m["extent"]["f1"] is None and m["extent"]["fp_per_page"] is None
    assert filter_metrics(0, 0, 0, 0)["fpr"] is None and filter_metrics(0, 0, 0, 0)["tpr"] is None


def test_filter_metrics_fpr_is_real_rooms_dropped_tpr_is_junk_dropped():
    f = filter_metrics(dropped_room=2, room_boxes=100, dropped_other=30, other_boxes=60)
    assert f["fpr"] == 0.02 and f["tpr"] == 0.5


def test_a_named_room_without_extent_counts_for_label_but_not_for_extent(tmp_path):
    run, images, coco, predictions = _run(tmp_path)
    rooms = [_room("OFFICE", [28, 28, 32, 32], 1), _room("CL", [44, 44, 46, 46], 2)]  # CL: no box of its own
    predictions["pages"]["doc_page000.png"] = [_box(20, 20, 40, 40)]
    (run / "processed_annotations" / "doc_page000.json").write_text(json.dumps(_annotation(rooms, [])))
    combine_run(run, predictions, "room", 0.5, tmp_path / "combined")

    metrics = evaluate(tmp_path / "combined", predictions, images, coco, "room", 0.5, 0.5, 100, tmp_path / "out")["metrics"]

    assert metrics["combined"]["extent"]["boxes"] == 1   # OFFICE's extent only
    assert metrics["combined"]["label"]["boxes"] == 2    # + CL by its label box
