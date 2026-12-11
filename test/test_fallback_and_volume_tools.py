"""SFT readiness 2026-12-04 tools: junk-gate probe, volume batch packing,
fallback room scorer. Synthetic fixtures only; no GPU, no model."""

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from fallback_room_eval import score as score_fallback  # noqa: E402
from junk_gate_probe import allocate, sample, score as score_gate  # noqa: E402
from select_volume_batch import pack  # noqa: E402


# --- junk_gate_probe -------------------------------------------------------

def test_allocate_is_proportional_and_sums_to_size():
    shares = allocate({"a": 300, "b": 100, "c": 0}, 8)
    assert shares == {"a": 6, "b": 2, "c": 0}
    assert sum(allocate({"a": 1, "b": 1, "c": 1}, 2).values()) == 2


def test_allocate_with_nothing_to_sample_gives_zeros():
    assert allocate({"a": 0}, 5) == {"a": 0}
    assert allocate({"a": 10}, 0) == {"a": 0}


def _dataset(root: Path, targets) -> Path:
    dataset = root / "ds"
    (dataset / "images").mkdir(parents=True)
    Image.new("RGB", (200, 100), "white").save(dataset / "images" / "tile.png")
    example = {
        "messages": [{"role": "assistant", "content": [{"type": "text", "text": json.dumps(targets)}]}],
        "metadata": {"image": "images/tile.png", "tile_size": [200, 100], "source_page": "doc_page000.png"},
    }
    (dataset / "train.jsonl").write_text(json.dumps(example) + "\n")
    return dataset


def test_sample_writes_crops_beside_the_probe_never_into_the_dataset(tmp_path):
    targets = [{"room_name": n, "room_type": "OFFICE", "bbox": [10 + 40 * i, 10, 40 + 40 * i, 30]}
               for i, n in enumerate(["OFFICE", "CL", "BATH"])]
    dataset = _dataset(tmp_path, targets)
    before = sorted(p.relative_to(dataset) for p in dataset.rglob("*"))

    report = sample([dataset], 2, tmp_path / "probe")

    assert report["size"] == 2
    assert sorted(p.relative_to(dataset) for p in dataset.rglob("*")) == before
    assert len({item["key"] for item in report["items"]}) == 2
    assert all(Path(item["crop"]).exists() for item in report["items"])


def _rereads(out: Path, verdicts):
    out.mkdir(parents=True, exist_ok=True)
    (out / "rereads.json").write_text(json.dumps({"rereads": [
        {"key": key, "room_name": "X", "reread": "X", "consistent": consistent}
        for key, consistent in verdicts]}))


def test_gate_score_counts_junk_caught_and_real_targets_lost(tmp_path):
    _rereads(tmp_path, [("a", False), ("b", True), ("c", False), ("d", True)])
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps([
        {"key": "a", "label": "junk"}, {"key": "b", "label": "junk"},
        {"key": "c", "label": "clean"}, {"key": "d", "label": "partial"}]))

    result = score_gate(tmp_path, labels)

    assert result["junk_caught"] == 1 and result["junk_caught_rate"] == 0.5
    assert result["non_junk_lost"] == 1 and result["non_junk_lost_rate"] == 0.5


def test_gate_score_refuses_an_unlabelled_target(tmp_path):
    _rereads(tmp_path, [("a", True), ("b", True)])
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps([{"key": "a", "label": "clean"}]))
    with pytest.raises(SystemExit, match="no label"):
        score_gate(tmp_path, labels)


# --- select_volume_batch ---------------------------------------------------

def test_pack_respects_the_page_cap_and_keeps_order():
    pages = {"a": 60, "b": 50, "c": 70, "d": 40}
    assert pack(["a", "b", "c", "d"], pages, 2, 110) == [["a", "b"], ["c", "d"]]


def test_pack_skips_a_pdf_that_fits_nowhere_and_stops_when_full():
    pages = {"big": 100, "x": 30, "y": 30, "z": 5}
    assert pack(["x", "big", "y", "z"], pages, 1, 60) == [["x", "y"]]


# --- fallback_room_eval ----------------------------------------------------

def _gt(tmp_path: Path, size=(100, 100)) -> Path:
    coco = {
        "images": [{"id": 1, "file_name": "doc_page000.png", "width": 100, "height": 100}],
        "annotations": [{"id": 1, "image_id": 1, "segmentation": [[10, 10, 50, 10, 50, 50, 10, 50]]}],
    }
    path = tmp_path / "gt.json"
    path.write_text(json.dumps(coco))
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", size, "white").save(images / "doc_page000.png")
    return path


def _predictions(boxes):
    return {"model": "stub", "pages": {"doc_page000.png": boxes}}


def test_a_matching_room_box_scores_full_extent_and_thresholds_filter(tmp_path):
    coco = _gt(tmp_path)
    predictions = _predictions([
        {"bbox": [10, 10, 50, 50], "label": "room", "score": 0.9},
        {"bbox": [60, 60, 90, 90], "label": "room", "score": 0.2},
        {"bbox": [10, 10, 50, 50], "label": "wall", "score": 0.9},
    ])

    rows = score_fallback(predictions, tmp_path / "images", coco, "room", 0.5, [0.0, 0.5])["rows"]

    assert rows[0]["predictions"] == 2 and rows[0]["extent_recall"] == 1.0 and rows[0]["extent_precision"] == 0.5
    assert rows[1]["predictions"] == 1 and rows[1]["extent_precision"] == 1.0


def test_a_page_rendered_at_another_size_is_refused(tmp_path):
    coco = _gt(tmp_path, size=(200, 200))
    with pytest.raises(SystemExit, match="GT"):
        score_fallback(_predictions([]), tmp_path / "images", coco, "room", 0.5, [0.0])


def test_a_gt_page_without_predictions_is_refused(tmp_path):
    coco = _gt(tmp_path)
    with pytest.raises(SystemExit, match="no predictions"):
        score_fallback({"pages": {}}, tmp_path / "images", coco, "room", 0.5, [0.0])


def test_breakdown_locates_recall_by_iou_size_and_score(tmp_path):
    coco = _gt(tmp_path)  # one GT room, box (10,10)-(50,50), side 40
    predictions = _predictions([
        {"bbox": [10, 10, 50, 40], "label": "room", "score": 0.4},  # IoU .75 with the GT box
        {"bbox": [70, 70, 90, 90], "label": "room", "score": 0.1},  # no overlap
        {"bbox": [10, 10, 50, 50], "label": "wall", "score": 0.9},  # other class, ignored
    ])

    report = score_fallback(predictions, tmp_path / "images", coco, "room", 0.5, [0.0],
                            breakdown_iou=[0.5, 0.8], size_edges=[32, 64])
    result = report["breakdown"]

    assert result["recall_at_iou"] == {"0.5": 1.0, "0.8": 0.0}
    assert [b["gt_rooms"] for b in result["recall_by_size"]] == [0, 1, 0]
    assert result["recall_by_size"][1] == {"side_from": 32, "side_to": 64, "gt_rooms": 1, "recall": 1.0}
    assert result["recall_by_size"][0]["recall"] is None
    assert result["recall_by_document"] == {"doc": {"gt_rooms": 1, "recall": 1.0}}
    assert result["score_quartiles"]["matched_boxes"] == 1
    assert result["score_quartiles"]["unmatched_boxes"] == 1


def test_breakdown_is_absent_unless_asked(tmp_path):
    coco = _gt(tmp_path)
    report = score_fallback(_predictions([]), tmp_path / "images", coco, "room", 0.5, [0.0])
    assert "breakdown" not in report


# --- fallback_room_overlay -------------------------------------------------

from fallback_room_overlay import BOX_MATCHED, BOX_UNMATCHED, GT_MATCHED, render  # noqa: E402


def test_overlay_counts_match_the_scorer_and_draws_matched_colours(tmp_path):
    coco = _gt(tmp_path)  # GT room (10,10)-(50,50) on a 100x100 page
    predictions = _predictions([
        {"bbox": [10, 10, 50, 50], "label": "room", "score": 0.9},  # matched
        {"bbox": [70, 70, 95, 95], "label": "room", "score": 0.8},  # unmatched
        {"bbox": [60, 10, 90, 40], "label": "room", "score": 0.1},  # below threshold: not drawn
        {"bbox": [10, 60, 40, 90], "label": "wall", "score": 0.9},  # other class: not drawn
    ])

    index = render(predictions, tmp_path / "images", coco, "room", 0.5, 0.5, 100, tmp_path / "out")

    assert index["totals"] == {"gt_rooms": 1, "gt_matched": 1, "boxes": 2, "boxes_matched": 1,
                               "recall": 1.0, "precision": 0.5}
    image = Image.open(tmp_path / "out" / index["pages"][0]["png"])
    assert image.getpixel((95, 82)) == BOX_UNMATCHED     # right edge of the unmatched box
    assert image.getpixel((50, 30)) in (GT_MATCHED, BOX_MATCHED)  # shared edge, drawn twice
    assert image.getpixel((75, 25)) == (255, 255, 255)   # below-threshold box left undrawn
    assert image.getpixel((25, 75)) == (255, 255, 255)   # wall box left undrawn
    assert json.loads((tmp_path / "out" / "index.json").read_text()) == index


def test_overlay_marks_a_missed_room_and_scales_to_max_side(tmp_path):
    coco = _gt(tmp_path)
    index = render(_predictions([]), tmp_path / "images", coco, "room", 0.5, 0.0, 50, tmp_path / "out")

    assert index["pages"][0]["recall"] == 0.0 and index["pages"][0]["precision"] is None
    assert Image.open(tmp_path / "out" / index["pages"][0]["png"]).size == (50, 50)


def test_overlay_refuses_a_page_at_another_size(tmp_path):
    coco = _gt(tmp_path, size=(200, 200))
    with pytest.raises(SystemExit, match="GT"):
        render(_predictions([]), tmp_path / "images", coco, "room", 0.5, 0.0, 100, tmp_path / "out")
