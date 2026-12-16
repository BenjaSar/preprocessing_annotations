"""The shipped room-combine result, pinned (eval/pins/room_combine.json).

Re-combining the shipped run from its stored xmarva predictions runs no model,
so any change in a count is a change in the combine rule, the zone filter or
the scorer. The replay is `slow` (it draws three overlay sets); the pin's own
consistency is checked always, even where the run artifacts are gone.
"""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "eval"))
sys.path.insert(0, str(PROJECT_ROOT / "deploy"))

from combine_rooms import FINAL_DIR, combine_run  # noqa: E402
from combine_step import title_strip_images  # noqa: E402
from release import load_manifest  # noqa: E402

PIN_PATH = PROJECT_ROOT / "eval" / "pins" / "room_combine.json"
VLM_ROOT = PROJECT_ROOT.parent


def load_pin():
    return json.loads(PIN_PATH.read_text())


def _rates(counts, gt):
    precision = counts["tp_boxes"] / counts["boxes"]
    recall = counts["tp_gt"] / gt
    return round(precision, 3), round(recall, 3), round(2 * precision * recall / (precision + recall), 3)


def test_the_pinned_counts_give_the_reported_result():
    """The numbers quoted in the plan and in release.json known_limits."""
    pin = load_pin()
    gt = pin["gt_rooms"]
    assert _rates(pin["counts"]["combined_label"], gt) == (0.891, 0.795, 0.840)
    assert _rates(pin["counts"]["pipeline_label"], gt) == (0.937, 0.611, 0.740)
    assert _rates(pin["counts"]["combined_extent"], gt)[:2] == (0.716, 0.597)


def test_the_pin_is_the_configuration_the_release_runs():
    pin, spec = load_pin(), load_manifest()["room_combine"]
    assert (pin["label"], pin["score_threshold"]) == (spec["label"], spec["score_threshold"])
    assert pin["code_fingerprint"] == load_manifest()["code_fingerprint"]


def test_the_zone_filter_drops_no_real_room():
    zone = load_pin()["zone_filter"]
    assert zone["room_boxes_dropped"] == 0 and zone["non_room_boxes_dropped"] > 0


@pytest.mark.slow
def test_re_combining_the_shipped_run_reproduces_every_pinned_count(tmp_path):
    from room_combine_eval import evaluate
    from preprocessing_annotations.config import RoomGtEvalConfig

    pin = load_pin()
    run = VLM_ROOT / pin["run"]
    predictions_path = VLM_ROOT / pin["predictions"]
    if not run.is_dir() or not predictions_path.is_file():
        pytest.skip("the shipped run or its stored predictions are not present")
    predictions = json.loads(predictions_path.read_text())
    # What the release step sees: xmarva runs on images/ only.
    on_images = {p.name for p in (run / "images").iterdir()}
    predictions = {**predictions, "pages": {k: v for k, v in predictions["pages"].items() if k in on_images}}

    spec = load_manifest()["room_combine"]
    combine_run(run, predictions, pin["label"], pin["score_threshold"], tmp_path / "combined",
                sources=(FINAL_DIR,), require_source=True,
                layout_markers=spec.get("layout_marker_zones", False),
                title_strip_images=title_strip_images(spec, run))
    report = evaluate(tmp_path / "combined", predictions, run / "images", RoomGtEvalConfig().gt_coco_path,
                      pin["label"], pin["score_threshold"], pin["iou"], 300, tmp_path / "eval")

    metrics = report["metrics"]
    for key, expected in pin["counts"].items():
        result, match = key.rsplit("_", 1)
        got = metrics[result][match]
        assert {k: got[k] for k in expected} == expected, key
        assert got["gt"] == pin["gt_rooms"]
    named = report["named_extent"]
    assert {k: named[k] for k in pin["named_extent"]} == pin["named_extent"]
    zone = report["zone_filter"]
    assert {k: zone[k] for k in pin["zone_filter"]} == pin["zone_filter"]
