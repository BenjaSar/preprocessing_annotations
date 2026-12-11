"""AnnotationPipeline.run() end to end, and the ways it is supposed to refuse.

Why this file exists: until 2026-11-19 no test called run(). Every stage had
its own tests and the chain as a whole had none, so a STEP 7 failure -- the
COCO export raising FileNotFoundError on a project-filesystem path that is
absent wherever the checkout is not beside gt_segmentation/ -- reached a
pinned release and three audits without a single red test. Measured there:
the run exits 1 and writes no coco/ at all.

What is asserted is the ARTIFACT CONTRACT, never room counts. The counts are
the recall band's business (eval/pins/adapter_real_v1_band.json); asserting
them here would create a second, unmanaged pin that drifts against the first.

OCR is stubbed at the seam the pipeline already owns -- the lazily built
`_ocr_extractor` -- so the test needs no PaddleOCR, no GPU and no network,
and runs in CI. The real OCR path is covered by the `slow` test at the
bottom, which is deselected by default (pytest.ini: addopts = -m "not slow").
"""

import json
from pathlib import Path

import fitz
import pytest

from preprocessing_annotations.config import PipelineConfig
from preprocessing_annotations.ingestion.ocr_extractor import RoomCandidate
from preprocessing_annotations.orchestration.pipeline import (
    AnnotationPipeline,
    PipelineError,
)

PAGE_W, PAGE_H = 1700, 2200
ROOMS = (("CLASSROOM", "101"), ("CORRIDOR", "102"), ("TOILET", "103"))

# A room box has to clear two opposite thresholds to reach the export, both
# from RoomFilterConfig (config/config.py): at least min_room_area_px
# (10,000) so the geometric filter does not read it as a text label, and
# below vlm_uncorroborated_area_frac (0.0167 of the page) because a room with
# no independent corroboration is dropped above that. 220x220 on this page is
# 48,400 px2 = 1.29% -- inside both. Sized here rather than left implicit so
# a threshold change breaks this test loudly instead of silently emptying it.
ROOM_SIDE = 220
ROOM_LEFT = 300
ROOM_PITCH = 500


def _room_rect(index: int):
    top = 200 + index * ROOM_PITCH
    return ROOM_LEFT, top, ROOM_SIDE, ROOM_SIDE


def _plan_pdf(path: Path) -> Path:
    """A one-page sheet with drawn rooms and their labels.

    Ink matters: the SFT filter drops boxes that sit on blank paper
    (automation/sft_validator.py's low-ink filter), so a blank page would
    exercise a different path than a real sheet. The strokes are diagonal on
    purpose -- a grid of parallel rules is what _detect_ruled_tables looks
    for, and a room inside a detected table is dropped.
    """
    doc = fitz.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    for index, (name, number) in enumerate(ROOMS):
        x, y, w, h = _room_rect(index)
        page.draw_rect(fitz.Rect(x, y, x + w, y + h), color=(0, 0, 0), width=3)
        page.insert_text((x + 20, y + 40), name, fontsize=16)
        page.insert_text((x + 20, y + 70), number, fontsize=16)
        # Enough ink to clear RoomFilterConfig.min_ink_frac (0.09 of the box
        # darker than ink_binarise_max): a box over blank paper is dropped as
        # a non-drawing placement, which is a different path from the one
        # these tests are here to cover.
        page.draw_rect(
            fitz.Rect(x + 20, y + 100, x + w - 20, y + h - 20),
            color=(0, 0, 0),
            fill=(0, 0, 0),
        )
    doc.save(str(path))
    doc.close()
    return path


def _room_candidates(scale: float):
    """One candidate per drawn room, boxed on the room, not on its label.

    `scale` converts PDF points to the pixels of the page the extractor
    rendered: PDFConfig.dpi decides that raster, and a candidate in point
    space would land somewhere else entirely on the image -- the coordinate
    mismatch that ImageResizer once caused for real (orchestration/
    pipeline.py, the comment above STEP 3).

    Label-sized boxes are rejected by the geometric filter by design, so a
    stub that emitted them would assert nothing about the export.
    """
    candidates = []
    for index, (name, number) in enumerate(ROOMS):
        x, y, w, h = _room_rect(index)
        candidates.append(
            RoomCandidate(
                bbox=(
                    int(x * scale),
                    int(y * scale),
                    int(w * scale),
                    int(h * scale),
                ),
                room_number=number,
                room_name=name,
                confidence=0.95,
                raw_text=f"{name} {number}",
            )
        )
    return candidates


def _raster_scale(img_path) -> float:
    """Pixels per PDF point for the page the extractor actually rendered."""
    from PIL import Image

    with Image.open(img_path) as image:
        return image.size[0] / PAGE_W


class _StubOcr:
    """Stands in for TwoPassOCRExtractor: the four members run() uses.

    Not a mock framework object on purpose -- run() calls these by name and a
    rename should break this test loudly rather than pass against a mock that
    accepts anything.
    """

    class _Inner:
        def compute_exclusion_zones(self, detections, width, height):
            return []

    def __init__(self):
        self.ocr_extractor = self._Inner()
        self.released = 0

    def find_rooms_pass1(self, img_path, extra_detections=None):
        return _room_candidates(_raster_scale(img_path)), []

    def refine_with_vlm(self, img_path, rooms):
        return rooms

    def release_ocr(self):
        self.released += 1


def _pipeline_without_ocr(config: PipelineConfig) -> AnnotationPipeline:
    pipeline = AnnotationPipeline(config)
    pipeline._ocr_extractor = _StubOcr()  # the property's lazy backing field
    return pipeline


def _ocr_only_config() -> PipelineConfig:
    config = PipelineConfig()
    config.use_vlm = False
    # The shipped group map is a project-filesystem artifact beside the
    # checkout (config.py: _PROJECT_ROOT). None is the documented
    # alternative -- "split by document" (export/group_split.py:GroupMap.load)
    # -- and keeps this test independent of where the checkout sits.
    config.export.split_group_map_path = None
    return config


def test_run_writes_every_artifact_a_release_consumes(tmp_path):
    """The whole chain, input to exports, asserted as an artifact contract.

    Each path below is something a downstream consumer reads:
    deploy/release.py postflights post_processing_summary.json and
    pipeline_config.json, export/qwen_sft_exporter.py reads coco/ and
    processed_annotations/, and eval/room_replay.py reads annotations/.
    """
    out = tmp_path / "run"
    pipeline = _pipeline_without_ocr(_ocr_only_config())

    stats = pipeline.run(input_dir=_plan_pdf(tmp_path / "plan.pdf"), output_dir=out)

    assert stats["images_extracted"] == 1
    assert stats["images_annotated"] == 1
    assert not stats.get("images_skipped_silently")

    for relative in (
        "images",
        "annotations",
        "processed_annotations",
        "run_metrics.jsonl",
        "post_processing_summary.json",
        "pipeline_config.json",
        "coco/train.json",
        "coco/val.json",
        "coco/test.json",
        "coverage_report.json",
        "label_studio_import.json",
        "needs_review.json",
    ):
        assert (out / relative).exists(), f"run() did not write {relative}"

    assert list(out.glob("run_manifest_*.json")), "run() wrote no run manifest"


def test_the_exported_coco_is_structurally_valid(tmp_path):
    """Every split parses as COCO and the three splits are disjoint by image.

    Structural only: whether the right rooms are in them is a question for
    the GT harnesses (eval/room_gt_eval.py), not for a synthetic page.
    """
    out = tmp_path / "run"
    _pipeline_without_ocr(_ocr_only_config()).run(
        input_dir=_plan_pdf(tmp_path / "plan.pdf"), output_dir=out
    )

    seen_image_files = []
    for split in ("train", "val", "test"):
        coco = json.loads((out / "coco" / f"{split}.json").read_text())
        assert {"images", "annotations", "categories"} <= set(coco)
        image_ids = {image["id"] for image in coco["images"]}
        category_ids = {category["id"] for category in coco["categories"]}
        for annotation in coco["annotations"]:
            assert annotation["image_id"] in image_ids
            assert annotation["category_id"] in category_ids
            x, y, w, h = annotation["bbox"]
            assert w > 0 and h > 0, "degenerate box exported"
        seen_image_files.extend(image["file_name"] for image in coco["images"])

    assert len(seen_image_files) == len(set(seen_image_files)), "a page is in two splits"


def test_a_page_the_filters_empty_is_reported_not_silently_dropped(tmp_path):
    """A page that survives nothing still leaves a trace.

    This is the behaviour an OCR-only run on a real sheet actually hits: on
    2026-11-18 a 4-page run kept 150 OCR rooms and exported 0, every one of
    them recorded under dropped_page_attribution/.
    """
    out = tmp_path / "run"
    config = _ocr_only_config()
    pipeline = AnnotationPipeline(config)

    class _LabelSizedOcr(_StubOcr):
        def find_rooms_pass1(self, img_path, extra_detections=None):
            return [
                RoomCandidate(
                    bbox=(260, 240, 15, 40),  # a label box: the geometric filter rejects it
                    room_number="101",
                    room_name="CLASSROOM",
                    confidence=0.9,
                    raw_text="CLASSROOM 101",
                )
            ], []

    pipeline._ocr_extractor = _LabelSizedOcr()
    stats = pipeline.run(input_dir=_plan_pdf(tmp_path / "plan.pdf"), output_dir=out)

    assert not stats.get("images_skipped_silently")
    assert list((out / "dropped_page_attribution").glob("*.json")), (
        "a page lost every room and left no attribution record"
    )


def test_an_unsupported_file_type_is_refused(tmp_path):
    bad = tmp_path / "notes.txt"
    bad.write_text("not a floor plan")

    with pytest.raises(PipelineError, match="Unsupported input file type"):
        _pipeline_without_ocr(_ocr_only_config()).run(bad, tmp_path / "run")


def test_a_directory_with_nothing_to_process_is_refused(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(PipelineError, match="No PDF or image files found"):
        _pipeline_without_ocr(_ocr_only_config()).run(empty, tmp_path / "run")


def test_a_missing_input_path_is_refused(tmp_path):
    with pytest.raises(PipelineError, match="Input path does not exist"):
        _pipeline_without_ocr(_ocr_only_config()).run(tmp_path / "nope", tmp_path / "run")


def test_a_failing_vlm_falls_back_to_ocr_rather_than_losing_the_page(tmp_path, monkeypatch):
    """STEP 3's except branch: the page must still get an annotation.

    Without it an image reaches images/ and appears in no downstream step --
    the silent data loss the integrity check at the end of run() reports.
    """
    out = tmp_path / "run"
    config = _ocr_only_config()
    config.use_vlm = True
    pipeline = _pipeline_without_ocr(config)

    def _explode(*args, **kwargs):
        raise RuntimeError("backend died")

    monkeypatch.setattr(pipeline, "_get_vlm_result", _explode)
    monkeypatch.setattr(pipeline, "_release_vlm_before_sam", lambda: None)

    stats = pipeline.run(input_dir=_plan_pdf(tmp_path / "plan.pdf"), output_dir=out)

    assert stats["images_annotated"] == 1
    assert not stats.get("images_skipped_silently")
    annotations = list((out / "annotations").glob("*.json"))
    assert annotations, "the VLM failure lost the page"
    assert json.loads(annotations[0].read_text()).get("rooms") is not None


def test_a_page_whose_post_processing_raises_is_reported_not_lost(tmp_path, monkeypatch):
    """STEP 4's except branch: the page leaves a record and fails the integrity check.

    Before 2026-12-02 the branch only logged: the page got no processed
    annotation, no skipped_pages/ entry and no attribution record, and the
    integrity check still read it as annotated and reported the run clean.
    """
    from preprocessing_annotations.automation.sft_validator import POST_PROCESSING_FAILED
    from preprocessing_annotations.orchestration import pipeline as pipeline_module

    def _explode(*args, **kwargs):
        raise AttributeError("'NoneType' object has no attribute 'strip'")

    monkeypatch.setattr(pipeline_module, "prepare_sft_annotation", _explode)
    out = tmp_path / "run"

    stats = _pipeline_without_ocr(_ocr_only_config()).run(
        input_dir=_plan_pdf(tmp_path / "plan.pdf"), output_dir=out
    )

    assert stats["images_postprocess_failed"] == 1
    assert not list((out / "processed_annotations").glob("*.json"))
    records = [
        json.loads(p.read_text())
        for p in (out / "dropped_page_attribution").glob("*.json")
    ]
    assert len(records) == 1
    assert records[0]["page_reason"] == POST_PROCESSING_FAILED
    assert records[0]["image_file"] in {p.name for p in (out / "images").iterdir()}
    assert "AttributeError" in records[0]["error"]


def _every_room_has_a_window_and_a_door(img_path, rooms_for_detection):
    """Stands in for _detect_object_mappings: YOLO evidence on every room.

    Object detection belongs to preprocessing (detection/yolo_detector.py,
    constructed only by AnnotationPipeline.yolo_object_detector). What it may
    write is the room's attributes and objectDetections -- not its class.
    """
    from preprocessing_annotations.detection.window_detector import (
        ObjectDetectionPass,
        RoomWindowMapping,
        WindowDetection,
        WindowDetectionTier,
    )

    return ObjectDetectionPass(mappings=[
        RoomWindowMapping(
            room_id=room["id"],
            has_windows=True,
            has_door=True,
            window_count=1,
            intersecting_windows=[WindowDetection(
                bbox=tuple(room["bbox"]),
                source_tier=WindowDetectionTier.YOLO,
                metadata={"type": "window"},
            )],
        )
        for room in rooms_for_detection
    ])


def test_detector_evidence_lands_in_attributes_never_in_training_labels(tmp_path, monkeypatch):
    """The SFT target's room_type must be the room's class, not detector output.

    The path exists: SFTAnnotationBuilder.build_room composes `type` through
    taxonomy.add_window_suffix ("CONFERENCE w/ windows") whenever it is given
    a window_mapping (annotation_schema.py), and the Qwen SFT exporter emits
    that `type` verbatim as the trained room_type. It is dormant only because
    no call site passes window_mapping today -- STEP 3 (both paths) and the
    STEP 4 rebuild alike. Measured 2026-12-01 on the five runs the shipped
    adapter trained on: 0 of 2,927 rooms suffixed. A future call site that
    passes it would put detector output into training labels with no error;
    this is the test that would go red.
    """
    from preprocessing_annotations.export.qwen_sft_exporter import export

    out = tmp_path / "run"
    config = _ocr_only_config()
    config.use_yolo_objects = True
    pipeline = _pipeline_without_ocr(config)
    monkeypatch.setattr(pipeline, "_detect_object_mappings", _every_room_has_a_window_and_a_door)

    pipeline.run(input_dir=_plan_pdf(tmp_path / "plan.pdf"), output_dir=out)

    raw = json.loads(next((out / "annotations").glob("*.json")).read_text())
    # The evidence was produced and kept -- in the fields that own it.
    assert raw["objectDetections"], "the detector branch did not run"
    assert any(
        (room.get("coordinates") or {}).get("attributes", {}).get("has_windows")
        for room in raw["roomsRecognized"]
    ), "detector evidence was not recorded on any room"

    # ...and never in a room's class, before or after post-processing.
    for stage in ("annotations", "processed_annotations"):
        for path in (out / stage).glob("*.json"):
            for room in json.loads(path.read_text()).get("roomsRecognized") or []:
                assert " w/ " not in (room.get("type") or ""), f"{stage}: {room.get('type')!r}"

    # ...nor in what the fine-tune would be trained on. The export is asked for
    # the box convention these rooms carry: OCR-only rooms are tagged by their
    # source (annotation_schema.py:_BOX_CONVENTION_BY_SOURCE), and the default
    # SFTDatasetConfig.box_convention would skip every one of them as
    # "wrong_convention", leaving nothing to check. The label path under test
    # -- `type` emitted as `room_type` (qwen_sft_exporter.py:rooms_of) -- is
    # the same for every convention, so this does not weaken the check.
    from preprocessing_annotations.config import SFTDatasetConfig
    from preprocessing_annotations.automation.annotation_schema import box_convention_of

    conventions = {
        (room.get("coordinates") or {}).get("box_convention")
        for path in (out / "processed_annotations").glob("*.json")
        for room in json.loads(path.read_text()).get("roomsRecognized") or []
    }
    assert len(conventions) == 1 and None not in conventions, conventions
    dataset = tmp_path / "sft"
    export(out, dataset, sft_config=SFTDatasetConfig(box_convention=conventions.pop()))
    targets = "".join(
        (dataset / f"{split}.jsonl").read_text()
        for split in ("train", "val", "test")
        if (dataset / f"{split}.jsonl").exists()
    )
    assert "room_type" in targets, "nothing was exported, so the check below would be vacuous"
    assert " w/ " not in targets


@pytest.mark.slow
def test_the_real_ocr_path_runs_end_to_end(tmp_path):
    """Every stage with PaddleOCR actually running, no stub anywhere.

    `slow` (pytest.ini) because it loads the OCR engine: deselected by
    default, and conftest's gpu_run_lock keeps it off a busy host.

    It deliberately does NOT assert that coco/ is written. A synthetic sheet
    is not a floor plan: measured 2026-11-19, real OCR on this page leaves no
    SFT-ready annotation, so export_splits writes nothing ("No SFT-ready
    annotations found for splitting", export/exporters.py) -- the same
    outcome a real OCR-only run produced on a real document. What this test
    pins is that the chain RUNS to the end on the real engine; the export
    contract is pinned by the stubbed tests above, where rooms survive by
    construction.
    """
    out = tmp_path / "run"
    pipeline = AnnotationPipeline(_ocr_only_config())  # no stub: real extractor

    stats = pipeline.run(input_dir=_plan_pdf(tmp_path / "plan.pdf"), output_dir=out)

    assert stats["images_extracted"] == 1
    assert stats["images_annotated"] == 1
    assert not stats.get("images_skipped_silently")
    assert list((out / "annotations").glob("*.json")), "the real OCR path wrote no annotation"
    assert (out / "run_metrics.jsonl").read_text().strip(), "no per-stage metrics written"
    assert (out / "post_processing_summary.json").exists()
