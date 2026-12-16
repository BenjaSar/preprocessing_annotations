"""deploy/combine_step.py and its wiring in deploy/release.py.

The detector is stubbed: `predict` writes a recorded predictions file, and the
detector check is either stubbed or pointed at files made here. No model, no
GPU. The real detector runs only in the `slow` test at the end.
"""

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "deploy"))

import combine_step  # noqa: E402
import release as release_module  # noqa: E402
from combine_step import (  # noqa: E402
    COMBINE_DIR, DETECTOR_LOG, OVERVIEW_DIR, PARTIAL_SUFFIX, PREDICTIONS_FILE,
    STATUS_FAILED, STATUS_OK, STATUS_SKIPPED, Detector, check_detector, resolve_detector,
    run_room_combine,
)
from file_digest import digest  # noqa: E402

SPEC = {
    "detector": {
        "root": "unused", "python": "env/bin/python", "repo": "repo",
        "config": "configs/c.py", "checkpoint": "weights/w.pth",
        "digests": {}, "versions": {"torch": "2.1.2+cpu"}, "device": "cpu",
        "cfg_options": ["model.test_cfg.rcnn.max_per_img=400"],
    },
    "label": "room",
    "score_threshold": 0.5,
    "draw_max_side": 200,
}
DETECTOR = Detector(Path("/py"), Path("/repo"), Path("/repo/c.py"), Path("/repo/w.pth"))


def _passing(spec, detector):
    return {"ok": True}


def _box(x1, y1, x2, y2, score=0.9, label="room"):
    return {"bbox": [x1, y1, x2, y2], "label": label, "score": score}


def _run(tmp_path, size=(100, 100), recorded_size=None):
    """An accepted run: one annotated page, one page image without annotation."""
    run = tmp_path / "run"
    (run / "images").mkdir(parents=True)
    (run / "processed_annotations").mkdir()
    for name in ("doc_page000.png", "doc_page001.png"):
        Image.new("RGB", size, "white").save(run / "images" / name)
    width, height = recorded_size or size
    (run / "processed_annotations" / "doc_page000.json").write_text(json.dumps({
        "image_size": {"width": width, "height": height},
        "exclusion_zones": [[80, 0, 100, 20]],
        "roomsRecognized": [{"id": 1, "name": "OFFICE", "type": "OFFICE",
                             "coordinates": {"bbox": [28, 28, 32, 32], "box_convention": "label"}}],
    }))
    return run


PAGES = {
    "doc_page000.png": [_box(10, 10, 50, 50), _box(82, 2, 98, 18), _box(60, 60, 70, 70, 0.2),
                        _box(55, 55, 75, 75, 0.95, "wall")],
    "doc_page001.png": [_box(10, 10, 20, 20)],
}


def _predict(pages=PAGES, exit_code=0, calls=None):
    def predict(spec, detector, images, out_json, log_path):
        if calls is not None:
            calls.append({"images": images, "out_json": out_json, "log_path": log_path})
        log_path.write_text("doc_page000.png: 4 boxes, 1.0s\n")
        if exit_code == 0:
            out_json.write_text(json.dumps({"model": "stub", "cfg_options": {}, "seconds_per_page": 1.0,
                                            "pages": pages}))
        return exit_code
    return predict


# --- the step ------------------------------------------------------------------

def test_an_accepted_run_gets_combined_rooms_pictures_and_an_ok_block(tmp_path):
    run = _run(tmp_path)
    calls = []

    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_predict(calls=calls))

    out = run / COMBINE_DIR
    assert block["status"] == STATUS_OK and block["output"] == COMBINE_DIR
    assert calls[0]["images"] == run / "images"
    page = json.loads((out / "doc_page000.json").read_text())
    assert page["rooms"][0]["extent"]["bbox"] == [10, 10, 50, 50]          # named, xmarva extent
    assert page["counts"]["zone_dropped"] == 1                              # FIX-9 zone
    assert block["pages"] == 1 and block["pages_not_combined"] == ["doc_page001.png"]
    assert (out / OVERVIEW_DIR / "doc_page000.png").is_file()
    assert block["pictures"] == {"drawn": 1, "failed": 0, "first_error": None}
    assert (out / PREDICTIONS_FILE).is_file() and (out / DETECTOR_LOG).is_file()
    assert not (run / f"{COMBINE_DIR}{PARTIAL_SUFFIX}").exists()


def test_the_step_never_writes_the_pipelines_own_output(tmp_path):
    run = _run(tmp_path)
    before = {p: p.read_bytes() for p in (run / "processed_annotations").rglob("*") if p.is_file()}

    run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_predict())

    assert {p: p.read_bytes() for p in (run / "processed_annotations").rglob("*") if p.is_file()} == before


def test_only_room_boxes_at_or_above_the_threshold_are_used(tmp_path):
    run = _run(tmp_path)
    pages = {"doc_page000.png": [_box(10, 10, 50, 50, 0.5), _box(60, 60, 70, 70, 0.4999),
                                 _box(55, 55, 75, 75, 0.99, "wall")]}

    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_predict(pages))

    assert block["totals"]["xmarva_boxes"] == 1 and block["totals"]["rooms_with_extent"] == 1


def test_a_page_with_no_boxes_still_gets_its_file(tmp_path):
    run = _run(tmp_path)

    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_predict({"doc_page000.png": []}))

    page = json.loads((run / COMBINE_DIR / "doc_page000.json").read_text())
    assert block["status"] == STATUS_OK
    assert page["rooms"][0]["extent"] is None and page["unnamed_rooms"] == []


def test_a_run_again_replaces_the_earlier_result(tmp_path):
    run = _run(tmp_path)
    (run / COMBINE_DIR).mkdir()
    (run / COMBINE_DIR / "stale.json").write_text("{}")

    run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_predict())

    assert not (run / COMBINE_DIR / "stale.json").exists()


def test_an_unusable_detector_fails_the_step_before_anything_runs(tmp_path):
    run = _run(tmp_path)
    calls = []

    block = run_room_combine(SPEC, run, DETECTOR, check=lambda s, d: {"ok": False, "why": "x"},
                             predict=_predict(calls=calls))

    assert block["status"] == STATUS_FAILED and block["detector"] == {"ok": False, "why": "x"}
    assert calls == [] and not (run / COMBINE_DIR).exists()


def test_a_detector_that_exits_non_zero_leaves_no_partial_files_and_says_why(tmp_path):
    run = _run(tmp_path)

    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_predict(exit_code=3))

    assert block["status"] == STATUS_FAILED and "exited 3" in block["reason"]
    assert "doc_page000.png" in block["detector_log_tail"]
    assert not (run / COMBINE_DIR).exists() and not (run / f"{COMBINE_DIR}{PARTIAL_SUFFIX}").exists()


def test_a_failure_removes_an_earlier_result_that_would_contradict_the_verdict(tmp_path):
    run = _run(tmp_path)
    (run / COMBINE_DIR).mkdir()

    run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_predict(exit_code=1))

    assert not (run / COMBINE_DIR).exists()


def test_an_annotation_in_another_pixel_space_is_refused(tmp_path):
    run = _run(tmp_path, size=(100, 100), recorded_size=(200, 200))

    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_predict())

    assert block["status"] == STATUS_FAILED and "image_size" in block["reason"]
    assert not (run / COMBINE_DIR).exists()


def test_a_run_without_images_fails_the_step(tmp_path):
    run = tmp_path / "run"
    run.mkdir()

    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_predict())

    assert block["status"] == STATUS_FAILED and "images/" in block["reason"]


def test_a_picture_that_fails_is_counted_and_the_data_is_kept(tmp_path, monkeypatch):
    import box_drawing

    run = _run(tmp_path)

    def broken(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(box_drawing, "draw_combined_page", broken)

    block = run_room_combine(SPEC, run, DETECTOR, check=_passing, predict=_predict())

    assert block["status"] == STATUS_OK and (run / COMBINE_DIR / "doc_page000.json").is_file()
    assert block["pictures"]["failed"] == 1 and "disk full" in block["pictures"]["first_error"]


# --- the detector check --------------------------------------------------------

def _detector_on_disk(tmp_path):
    repo = tmp_path / "repo"
    (repo / "weights").mkdir(parents=True)
    (repo / "weights" / "w.pth").write_bytes(b"weights")
    python = tmp_path / "env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    spec = json.loads(json.dumps(SPEC))
    spec["detector"]["digests"] = {"weights/w.pth": digest(repo / "weights" / "w.pth")}
    return spec, Detector(python, repo, repo / "configs" / "c.py", repo / "weights" / "w.pth")


def test_the_pinned_detector_passes_its_check(tmp_path):
    spec, detector = _detector_on_disk(tmp_path)
    verdict = check_detector(spec, detector, versions=lambda python: {"torch": "2.1.2+cpu"})
    assert verdict["ok"]


def test_different_weights_fail_the_check(tmp_path):
    spec, detector = _detector_on_disk(tmp_path)
    (detector.repo / "weights" / "w.pth").write_bytes(b"retrained")
    verdict = check_detector(spec, detector, versions=lambda python: {"torch": "2.1.2+cpu"})
    assert not verdict["ok"] and verdict["files"][0]["status"] == "wrong_content"


def test_missing_weights_fail_the_check_and_name_the_path(tmp_path):
    spec, detector = _detector_on_disk(tmp_path)
    (detector.repo / "weights" / "w.pth").unlink()
    verdict = check_detector(spec, detector, versions=lambda python: {"torch": "2.1.2+cpu"})
    assert not verdict["ok"] and verdict["files"][0] == {
        "file": str(detector.repo / "weights" / "w.pth"), "status": "missing",
        "expected": spec["detector"]["digests"]["weights/w.pth"]}


def test_another_library_version_fails_the_check(tmp_path):
    spec, detector = _detector_on_disk(tmp_path)
    verdict = check_detector(spec, detector, versions=lambda python: {"torch": "2.4.0"})
    assert not verdict["ok"] and verdict["versions"]["torch"]["actual"] == "2.4.0"


def test_a_missing_interpreter_fails_the_check_without_running_it(tmp_path):
    spec, detector = _detector_on_disk(tmp_path)
    detector.python.unlink()
    ran = []
    verdict = check_detector(spec, detector, versions=lambda python: ran.append(python) or {})
    assert not verdict["ok"] and ran == [] and verdict["python"]["exists"] is False


def test_an_interpreter_that_cannot_import_the_libraries_reports_why(tmp_path):
    spec, detector = _detector_on_disk(tmp_path)
    detector.python.write_text("#!/bin/sh\necho 'No module named mmdet' >&2\nexit 1\n")
    detector.python.chmod(0o755)
    verdict = check_detector(spec, detector)
    assert not verdict["ok"] and "No module named mmdet" in verdict["version_error"]


def test_paths_resolve_from_the_declared_root_or_the_override(tmp_path):
    declared = resolve_detector(SPEC)
    assert declared.repo == (combine_step.project_root / "unused" / "repo").resolve()
    moved = resolve_detector(SPEC, tmp_path)
    assert moved.python == tmp_path.resolve() / "env" / "bin" / "python"
    assert moved.checkpoint == tmp_path.resolve() / "repo" / "weights" / "w.pth"


# --- release.py wiring ---------------------------------------------------------

ACCEPTED = {"ok": True}
REFUSED = {"ok": False}


def _recording_step(calls):
    def step(spec, run_dir, detector):
        calls.append(run_dir)
        return {"status": STATUS_OK, "pages": 0, "totals": {}}
    return step


def test_combining_is_on_by_default_for_an_accepted_run(tmp_path):
    calls = []
    block = release_module.combine_rooms(release_module.load_manifest(), ACCEPTED, tmp_path, True,
                                         run_step=_recording_step(calls))
    assert block["status"] == STATUS_OK and calls == [tmp_path]


@pytest.mark.parametrize("manifest_has_step, verdict, wanted, reason", [
    (True, ACCEPTED, False, "--no-room-combine"),
    (False, ACCEPTED, True, "this release declares no room_combine"),
    (True, REFUSED, True, "the run is not a valid release"),
])
def test_the_step_is_skipped_with_its_reason(tmp_path, manifest_has_step, verdict, wanted, reason):
    manifest = release_module.load_manifest()
    if not manifest_has_step:
        manifest.pop("room_combine")
    calls = []
    block = release_module.combine_rooms(manifest, verdict, tmp_path, wanted, run_step=_recording_step(calls))
    assert block == {"status": STATUS_SKIPPED, "reason": reason} and calls == []


def test_the_release_pins_the_measured_combine_configuration():
    spec = release_module.load_manifest()["room_combine"]
    assert spec["label"] == "room" and spec["score_threshold"] == 0.5
    assert "test_dataloader.dataset.pipeline.1.scale=(4000,2400)" in spec["detector"]["cfg_options"]
    assert "model.test_cfg.rcnn.max_per_img=400" in spec["detector"]["cfg_options"]
    assert set(spec["detector"]["digests"]) == {spec["detector"]["config"], spec["detector"]["checkpoint"]}
    assert "room_combine" in release_module.load_manifest()["known_limits"]


def _passing_preflight(monkeypatch):
    passing = lambda *args, **kwargs: {"ok": True}  # noqa: E731
    for name in ("check_code", "check_adapter", "check_band", "check_detectors", "check_export_inputs"):
        monkeypatch.setattr(release_module, name, passing)


def test_an_unusable_combine_detector_fails_the_whole_preflight(monkeypatch):
    _passing_preflight(monkeypatch)
    monkeypatch.setattr(release_module, "check_room_combine", lambda manifest, root=None: {"ok": False})

    verdict = release_module.preflight(release_module.load_manifest())

    assert not verdict["ok"] and verdict["checks"]["room_combine"]["ok"] is False


def test_a_run_that_will_not_combine_is_not_held_to_the_detector(monkeypatch):
    _passing_preflight(monkeypatch)
    monkeypatch.setattr(release_module, "check_room_combine", lambda manifest, root=None: {"ok": False})

    verdict = release_module.preflight(release_module.load_manifest(), room_combine=False)

    assert verdict["ok"] and "room_combine" not in verdict["checks"]


def test_a_release_without_the_step_passes_the_combine_check():
    manifest = release_module.load_manifest()
    manifest.pop("room_combine")
    assert release_module.check_room_combine(manifest) == {"declared": False, "ok": True}


def test_the_predictor_the_step_runs_is_the_one_that_exists():
    assert combine_step.PREDICT_SCRIPT.is_file()


# --- the detector's environment -------------------------------------------------

def _record_predictor_call(monkeypatch, returncode=0):
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(kwargs)
        return type("Completed", (), {"returncode": returncode})()

    monkeypatch.setattr(combine_step.subprocess, "run", fake_run)
    return calls


def _run_predictor(tmp_path):
    return combine_step.run_predictor(SPEC, DETECTOR, tmp_path, tmp_path / "p.json", tmp_path / "x.log")


def test_the_detector_gets_the_environment_from_before_the_pipeline_import(tmp_path, monkeypatch):
    """Paddle writes OMP_NUM_THREADS=1 into this process when the pipeline is imported;
    the detector must not inherit it."""
    monkeypatch.setattr(combine_step, "LAUNCH_ENVIRONMENT", {"PATH": "/bin"})
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    calls = _record_predictor_call(monkeypatch)
    _run_predictor(tmp_path)
    assert calls[0]["env"] == {"PATH": "/bin"}


def test_a_thread_count_set_before_the_release_started_reaches_the_detector(tmp_path, monkeypatch):
    monkeypatch.setattr(combine_step, "LAUNCH_ENVIRONMENT", {"OMP_NUM_THREADS": "3"})
    calls = _record_predictor_call(monkeypatch)
    _run_predictor(tmp_path)
    assert calls[0]["env"]["OMP_NUM_THREADS"] == "3"


def test_the_detector_environment_is_a_copy(tmp_path, monkeypatch):
    launch = {"PATH": "/bin"}
    monkeypatch.setattr(combine_step, "LAUNCH_ENVIRONMENT", launch)
    calls = _record_predictor_call(monkeypatch)
    _run_predictor(tmp_path)
    calls[0]["env"]["EXTRA"] = "x"
    assert launch == {"PATH": "/bin"}


def test_a_failing_detector_exit_code_is_returned_unchanged(tmp_path, monkeypatch):
    _record_predictor_call(monkeypatch, returncode=3)
    assert _run_predictor(tmp_path) == 3


def test_the_release_records_the_environment_before_the_pipeline_sets_threads():
    """In a fresh interpreter, as release.py runs: importing the pipeline sets
    OMP_NUM_THREADS=1, and the environment the detector gets does not have it."""
    import os
    import subprocess

    probe = (
        "import os, sys; sys.path.insert(0, 'deploy'); "
        "import release, combine_step; release._expose_pipeline(); import combine_rooms; "
        "print(os.environ.get('OMP_NUM_THREADS'), combine_step.LAUNCH_ENVIRONMENT.get('OMP_NUM_THREADS'))"
    )
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    out = subprocess.run([sys.executable, "-c", probe], cwd=PROJECT_ROOT, env=env,
                         capture_output=True, text=True, check=True).stdout.split()
    assert out[-2:] == ["1", "None"]


# --- end to end, real detector -------------------------------------------------

E2E_RUN = PROJECT_ROOT.parent / "adapter_real_v1_b1275"


@pytest.mark.slow
def test_one_real_page_through_the_pinned_detector(tmp_path):
    """The pinned xmarva, on CPU, over one page of the shipped run.

    Needs the detector at the manifest's root and the shipped run; ~1-2 min, ~4 GB RAM.
    """
    spec = release_module.load_manifest()["room_combine"]
    detector = resolve_detector(spec)
    if not detector.python.exists() or not E2E_RUN.is_dir():
        pytest.skip("pinned detector or shipped run not present")
    page = sorted((E2E_RUN / "processed_annotations").glob("*.json"))[0]
    run = tmp_path / "run"
    (run / "images").mkdir(parents=True)
    (run / "processed_annotations").mkdir()
    annotation = json.loads(page.read_text())
    (run / "images" / annotation["image_file"]).symlink_to(E2E_RUN / "images" / annotation["image_file"])
    (run / "processed_annotations" / page.name).symlink_to(page)

    block = run_room_combine(spec, run, detector)

    assert block["status"] == STATUS_OK, block
    assert block["pages"] == 1 and block["totals"]["xmarva_boxes"] > 0
    assert (run / COMBINE_DIR / OVERVIEW_DIR / f"{page.stem}.png").is_file()
