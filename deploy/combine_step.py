"""The release's room-combine step: xmarva room extents for an accepted run.

What it does, after the run passed its postflight (deploy/release.py):
  1. checks the detector this release pins (manifest "room_combine"): its
     interpreter, its config and weights by content, its library versions;
  2. lists the page images left in images/ -- none when the pipeline set every
     page aside (skipped_pages/, listed in the block as "pages_set_aside"):
     then xmarva is not started and the result has no page ("detector_ran":
     false); otherwise stages xmarva's input: with "input_render":
     {"pdf_annotations": false}, each page re-rendered from its source PDF
     with the annotation layer hidden, else the run's image
     (combine_render.py; what each page used is recorded); without it, the
     run's images/ as they are;
  3. runs eval/xmarva_predict.py on that input in the detector's own
     interpreter -- a subprocess, because xmarva needs a torch the pipeline's
     environment cannot share; the predictions JSON is the whole interface;
  4. checks each page's annotation was made in the image's own pixel space;
  5. combines the predictions with the run's final rooms (combine_rooms.py:
     zone filter -- plus the layout-marker zones with "layout_marker_zones":
     true, and the title strips found on the run's images with
     "title_strip_zones": true --, attach rule, unnamed rooms), only for pages
     with a processed annotation -- the scope the combined result was measured
     on;
  6. draws one picture per combined page (box_drawing.py) on the run's image.

Output goes to <run>/room_combine/ and nowhere else, built in
room_combine.partial/ and renamed only when complete: a failed step leaves no
half-written result. processed_annotations/ is never written, so the exports
and the SFT exporter read exactly what they read before.

The step never changes the release verdict's "ok" or the exit code: those say
whether the pipeline run is the release. Its own outcome is the verdict's
"room_combine" block -- status "ok", "failed" (with the reason) or "skipped".

combine_rooms and box_drawing import the pipeline package; the caller puts
src/ on sys.path first (release._expose_pipeline).
"""

import json
import logging
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from file_digest import digest

logger = logging.getLogger(__name__)

# The environment this process started with, recorded before the pipeline is
# imported. Importing it (combine_rooms -> ocr_extractor -> paddle) writes
# OMP_NUM_THREADS=1 into this process when the variable is unset
# (paddle/base/__init__.py); the detector, started after that import, used to
# inherit it: 61 s a page through the release against 44 s outside it
# (release.json known_limits). release.py imports this module before the
# pipeline, and a test checks that order.
LAUNCH_ENVIRONMENT = dict(os.environ)

project_root = Path(__file__).parent.parent
PREDICT_SCRIPT = project_root / "eval" / "xmarva_predict.py"

IMAGES_DIR = "images"
# Where the pipeline moves the pages it sets aside (STEP 1b classifier, STEP 4).
SKIPPED_DIR = "skipped_pages"
# The page images xmarva reads: eval/xmarva_predict.py's IMAGE_SUFFIXES. That
# module imports mmengine, absent from this environment, so the value is
# repeated here and a test asserts the two are equal.
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
COMBINE_DIR = "room_combine"
PARTIAL_SUFFIX = ".partial"
PREDICTIONS_FILE = "xmarva_predictions.json"
DETECTOR_LOG = "xmarva.log"
OVERVIEW_DIR = "overview"
OVERVIEW_SUFFIX = ".png"
INPUT_DIR = "xmarva_input"
INPUT_RECORD_FILE = "input_render.json"
LOG_TAIL_BYTES = 2000

# The release-layer step announces itself the way the pipeline's steps do
# (`STEP <n>: <title>`), so a reader of the console log -- the service's
# progress view -- sees it start instead of a run that looks stuck at STEP 7.
STEP_HEADER = "STEP 8: Room combine (xmarva extents)"

STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"

# Printed by the detector's interpreter as its last stdout line.
VERSION_PROBE = (
    "import json, torch, mmcv, mmdet; "
    "print(json.dumps({'torch': torch.__version__, 'mmcv': mmcv.__version__, 'mmdet': mmdet.__version__}))"
)


class CombineError(RuntimeError):
    """The step could not produce a complete result; the message says why."""


@dataclass(frozen=True)
class Detector:
    """Where this checkout's xmarva detector lives."""
    python: Path
    repo: Path
    config: Path
    checkpoint: Path


def resolve_detector(spec: Dict[str, Any], root: Optional[Path] = None) -> Detector:
    """The manifest's paths, relative to its declared root (or `root`, a deployment's override).

    The interpreter path is not resolved: a virtualenv's python is a symlink,
    and following it would leave the virtualenv.
    """
    detector = spec["detector"]
    base = Path(root) if root is not None else project_root / detector["root"]
    base = base.resolve()
    repo = base / detector["repo"]
    return Detector(
        python=base / detector["python"],
        repo=repo,
        config=repo / detector["config"],
        checkpoint=repo / detector["checkpoint"],
    )


def probe_versions(python: Path) -> Dict[str, Any]:
    """The detector interpreter's library versions, or the reason it could not say."""
    result = subprocess.run([str(python), "-c", VERSION_PROBE], capture_output=True, text=True)
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or not lines:
        return {"error": (result.stderr or result.stdout)[-LOG_TAIL_BYTES:] or f"exited {result.returncode}"}
    try:
        return json.loads(lines[-1])
    except ValueError:
        return {"error": f"unreadable version line: {lines[-1][:200]!r}"}


def check_detector(
    spec: Dict[str, Any], detector: Detector,
    versions: Callable[[Path], Dict[str, Any]] = probe_versions,
) -> Dict[str, Any]:
    """The pinned detector is present, holds the pinned files, and runs the pinned libraries."""
    declared = spec["detector"]
    files = []
    for name, expected in declared["digests"].items():
        path = detector.repo / name
        if not path.is_file():
            files.append({"file": str(path), "status": "missing", "expected": expected})
            continue
        actual = digest(path)
        files.append({"file": str(path), "status": "ok" if actual == expected else "wrong_content",
                      "expected": expected, "actual": actual})
    python_ok = detector.python.exists()
    found = versions(detector.python) if python_ok else {"error": "interpreter missing"}
    libraries = {
        name: {"expected": expected, "actual": found.get(name), "ok": found.get(name) == expected}
        for name, expected in declared["versions"].items()
    }
    return {
        "python": {"path": str(detector.python), "exists": python_ok},
        "files": files,
        "versions": libraries,
        "version_error": found.get("error"),
        "ok": python_ok
        and all(f["status"] == "ok" for f in files)
        and all(v["ok"] for v in libraries.values()),
    }


def run_predictor(
    spec: Dict[str, Any], detector: Detector, images: Path, out_json: Path, log_path: Path,
) -> int:
    """xmarva_predict.py over `images`, in the detector's interpreter; its exit code.

    Run from the detector's repository, as every measured run was: its configs
    inherit base files by relative path. Every box is kept (threshold 0) so the
    predictions file is the detector's whole answer; the room threshold is
    applied by the combine rule. The detector gets LAUNCH_ENVIRONMENT, not
    this process's current one, which the pipeline import has changed.
    """
    declared = spec["detector"]
    argv = [
        str(detector.python), str(PREDICT_SCRIPT),
        "--config", str(detector.config),
        "--checkpoint", str(detector.checkpoint),
        "--images", str(images),
        "--out", str(out_json),
        "--device", declared["device"],
        "--score-threshold", "0",
        "--cfg-options", *declared["cfg_options"],
    ]
    with open(log_path, "w") as log:
        return subprocess.run(argv, cwd=detector.repo, env=dict(LAUNCH_ENVIRONMENT),
                              stdout=log, stderr=subprocess.STDOUT).returncode


def check_page_spaces(run_dir: Path, final_dir: str, names: List[str]) -> None:
    """Every page to combine has its image, recorded in that image's own pixel space.

    The predictions are in the image's pixels and the rooms in the annotation's;
    a page whose two differ would attach boxes to the wrong rooms without error.
    """
    for name in names:
        annotation_path = run_dir / final_dir / f"{Path(name).stem}.json"
        if not annotation_path.is_file():
            continue
        recorded = json.loads(annotation_path.read_text()).get("image_size") or {}
        with Image.open(run_dir / IMAGES_DIR / name) as image:
            actual = {"width": image.width, "height": image.height}
        if {k: recorded.get(k) for k in actual} != actual:
            raise CombineError(f"{name}: annotation image_size {recorded} != image {actual}")


def _tail(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    return path.read_bytes()[-LOG_TAIL_BYTES:].decode("utf-8", errors="replace")


def _draw_pages(run_dir: Path, out: Path, names: List[str], max_side: int) -> Dict[str, Any]:
    """One picture per combined page. A failed picture is counted, never fatal: the data is the result."""
    from box_drawing import draw_combined_page

    drawn, failed, first_error = 0, 0, None
    for name in names:
        stem = Path(name).stem
        try:
            page = json.loads((out / f"{stem}.json").read_text())
            draw_combined_page(run_dir / IMAGES_DIR / name, page, max_side,
                               out / OVERVIEW_DIR / f"{stem}{OVERVIEW_SUFFIX}")
            drawn += 1
        except Exception as exc:  # noqa: BLE001 -- one bad picture must not cost the others
            failed += 1
            first_error = first_error or f"{stem}: {type(exc).__name__}: {exc}"
    return {"drawn": drawn, "failed": failed, "first_error": first_error}


def page_images(directory: Path) -> List[str]:
    """The page image file names in `directory`, sorted; [] when it does not exist."""
    if not directory.is_dir():
        return []
    return sorted(p.name for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def stage_input(
    spec: Dict[str, Any], run_dir: Path, names: List[str], work: Path,
) -> Tuple[Path, Optional[Dict[str, Any]]]:
    """(the directory xmarva reads, the render record or None).

    Only "input_render": {"pdf_annotations": false} re-renders; a release that
    does not declare it gives xmarva the run's images/, as before.
    """
    images = run_dir / IMAGES_DIR
    if spec.get("input_render", {}).get("pdf_annotations", True):
        return images, None
    from combine_render import stage_inputs

    started = time.monotonic()
    record = stage_inputs(run_dir, names, work / INPUT_DIR)
    record["seconds"] = round(time.monotonic() - started, 1)
    (work / INPUT_RECORD_FILE).write_text(json.dumps(record, indent=1))
    return work / INPUT_DIR, record


def title_strip_images(spec: Dict[str, Any], run_dir: Path) -> Optional[Path]:
    """Where the title strips are found: the run's images/, the predictions' pixel space,
    when the release declares "title_strip_zones": true; otherwise None (no strips)."""
    return run_dir / IMAGES_DIR if spec.get("title_strip_zones", False) else None


def run_room_combine(
    spec: Dict[str, Any], run_dir: Path, detector: Detector,
    check: Callable[[Dict[str, Any], Detector], Dict[str, Any]] = check_detector,
    predict: Callable[..., int] = run_predictor,
) -> Dict[str, Any]:
    """Run the whole step on an accepted run; return the verdict's "room_combine" block."""
    from combine_rooms import FINAL_DIR, combine_run

    started = time.monotonic()
    # Absolute: the predictor runs from the detector's repository (run_predictor),
    # where a path relative to the caller's directory names nothing.
    run_dir = Path(run_dir).resolve()
    out = run_dir / COMBINE_DIR
    partial = run_dir / f"{COMBINE_DIR}{PARTIAL_SUFFIX}"
    detector_check = check(spec, detector)
    if not detector_check["ok"]:
        return {"status": STATUS_FAILED, "reason": "the pinned detector is not usable",
                "detector": detector_check}

    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir()
    log_path = partial / DETECTOR_LOG
    try:
        if not (run_dir / IMAGES_DIR).is_dir():
            raise CombineError(f"{IMAGES_DIR}/ is missing from the run")
        names = page_images(run_dir / IMAGES_DIR)
        # Every page set aside: nothing for xmarva to read, so it is not started.
        detector_ran = bool(names)
        render = None
        predictions: Dict[str, Any] = {"pages": {}}
        if detector_ran:
            inputs, render = stage_input(spec, run_dir, names, partial)
            exit_code = predict(spec, detector, inputs, partial / PREDICTIONS_FILE, log_path)
            if render is not None:
                shutil.rmtree(inputs)  # staged copies; the record says what each page used
            if exit_code != 0:
                raise CombineError(f"xmarva_predict.py exited {exit_code}")
            predictions = json.loads((partial / PREDICTIONS_FILE).read_text())
        check_page_spaces(run_dir, FINAL_DIR, sorted(predictions["pages"]))
        summary = combine_run(run_dir, predictions, spec["label"], spec["score_threshold"], partial,
                              sources=(FINAL_DIR,), require_source=True,
                              layout_markers=spec.get("layout_marker_zones", False),
                              title_strip_images=title_strip_images(spec, run_dir))
        combined = [n for n in sorted(predictions["pages"]) if n not in summary["pages_not_combined"]]
        pictures = _draw_pages(run_dir, partial, combined, spec["draw_max_side"])
    except Exception as exc:  # noqa: BLE001 -- any failure is reported in the verdict, never raised
        log_tail = _tail(log_path)
        shutil.rmtree(partial, ignore_errors=True)
        if out.exists():
            # A result from an earlier attempt would no longer match this verdict.
            shutil.rmtree(out)
        logger.error("room combine failed: %s: %s", type(exc).__name__, exc)
        return {"status": STATUS_FAILED, "reason": f"{type(exc).__name__}: {exc}",
                "detector_log_tail": log_tail}

    if out.exists():
        shutil.rmtree(out)
    partial.rename(out)
    return {
        "status": STATUS_OK,
        "output": COMBINE_DIR,
        "detector_ran": detector_ran,
        "pages_set_aside": page_images(run_dir / SKIPPED_DIR),
        "label": spec["label"],
        "score_threshold": spec["score_threshold"],
        "pages": summary["pages"],
        "pages_not_combined": summary["pages_not_combined"],
        "pages_by_zones_source": summary["pages_by_zones_source"],
        "input_render": None if render is None else {
            k: render[k] for k in ("pages_by_input", "seconds")} | {"record": INPUT_RECORD_FILE},
        "pages_without_ocr_tokens": summary.get("pages_without_ocr_tokens"),
        "totals": summary["totals"],
        "pictures": pictures,
        "seconds_per_page": predictions.get("seconds_per_page"),
        "seconds": round(time.monotonic() - started, 1),
    }


def skipped(reason: str) -> Dict[str, Any]:
    return {"status": STATUS_SKIPPED, "reason": reason}
