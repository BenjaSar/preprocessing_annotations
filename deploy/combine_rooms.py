"""Combine a finished pipeline run's named rooms with xmarva room boxes, per page.

The pipeline supplies each room's name, type and label box (roomsRecognized);
xmarva supplies room extents. Per the 2026-12-09 decision the pipeline's own
vector-wall extent is not used: xmarva is the extent source, run as in
fallback mode (eval/xmarva_predict.py; config recorded in its predictions).

Per page:
  1. keep xmarva boxes of the room label at score >= the threshold;
  2. drop boxes in the page's exclusion zones (BOM tables, title blocks,
     logos) by the pipeline's own FIX-9 rule for xyxy boxes
     (automation/sft_validator.py): centre inside a zone, or overlap above
     ZONE_OVERLAP_BOX_FRAC of the box or ZONE_OVERLAP_ZONE_FRAC of the zone
     -- the fractions are imported, not copied; then, when asked
     (layout_markers), by the same rule in the page's layout-marker zones:
     logos and revision/reference tables, built by the pipeline's
     layout_marker_zones() from the page's STEP 3 OCR tokens (decision
     2026-12-10); then, when asked (title_strip_images), by the same rule in
     the page's title strips: the band between a page edge and the sheet's
     interior frame line around the page's layout-field zones
     (title_strip.py), for title-block cells no text marks. Each pass has its
     own count;
  3. attach: a room takes the smallest kept box containing its label-box
     centre, only when no other room label lands in that box -- the
     pipeline's attach rule (room_extent_step.assign_extents), fed xmarva
     boxes instead of wall faces. The label box is never changed;
  4. every kept box not attached to a room is an unnamed room, with the
     number of room labels inside it ("labels_inside": > 0 when the box is
     shared by several labels or is not the smallest around one). So every
     kept box is emitted exactly once, named or unnamed.

Where zones and rooms come from (recorded as "zones_source"), in order:
  processed_annotations/<stem>.json  zones and final rooms (STEP 4 output);
  annotations/<stem>.json            zones only -- STEP 4 moved the page to
                                     skipped_pages/ with no rooms left, so its
                                     pre-STEP-4 rooms are not the run's result;
  neither: no zones, no rooms, every kept box unnamed, "exclusion_zones"
  null -- unfiltered is visible, never silent.
A caller can narrow the sources: the release combines only pages with a final
annotation, the scope the combined metrics were measured on; a page outside
the sources is listed in the summary as not combined, never dropped silently.

Reads the run directory and writes only under `out`. Nothing here touches
processed_annotations/, so nothing can reach the SFT exporter or the exports.

The FIX-9 test is a copy: in sft_validator it is a closure, not importable.
Extract it to module level the next time src/ is re-pinned, and import it here.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from shapely.geometry import Point, box as shapely_box

from preprocessing_annotations.automation.sft_validator import (
    ZONE_OVERLAP_BOX_FRAC,
    ZONE_OVERLAP_ZONE_FRAC,
)
from preprocessing_annotations.ingestion.ocr_extractor import TextDetection, layout_marker_zones
from preprocessing_annotations.orchestration.room_extent_step import assign_extents
from title_strip import field_anchor_zones, title_strip_zones

EXTENT_SOURCE = "xmarva"
FINAL_DIR = "processed_annotations"
PRE_STEP4_DIR = "annotations"
ALL_SOURCES = (FINAL_DIR, PRE_STEP4_DIR)
SUMMARY_FILE = "summary.json"
# STEP 3's raw OCR tokens; only annotations/ keeps them.
OCR_TOKENS_KEY = "ocrTextDetections"

# Which list of each annotation file holds the run's rooms; None = zones only.
_ROOMS_KEY = {FINAL_DIR: "roomsRecognized", PRE_STEP4_DIR: None}


def in_exclusion_zone(bbox: Sequence[float], zones: Sequence[Sequence[float]]) -> bool:
    """The pipeline's FIX-9 test for one xyxy box."""
    bx1, by1, bx2, by2 = bbox[:4]
    bw, bh = bx2 - bx1, by2 - by1
    if bw <= 0 or bh <= 0:
        return False
    cx, cy = bx1 + bw / 2, by1 + bh / 2
    for x1, y1, x2, y2 in zones:
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            return True
        ix1, iy1, ix2, iy2 = max(bx1, x1), max(by1, y1), min(bx2, x2), min(by2, y2)
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            zone_area = (x2 - x1) * (y2 - y1)
            if inter / (bw * bh) > ZONE_OVERLAP_BOX_FRAC or (zone_area > 0 and inter / zone_area > ZONE_OVERLAP_ZONE_FRAC):
                return True
    return False


def split_by_zones(
    boxes: Sequence[Dict[str, Any]], zones: Optional[Sequence[Sequence[float]]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(kept, dropped); with no zones known, everything is kept."""
    if not zones:
        return list(boxes), []
    kept, dropped = [], []
    for b in boxes:
        (dropped if in_exclusion_zone(b["bbox"], zones) else kept).append(b)
    return kept, dropped


def page_tokens(run_dir: Path, stem: str) -> Optional[List[TextDetection]]:
    """The page's STEP 3 OCR tokens.

    None when the run kept no tokens for the page (no annotations/ file, or one
    written before the tokens were saved).
    """
    path = Path(run_dir) / PRE_STEP4_DIR / f"{stem}.json"
    if not path.is_file():
        return None
    tokens = json.loads(path.read_text()).get(OCR_TOKENS_KEY)
    if tokens is None:
        return None
    return [TextDetection(bbox=t["bbox"], text=t["text"], confidence=t.get("confidence", 0.0))
            for t in tokens]


def layout_zones_for(run_dir: Path, stem: str) -> Optional[List[List[float]]]:
    """Logo and revision/reference-table zones from the page's STEP 3 OCR tokens.

    None without tokens (page_tokens): those pages get the saved zones only.
    """
    detections = page_tokens(run_dir, stem)
    if detections is None:
        return None
    return [list(zone) for zone in layout_marker_zones(detections)]


def title_strip_zones_for(run_dir: Path, stem: str, image_path: Path) -> Optional[List[List[float]]]:
    """The page's title strips (title_strip.py), anchored on its layout-field zones.

    None without tokens (page_tokens); [] when no strip forms. A missing or
    unreadable image raises: a page must never pass unfiltered in silence.
    """
    detections = page_tokens(run_dir, stem)
    if detections is None:
        return None
    return title_strip_zones(image_path, field_anchor_zones(detections))


def applied_zones(page: Dict[str, Any]) -> List[Sequence[float]]:
    """Every zone a combined page was filtered by: the saved zones, the layout-marker zones, the title strips."""
    return (list(page.get("exclusion_zones") or []) + list(page.get("layout_zones") or [])
            + list(page.get("title_strip_zones") or []))


def combine_page(
    zones: Optional[Sequence[Sequence[float]]], rooms: Sequence[Dict[str, Any]],
    boxes: Sequence[Dict[str, Any]], layout_zones: Optional[Sequence[Sequence[float]]] = None,
    title_strip_zones: Optional[Sequence[Sequence[float]]] = None,
) -> Dict[str, Any]:
    """One page: its exclusion zones (None = unknown), final rooms, kept-class xmarva boxes,
    its layout-marker zones and its title strips (None = not computed)."""
    kept, dropped = split_by_zones(boxes, zones)
    kept, layout_dropped = split_by_zones(kept, layout_zones)
    kept, strip_dropped = split_by_zones(kept, title_strip_zones)
    label_boxes = [r["coordinates"]["bbox"] for r in rooms]
    faces = [shapely_box(*b["bbox"]) for b in kept]
    chosen = assign_extents(faces, label_boxes)
    # assign_extents returns the face objects it was given, so identity maps a choice back to its box.
    face_index = {id(face): i for i, face in enumerate(faces)}
    attached = {face_index[id(face)] for face in chosen if face is not None}
    centres = [Point((x1 + x2) / 2, (y1 + y2) / 2) for x1, y1, x2, y2 in label_boxes]
    named = []
    for room, label_box, face in zip(rooms, label_boxes, chosen):
        extent = None
        if face is not None:
            b = kept[face_index[id(face)]]
            extent = {"bbox": b["bbox"], "score": b["score"], "source": EXTENT_SOURCE}
        named.append({"id": room.get("id"), "name": room.get("name"), "type": room.get("type"),
                      "label_bbox": label_box, "extent": extent})
    unnamed = [{"bbox": kept[i]["bbox"], "score": kept[i]["score"], "source": EXTENT_SOURCE,
                "labels_inside": sum(faces[i].contains(c) for c in centres)}
               for i in range(len(kept)) if i not in attached]
    return {
        "exclusion_zones": zones,
        "layout_zones": layout_zones,
        "title_strip_zones": title_strip_zones,
        "rooms": named,
        "unnamed_rooms": unnamed,
        "counts": {
            "xmarva_boxes": len(boxes), "zone_dropped": len(dropped),
            "layout_zone_dropped": len(layout_dropped),
            "title_strip_dropped": len(strip_dropped), "kept": len(kept),
            "rooms": len(named), "rooms_with_extent": len(attached),
            "unnamed_rooms": len(unnamed),
            "unnamed_with_labels_inside": sum(r["labels_inside"] > 0 for r in unnamed),
        },
    }


def page_inputs(
    run_dir: Path, stem: str, sources: Sequence[str] = ALL_SOURCES,
) -> Tuple[Optional[str], Optional[list], List[Dict[str, Any]]]:
    """(zones_source, zones, final rooms) for one page of a finished run, from the first source that has it."""
    for directory in sources:
        path = run_dir / directory / f"{stem}.json"
        if path.is_file():
            annotation = json.loads(path.read_text())
            rooms_key = _ROOMS_KEY[directory]
            rooms = annotation.get(rooms_key, []) if rooms_key else []
            return directory, annotation.get("exclusion_zones"), rooms
    return None, None, []


def combine_run(
    run_dir: Path, predictions: Dict[str, Any], label: str, threshold: float, out: Path,
    sources: Sequence[str] = ALL_SOURCES, require_source: bool = False,
    layout_markers: bool = False, title_strip_images: Optional[Path] = None,
) -> Dict[str, Any]:
    """Combine every page of the predictions; write one JSON per page and a summary.

    With `require_source`, a page none of `sources` holds is not combined: it is
    listed under "pages_not_combined" instead of being written unfiltered.
    With `layout_markers`, each page is also filtered by its layout-marker zones
    (layout_zones_for); with `title_strip_images`, the directory holding the
    pages' images in the predictions' pixel space, also by its title strips
    (title_strip_zones_for). With either, a combined page without OCR tokens is
    listed under "pages_without_ocr_tokens".
    """
    unknown = [s for s in sources if s not in _ROOMS_KEY]
    if unknown:
        raise ValueError(f"unknown annotation source(s): {unknown}")
    out.mkdir(parents=True, exist_ok=True)
    totals: Dict[str, int] = {}
    zones_sources: Dict[str, int] = {}
    not_combined: List[str] = []
    without_tokens: List[str] = []
    for name, page_boxes in sorted(predictions["pages"].items()):
        stem = Path(name).stem
        source, zones, rooms = page_inputs(run_dir, stem, sources)
        if source is None and require_source:
            not_combined.append(name)
            continue
        zones_sources[str(source)] = zones_sources.get(str(source), 0) + 1
        layout = layout_zones_for(run_dir, stem) if layout_markers else None
        strips = (title_strip_zones_for(run_dir, stem, Path(title_strip_images) / name)
                  if title_strip_images is not None else None)
        if (layout_markers and layout is None) or (title_strip_images is not None and strips is None):
            without_tokens.append(name)
        boxes = [b for b in page_boxes if b["label"] == label and b["score"] >= threshold]
        page = {"image_file": name, "zones_source": source,
                **combine_page(zones, rooms, boxes, layout, strips)}
        (out / f"{stem}.json").write_text(json.dumps(page, indent=1))
        for key, value in page["counts"].items():
            totals[key] = totals.get(key, 0) + value
    summary = {
        "run_dir": str(run_dir), "label": label, "score_threshold": threshold,
        "xmarva": {"model": predictions.get("model"), "cfg_options": predictions.get("cfg_options")},
        "pages": len(predictions["pages"]) - len(not_combined), "pages_by_zones_source": zones_sources,
        "totals": totals,
    }
    if require_source:
        summary["pages_not_combined"] = not_combined
    if title_strip_images is not None:
        summary["title_strip_images"] = str(title_strip_images)
    if layout_markers or title_strip_images is not None:
        summary["pages_without_ocr_tokens"] = without_tokens
    (out / SUMMARY_FILE).write_text(json.dumps(summary, indent=1))
    return summary
