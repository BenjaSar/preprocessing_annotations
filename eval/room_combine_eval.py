"""Score and draw the three results of a pipeline + xmarva combination on the room GT.

Reads the combination written by eval/room_combine.py and scores, on every GT
page, with room_gt_eval.score_localization (extent = box IoU >= --iou with
the GT room's bbox; label = box centre inside a GT polygon):

  pipeline   the rooms' label boxes (what the run outputs, names included)
  xmarva     xmarva boxes after the class/score cut and the zone filter
  combined   named rooms' xmarva extents + unnamed xmarva rooms

Each result gets an overlay directory (<out>/<result>/<page stem>.png) in
eval/fallback_room_overlay.py's colours: GT green found / red missed; box
blue on a room / orange not. "pipeline" matches by label centre (its boxes
are labels, not extents); "xmarva" and "combined" by IoU. The combined view
draws both sources: named extents carry the pipeline's room name, and a named
room left without an extent is drawn as its grey label box.

"named_extent" is what only the combination yields: GT rooms that got BOTH a
name (a pipeline label whose centre lies in the GT room) and, on that same
named room, an xmarva extent reaching --iou with that same GT room.

"metrics" gives, per result and per matching (extent = IoU, label = centre):
  tp_boxes / fp_boxes   boxes that do / do not match a GT room
  tp_gt / fn_gt         GT rooms matched / missed
  precision = tp_boxes / boxes, recall = tp_gt / gt, f1, fdr = 1 - precision,
  fnr = 1 - recall, fp_per_page. The two TP counts differ because matching is
  not one-to-one (room_gt_eval's convention). FPR = FP / (FP + TN) is NOT
  given: box detection has no countable true negatives. fdr and fp_per_page
  are the false-positive rates that exist here. "pipeline" has no extent
  metrics: its boxes are labels, not extents. "combined" label metrics use
  every room it outputs (extent box, else the named room's label box, plus
  unnamed rooms); its extent metrics use extent boxes only.

"zone_filter" scores the exclusion-zone filter as a classifier over the
xmarva boxes it saw (class + score cut): a box is a "room box" when it
reaches --iou with a GT room, otherwise "non-room". There, FPR is defined:
  fpr = room boxes dropped / room boxes        (real rooms wrongly removed)
  tpr = non-room boxes dropped / non-room boxes (junk caught)
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fallback_room_eval import checked_pages, match_page
from fallback_room_overlay import BOX_MATCHED, BOX_UNMATCHED, DrawnBox, draw_page
from preprocessing_annotations.config import RoomGtEvalConfig
from room_combine import applied_zones, split_by_zones
from room_gt_eval import (
    LocalizationScore, _bbox_iou, load_gt_polygons, page_key, room_gt_index, score_localization,
)

RESULTS = ("pipeline", "xmarva", "combined")
NO_EXTENT = (128, 128, 128)
SCORED = ("predictions", "gt_rooms", "extent_precision", "extent_recall", "extent_f1",
          "label_precision", "label_recall")


def _xmarva_split(page: Dict[str, Any], boxes: Sequence[Dict[str, Any]]) -> Tuple[List[Sequence[float]], List[Sequence[float]]]:
    kept, dropped = split_by_zones(boxes, applied_zones(page))
    return [b["bbox"] for b in kept], [b["bbox"] for b in dropped]


def _rates(tp_boxes: int, boxes: int, tp_gt: int, gt: int, pages: int) -> Dict[str, Any]:
    precision = tp_boxes / boxes if boxes else None
    recall = tp_gt / gt if gt else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else None)
    return {
        "boxes": boxes, "tp_boxes": tp_boxes, "fp_boxes": boxes - tp_boxes,
        "gt": gt, "tp_gt": tp_gt, "fn_gt": gt - tp_gt,
        "precision": precision, "recall": recall, "f1": f1,
        "fdr": 1 - precision if precision is not None else None,
        "fnr": 1 - recall if recall is not None else None,
        "fp_per_page": (boxes - tp_boxes) / pages if pages else None,
    }


def detection_metrics(
    extent: Optional[LocalizationScore], label: LocalizationScore, pages: int,
) -> Dict[str, Any]:
    """TP/FP/FN, precision, recall, F1, FDR, FNR, FP per page -- extent (IoU) and label (centre).

    The two can come from different box sets (combined: extents only for extent,
    extent-or-label for label -- room_extent_eval's convention); None = no extents."""
    return {
        "extent": None if extent is None else _rates(
            extent.predictions_iou_match, extent.predictions, extent.gt_rooms_iou_matched, extent.gt_rooms, pages),
        "label": _rates(label.predictions_center_in_gt, label.predictions, label.gt_rooms_located, label.gt_rooms, pages),
    }


def filter_metrics(dropped_room: int, room_boxes: int, dropped_other: int, other_boxes: int) -> Dict[str, Any]:
    """The zone filter as a classifier: FPR = real-room boxes it drops, TPR = non-room boxes it drops."""
    return {
        "room_boxes": room_boxes, "room_boxes_dropped": dropped_room,
        "non_room_boxes": other_boxes, "non_room_boxes_dropped": dropped_other,
        "fpr": dropped_room / room_boxes if room_boxes else None,
        "tpr": dropped_other / other_boxes if other_boxes else None,
    }


def _pipeline_items(page: Dict[str, Any], polygons) -> Tuple[List[DrawnBox], List[bool]]:
    labels = [r["label_bbox"] for r in page["rooms"]]
    located = room_gt_index(labels, polygons)
    items = [DrawnBox(b, BOX_MATCHED if gt is not None else BOX_UNMATCHED, r["name"])
             for b, gt, r in zip(labels, located, page["rooms"])]
    found = set(i for i in located if i is not None)
    return items, [i in found for i in range(len(polygons))]


def _iou_items(boxes, texts, polygons, iou: float) -> Tuple[List[DrawnBox], List[bool]]:
    match = match_page(boxes, polygons)
    items = [DrawnBox(b, BOX_MATCHED if best >= iou else BOX_UNMATCHED, text)
             for b, best, text in zip(boxes, match.box_best, texts)]
    return items, [best >= iou for best in match.gt_best]


def _combined(page: Dict[str, Any]) -> Tuple[List[Sequence[float]], List[str], List[DrawnBox]]:
    """Extent boxes with their names, and the named rooms that got no extent (drawn grey)."""
    boxes, texts, missing = [], [], []
    for room in page["rooms"]:
        if room["extent"] is not None:
            boxes.append(room["extent"]["bbox"])
            texts.append(room["name"])
        else:
            missing.append(DrawnBox(room["label_bbox"], NO_EXTENT, room["name"]))
    for room in page["unnamed_rooms"]:
        boxes.append(room["bbox"])
        texts.append(None)
    return boxes, texts, missing


def _named_extent_hits(page: Dict[str, Any], polygons, iou: float) -> Tuple[int, int, set]:
    """(named rooms with an extent, of those on their own GT room, distinct GT rooms so covered)."""
    rooms = [r for r in page["rooms"] if r["extent"] is not None]
    located = room_gt_index([r["label_bbox"] for r in rooms], polygons)
    on_own = [gt for r, gt in zip(rooms, located)
              if gt is not None and _bbox_iou(tuple(r["extent"]["bbox"]), polygons[gt]) >= iou]
    return len(rooms), len(on_own), set(on_own)


def evaluate(
    combined_dir: Path, predictions: Dict[str, Any], images: Path, coco_path: Path,
    label: str, threshold: float, iou: float, max_side: int, out: Path,
) -> Dict[str, Any]:
    gts = load_gt_polygons(coco_path)
    pages = {page_key(p.stem): json.loads(p.read_text())
             for p in combined_dir.glob("*.json") if p.name != "summary.json"}
    missing = sorted(set(gts) - set(pages))
    if missing:
        raise SystemExit(f"{len(missing)} GT page(s) not in the combination, e.g. {missing[:3]}")
    predicted = checked_pages(predictions, images, coco_path, gts)
    boxes_of = {key: [b for b in boxes if b["label"] == label and b["score"] >= threshold]
                for key, boxes in predicted.items()}
    scores = {result: LocalizationScore() for result in RESULTS}
    combined_label = LocalizationScore()  # extent-or-label: named rooms without an extent count by label box
    seen = {"dropped_room": 0, "room_boxes": 0, "dropped_other": 0, "other_boxes": 0}
    named = {"named_rooms_with_extent": 0, "extent_on_own_gt_room": 0, "gt_rooms_named_and_extended": 0}
    for key, polygons in gts.items():
        page = pages[key]
        with_extent, on_own, hits = _named_extent_hits(page, polygons, iou)
        named["named_rooms_with_extent"] += with_extent
        named["extent_on_own_gt_room"] += on_own
        named["gt_rooms_named_and_extended"] += len(hits)
        image = images / page["image_file"]
        stem = Path(page["image_file"]).stem
        xm, dropped = _xmarva_split(page, boxes_of[key])
        for boxes, is_dropped in ((xm, False), (dropped, True)):
            for best in match_page(boxes, polygons).box_best:
                kind = "room" if best >= iou else "other"
                seen[f"{kind}_boxes"] += 1
                seen[f"dropped_{kind}"] += is_dropped
        comb_boxes, comb_texts, no_extent = _combined(page)
        score_localization([tuple(r["label_bbox"]) for r in page["rooms"]], polygons, iou, scores["pipeline"])
        score_localization([tuple(b) for b in xm], polygons, iou, scores["xmarva"])
        score_localization([tuple(b) for b in comb_boxes], polygons, iou, scores["combined"])
        score_localization([tuple(b) for b in comb_boxes] + [tuple(m.box) for m in no_extent],
                           polygons, iou, combined_label)
        for result, (items, found) in {
            "pipeline": _pipeline_items(page, polygons),
            "xmarva": _iou_items(xm, [None] * len(xm), polygons, iou),
            "combined": _iou_items(comb_boxes, comb_texts, polygons, iou),
        }.items():
            header = (f"{stem} | {result} | GT {sum(found)}/{len(polygons)} found (green) | "
                      f"{sum(i.colour == BOX_MATCHED for i in items)}/{len(items)} boxes on a room (blue)")
            if result == "combined":
                header += f" | {len(no_extent)} named rooms without extent (grey)"
                items = items + no_extent
            draw_page(image, polygons, found, items, max_side, out / result / f"{stem}.png", header)
    report = {
        "combined_dir": str(combined_dir), "label": label, "score_threshold": threshold, "iou": iou,
        "gt_pages": len(gts),
        "results": {r: {k: scores[r].to_dict()[k] for k in SCORED} for r in RESULTS},
        "named_extent": {**named, "gt_rooms": sum(len(p) for p in gts.values())},
        "metrics": {
            "pipeline": detection_metrics(None, scores["pipeline"], len(gts)),
            "xmarva": detection_metrics(scores["xmarva"], scores["xmarva"], len(gts)),
            "combined": detection_metrics(scores["combined"], combined_label, len(gts)),
        },
        "zone_filter": filter_metrics(seen["dropped_room"], seen["room_boxes"],
                                      seen["dropped_other"], seen["other_boxes"]),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--combined", type=Path, required=True, help="eval/room_combine.py output directory")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="the page images the predictions were made on")
    parser.add_argument("--label", required=True)
    parser.add_argument("--score-threshold", type=float, required=True)
    parser.add_argument("--iou", type=float, required=True)
    parser.add_argument("--max-side", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.combined, json.loads(args.predictions.read_text()), args.images,
                      RoomGtEvalConfig().gt_coco_path, args.label, args.score_threshold, args.iou,
                      args.max_side, args.out)
    print(json.dumps(report["results"], indent=1))


if __name__ == "__main__":
    main()
