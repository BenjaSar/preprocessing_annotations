"""Score a label-free room detector's predictions file against the room GT.

The fallback for skipped floor plans (SFT readiness rev 4) must beat what the
in-repo CubiCasa CNN scored on this domain before it is wired anywhere. Both
detectors write the same predictions JSON (eval/xmarva_predict.py,
eval/cubicasa_room_predict.py); this scores either with room_gt_eval's own
score_localization, so both numbers come from one protocol:
  extent_*  bbox IoU >= --iou against each GT polygon's box
  label_*   prediction centre inside a GT polygon

Thresholds are reported, never chosen: every --score-threshold given gets its
own row. A page whose image size differs from the GT image is refused, since
its boxes would be in another pixel space.

--breakdown-iou / --size-edge add a "breakdown" section over ALL predicted
boxes of the label (no score threshold), to show where recall is lost:
  recall_at_iou        GT rooms whose best box reaches each IoU level
  recall_by_size       the same at --iou, bucketed by GT box side
                       (sqrt of box area, in page pixels) at the given edges
  recall_by_document   the same at --iou, per source document
  score_quartiles      scores of boxes matched (best IoU >= --iou) vs not
A GT room counts here when ANY box reaches the level, so recall can sit a few
rooms above the rows' extent_recall, which credits only each box's best GT.
"""

import argparse
import bisect
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence

from PIL import Image

from preprocessing_annotations.config import RoomGtEvalConfig
from preprocessing_annotations.export.group_split import document_key
from report_io import emit_report
from room_gt_eval import (
    LocalizationScore, _bbox_iou, load_gt_polygons, page_key, score_localization,
)


def _gt_sizes(coco_path: Path) -> Dict[str, tuple]:
    data = json.loads(coco_path.read_text())
    return {page_key(img["file_name"]): (img["width"], img["height"]) for img in data["images"]}


def _ratio(hits: int, total: int) -> Optional[float]:
    return hits / total if total else None


def _quartiles(values: Sequence[float]) -> Optional[List[float]]:
    return [round(q, 4) for q in statistics.quantiles(values, n=4)] if len(values) >= 2 else None


class PageMatch(NamedTuple):
    """Best IoU of each GT room against any box, and of each box against any GT room."""
    gt_best: List[float]
    box_best: List[float]


def match_page(boxes: Sequence[Sequence[float]], polygons: Sequence[Any]) -> PageMatch:
    """One page's IoU matrix, reduced both ways (the breakdown's and the overlay's matching)."""
    ious = [[_bbox_iou(tuple(b), polygon) for polygon in polygons] for b in boxes]
    gt_best = [max((row[j] for row in ious), default=0.0) for j in range(len(polygons))]
    box_best = [max(row, default=0.0) for row in ious]
    return PageMatch(gt_best, box_best)


def breakdown(
    pages: Dict[str, List[Dict[str, Any]]], gts: Dict[str, list], label: str,
    iou: float, iou_levels: Sequence[float], size_edges: Sequence[float],
) -> Dict[str, Any]:
    """Where recall is lost, over every box of the label (no threshold)."""
    edges = sorted(size_edges)
    gt_best: List[float] = []
    by_size = [[0, 0] for _ in range(len(edges) + 1)]
    by_document: Dict[str, List[int]] = {}
    matched_scores: List[float] = []
    unmatched_scores: List[float] = []
    for key, polygons in gts.items():
        boxes = [b for b in pages[key] if b["label"] == label]
        document = by_document.setdefault(document_key(key), [0, 0])
        match = match_page([b["bbox"] for b in boxes], polygons)
        gt_best.extend(match.gt_best)
        for polygon, best in zip(polygons, match.gt_best):
            x1, y1, x2, y2 = polygon.bounds
            bucket = by_size[bisect.bisect_right(edges, ((x2 - x1) * (y2 - y1)) ** 0.5)]
            for counts in (bucket, document):
                counts[0] += 1
                counts[1] += best >= iou
        for b, best in zip(boxes, match.box_best):
            (matched_scores if best >= iou else unmatched_scores).append(b["score"])
    bounds = [None, *edges, None]
    return {
        "recall_at_iou": {str(level): _ratio(sum(b >= level for b in gt_best), len(gt_best))
                          for level in iou_levels},
        "recall_by_size": [{"side_from": bounds[i], "side_to": bounds[i + 1], "gt_rooms": n,
                            "recall": _ratio(hit, n)} for i, (n, hit) in enumerate(by_size)],
        "recall_by_document": {doc: {"gt_rooms": n, "recall": _ratio(hit, n)}
                               for doc, (n, hit) in sorted(by_document.items())},
        "score_quartiles": {"matched": _quartiles(matched_scores), "matched_boxes": len(matched_scores),
                            "unmatched": _quartiles(unmatched_scores), "unmatched_boxes": len(unmatched_scores)},
    }


def checked_pages(predictions: Dict[str, Any], images: Path, coco_path: Path, gts: Dict[str, list]):
    """Predictions keyed by page key; refuses missing GT pages and GT pages at another pixel size."""
    sizes = _gt_sizes(coco_path)
    pages = {page_key(name): boxes for name, boxes in predictions["pages"].items()}
    missing = sorted(set(gts) - set(pages))
    if missing:
        raise SystemExit(f"{len(missing)} GT page(s) have no predictions, e.g. {missing[:3]}")
    for name in predictions["pages"]:
        if page_key(name) not in sizes:
            continue  # a page without GT is never scored, so its size cannot mislead
        with Image.open(images / name) as img:
            if img.size != sizes[page_key(name)]:
                raise SystemExit(f"{name}: image {img.size} != GT {sizes[page_key(name)]}")
    return pages


def score(
    predictions: Dict[str, Any], images: Path, coco_path: Path, label: str,
    iou: float, thresholds: Sequence[float],
    breakdown_iou: Sequence[float] = (), size_edges: Sequence[float] = (),
) -> Dict[str, Any]:
    gts = load_gt_polygons(coco_path)
    pages = checked_pages(predictions, images, coco_path, gts)
    rows: List[Dict[str, Any]] = []
    for threshold in thresholds:
        total = LocalizationScore()
        for key, polygons in gts.items():
            boxes = [tuple(b["bbox"]) for b in pages[key] if b["label"] == label and b["score"] >= threshold]
            score_localization(boxes, polygons, iou, total)
        metrics = total.to_dict()
        rows.append({"score_threshold": threshold, **{k: metrics[k] for k in (
            "predictions", "gt_rooms", "extent_precision", "extent_recall", "extent_f1",
            "label_precision", "label_recall", "mean_iou_per_gt_room")}})
    report = {
        "model": predictions.get("model"),
        "cfg_options": predictions.get("cfg_options"),
        "label": label,
        "iou": iou,
        "gt_pages": len(gts),
        "pages_at_box_cap": None,
        "rows": rows,
    }
    if breakdown_iou or size_edges:
        report["breakdown"] = breakdown(pages, gts, label, iou, breakdown_iou, size_edges)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="the page images the predictions were made on")
    parser.add_argument("--label", required=True, help="predicted class scored as a room")
    parser.add_argument("--iou", type=float, required=True)
    parser.add_argument("--score-threshold", type=float, action="append", required=True)
    parser.add_argument("--breakdown-iou", type=float, action="append", default=[],
                        help="IoU level for the breakdown's recall_at_iou (repeatable)")
    parser.add_argument("--size-edge", type=float, action="append", default=[],
                        help="GT box side (page px) bucket edge for recall_by_size (repeatable)")
    parser.add_argument("--box-cap", type=int, help="detector's per-image box limit; pages that hit it are counted")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    predictions = json.loads(args.predictions.read_text())
    report = score(predictions, args.images, RoomGtEvalConfig().gt_coco_path,
                   args.label, args.iou, args.score_threshold, args.breakdown_iou, args.size_edge)
    if args.box_cap:
        report["pages_at_box_cap"] = sum(1 for boxes in predictions["pages"].values() if len(boxes) >= args.box_cap)
    emit_report(report, args.out)


if __name__ == "__main__":
    main()
