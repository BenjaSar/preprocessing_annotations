"""Draw a label-free room detector's boxes against the room GT, one PNG per page.

Shows what eval/fallback_room_eval.py counts, with its own matching
(match_page) at one operating point (--score-threshold, --iou):
  GT polygon   green = some kept box reaches --iou    red = missed
  kept box     blue  = reaches --iou with some GT room orange = unmatched
Boxes below the threshold and of other classes are not drawn.

Writes <out>/<page stem>.png (longest side scaled to --max-side) and
<out>/index.json with the per-page counts, worst recall first, so the pages
worth looking at come first. Summed over pages, the counts equal the
scorer's: matched boxes = extent precision numerator, matched GT rooms = the
breakdown's recall at --iou.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "deploy"))

from box_drawing import DrawnBox, draw_boxes  # noqa: E402  (DrawnBox re-exported for the scorer)
from fallback_room_eval import checked_pages, match_page  # noqa: E402
from preprocessing_annotations.config import RoomGtEvalConfig  # noqa: E402
from room_gt_eval import load_gt_polygons, page_key  # noqa: E402

GT_MATCHED = (0, 170, 0)
GT_MISSED = (220, 0, 0)
BOX_MATCHED = (0, 90, 255)
BOX_UNMATCHED = (255, 140, 0)


def _ratio(hits: int, total: int):
    return round(hits / total, 4) if total else None


def draw_page(
    image_path: Path, polygons: Sequence[Any], gt_found: Sequence[bool],
    items: Sequence[DrawnBox], max_side: int, out_path: Path, header: str,
) -> None:
    """GT outlines (green found / red missed), then each box in its own colour, then a header."""
    outlines = [(list(polygon.exterior.coords), GT_MATCHED if found else GT_MISSED)
                for polygon, found in zip(polygons, gt_found)]
    draw_boxes(image_path, items, max_side, out_path, header, outlines)


def render_page(
    image_path: Path, polygons: Sequence[Any], boxes: Sequence[Sequence[float]],
    iou: float, max_side: int, out_path: Path, caption: str,
) -> Dict[str, int]:
    """Draw one page with IoU matching; return its counts."""
    match = match_page(boxes, polygons)
    counts = {
        "gt_rooms": len(polygons), "gt_matched": sum(b >= iou for b in match.gt_best),
        "boxes": len(boxes), "boxes_matched": sum(b >= iou for b in match.box_best),
    }
    items = [DrawnBox(box, BOX_MATCHED if best >= iou else BOX_UNMATCHED) for box, best in zip(boxes, match.box_best)]
    header = (f"{caption} | GT {counts['gt_matched']}/{counts['gt_rooms']} found (green) | "
              f"boxes {counts['boxes_matched']}/{counts['boxes']} on a room (blue)")
    draw_page(image_path, polygons, [b >= iou for b in match.gt_best], items, max_side, out_path, header)
    return counts


def render(
    predictions: Dict[str, Any], images: Path, coco_path: Path, label: str,
    iou: float, threshold: float, max_side: int, out: Path,
) -> Dict[str, Any]:
    gts = load_gt_polygons(coco_path)
    pages = checked_pages(predictions, images, coco_path, gts)
    name_of = {page_key(name): name for name in predictions["pages"]}
    rows: List[Dict[str, Any]] = []
    for key, polygons in gts.items():
        name = name_of[key]
        boxes = [b["bbox"] for b in pages[key] if b["label"] == label and b["score"] >= threshold]
        png = out / f"{Path(name).stem}.png"
        counts = render_page(images / name, polygons, boxes, iou, max_side, png,
                             f"{Path(name).stem} | score>={threshold} IoU>={iou}")
        rows.append({"page": name, "png": png.name, **counts,
                     "recall": _ratio(counts["gt_matched"], counts["gt_rooms"]),
                     "precision": _ratio(counts["boxes_matched"], counts["boxes"])})
    rows.sort(key=lambda r: (r["recall"] is None, r["recall"] if r["recall"] is not None else 0, r["page"]))
    totals = {k: sum(r[k] for r in rows) for k in ("gt_rooms", "gt_matched", "boxes", "boxes_matched")}
    index = {
        "model": predictions.get("model"), "cfg_options": predictions.get("cfg_options"),
        "label": label, "iou": iou, "score_threshold": threshold,
        "totals": {**totals, "recall": _ratio(totals["gt_matched"], totals["gt_rooms"]),
                   "precision": _ratio(totals["boxes_matched"], totals["boxes"])},
        "pages": rows,
    }
    (out / "index.json").write_text(json.dumps(index, indent=1))
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="the page images the predictions were made on")
    parser.add_argument("--label", required=True, help="predicted class drawn as a room")
    parser.add_argument("--iou", type=float, required=True)
    parser.add_argument("--score-threshold", type=float, required=True, help="the one operating point drawn")
    parser.add_argument("--max-side", type=int, required=True, help="longest side of each output PNG, in px")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    index = render(json.loads(args.predictions.read_text()), args.images, RoomGtEvalConfig().gt_coco_path,
                   args.label, args.iou, args.score_threshold, args.max_side, args.out)
    print(json.dumps(index["totals"]))


if __name__ == "__main__":
    main()
