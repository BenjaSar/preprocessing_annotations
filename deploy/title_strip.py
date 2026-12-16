"""Title-strip zones for xmarva's room boxes: the band between a page edge and the sheet's
interior frame line, where a title block sits.

Why: on a sheet whose title fields match none of the zone patterns, xmarva's boxes
on the title block's cells survive every text-built zone -- an empty cell has no
text to match (747 3rd Ave E-201, plan/sft_readiness_check_2026-12-15 section 12:
4 of 29 kept boxes). The frame line that separates the title block from the
drawing is drawn even where the cells are empty.

Rule, per page:
  1. frame lines: ink runs spanning at least TABLE_BORDER_MAX_WIDTH_FRAC of the
     page (the fraction sft_validator._detect_ruled_tables treats as a sheet
     border), horizontal and vertical; ink is gray <= RoomFilterConfig's
     ink_binarise_max. Both are imported, never copied. Found by run length,
     not by a page-wide morphological opening (seconds per page on one thread;
     the lines found are compared in fallback_eval/title_strip_probe/);
  2. anchors: the page's layout-field zones (DATE, ISSUED FOR, REVISIONS, sheet
     codes ... -- the field family of ocr_extractor.layout_marker_zones). A strip
     is only ever built around an anchor, so a page without one gets none;
  3. for each anchor, on each side of the page its centre lies on, the band from
     that page edge to the nearest frame line past the anchor's centre, skipping
     the outermost line on that side (the opposite sheet border). No such line:
     no band. A band containing the page centre is not a margin and is refused.
     The thinnest remaining band is the anchor's strip.

Measured with the same rule (fallback_eval/title_strip_probe/probe_frame.py,
2026-12-15): 48 GT pages -- 16 strips, 0 of 1250 kept xmarva boxes and 0 of
1072 pipeline labels inside one; 562 batch3/4 pages -- 97 strips, 42 of 4463
labels inside, all viewed, all title-block text; 747 E-201 -- strip
[0, 0, 3000, 547], drops exactly the 4 title-block boxes.

Reads the page image only; writes nothing.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from preprocessing_annotations.automation.sft_validator import TABLE_BORDER_MAX_WIDTH_FRAC
from preprocessing_annotations.config import RoomFilterConfig
# The field pattern is private to ocr_extractor; layout_marker_zones builds the
# field family from it, so passing it only field tokens yields exactly that
# family's zones. Expose the family publicly the next time src/ is re-pinned.
from preprocessing_annotations.ingestion.ocr_extractor import (
    _LAYOUT_FIELD_PATTERN,
    TextDetection,
    layout_marker_zones,
)

Zone = List[float]


@dataclass(frozen=True)
class FrameLines:
    """Centre coordinates of the page's full-span ink runs, ascending."""
    horizontal: Tuple[float, ...]   # y of each horizontal line
    vertical: Tuple[float, ...]     # x of each vertical line


def field_anchor_zones(detections: Sequence[TextDetection]) -> List[Zone]:
    """The page's layout-field zones: clusters of title/revision-table field tokens."""
    fields = [d for d in detections if _LAYOUT_FIELD_PATTERN.search(d.text)]
    return [list(map(float, zone)) for zone in layout_marker_zones(fields)]


def find_frame_lines(
    gray: np.ndarray, ink_max: int, span_frac: float,
) -> FrameLines:
    """Ink runs at least `span_frac` of the page's width (horizontal) or height (vertical).

    A frame line is a connected group of such runs (8-connected, so a thick or
    double-drawn rule is one line); its position is its bounding box's centre.
    """
    height, width = gray.shape
    ink = gray <= ink_max
    return FrameLines(
        horizontal=_run_centres(ink, int(width * span_frac)),
        vertical=_run_centres(ink.T, int(height * span_frac)),   # a column of the page is a row of its transpose
    )


def _run_centres(ink: np.ndarray, min_length: int) -> Tuple[float, ...]:
    """Row centres of the groups of row-wise ink runs at least `min_length` long, ascending."""
    edges = np.diff(np.pad(ink, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    rows, starts = np.nonzero(edges == 1)
    _, ends = np.nonzero(edges == -1)       # row-major order: the n-th end closes the n-th start
    long_runs = (ends - starts) >= min_length
    runs = np.zeros(ink.shape, np.uint8)
    for row, start, end in zip(rows[long_runs], starts[long_runs], ends[long_runs]):
        runs[row, start:end] = 1
    count, _, stats, _ = cv2.connectedComponentsWithStats(runs, connectivity=8)
    return tuple(sorted(float(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] / 2)
                        for i in range(1, count)))


def strip_zones(lines: FrameLines, width: int, height: int, anchors: Sequence[Sequence[float]]) -> List[Zone]:
    """One strip per anchor that has one (module docstring, step 3); duplicates removed."""
    strips: List[Zone] = []
    for x1, y1, x2, y2 in anchors:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        # Lines past the anchor's centre, minus the outermost: that one is the opposite sheet border.
        below = [y for y in lines.horizontal if y > cy][:-1]
        above = [y for y in lines.horizontal if y < cy][1:]
        right = [x for x in lines.vertical if x > cx][:-1]
        left = [x for x in lines.vertical if x < cx][1:]
        candidates: List[Tuple[Zone, float]] = []   # (band, thickness)
        if below and cy < height / 2:
            candidates.append(([0.0, 0.0, float(width), min(below)], min(below)))
        if above and cy > height / 2:
            candidates.append(([0.0, max(above), float(width), float(height)], height - max(above)))
        if right and cx < width / 2:
            candidates.append(([0.0, 0.0, min(right), float(height)], min(right)))
        if left and cx > width / 2:
            candidates.append(([max(left), 0.0, float(width), float(height)], width - max(left)))
        margins = [c for c in candidates if not _contains(c[0], width / 2, height / 2)]
        if margins:
            band = min(margins, key=lambda c: c[1])[0]
            if band not in strips:
                strips.append(band)
    return strips


def title_strip_zones(image_path: Path, anchors: Sequence[Sequence[float]]) -> List[Zone]:
    """The page's title strips; [] without anchors (the image is then not read)."""
    if not anchors:
        return []
    with Image.open(image_path) as image:
        gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    lines = find_frame_lines(gray, RoomFilterConfig().ink_binarise_max, TABLE_BORDER_MAX_WIDTH_FRAC)
    return strip_zones(lines, width, height, anchors)


def _contains(zone: Sequence[float], x: float, y: float) -> bool:
    x1, y1, x2, y2 = zone
    return x1 < x < x2 and y1 < y < y2
