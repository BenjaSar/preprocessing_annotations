"""
OCR text extraction module for MEP floor plans.

This module extracts room labels, panel identifiers, and other text
from floor plan images using a configurable OCR backend (PaddleOCR by default)
with optional preprocessing. Supports both PaddleOCR (default) and EasyOCR (legacy).
"""

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

try:
    from ..config import OCRConfig
    from .ocr_adapter import OCRFactory, TextDetection as AdapterTextDetection
except ImportError:
    from config import OCRConfig
    from ocr_adapter import OCRFactory, TextDetection as AdapterTextDetection

logger = logging.getLogger(__name__)


class OCRError(Exception):
    """Raised when OCR processing fails."""

    pass


# ---------------------------------------------------------------------------
# Early-exclusion patterns – applied BEFORE spatial merging.
# These reject tokens that can never be a room label regardless of context.
# ---------------------------------------------------------------------------
_PANEL_PATTERN = re.compile(
    r"^PANEL\s*[A-Z0-9]?$", re.IGNORECASE
)
_EQUIPMENT_ONLY_PATTERN = re.compile(
    r"^(PANEL|SWITCHBOARD|TRANSFORMER|DISCONNECT|BREAKER|CIRCUIT|FEEDER|CONDUIT|RACEWAY)(\s+[A-Z0-9]+)?$",
    re.IGNORECASE,
)
_INSTRUCTION_PATTERN = re.compile(
    r"(contractor\s+to\s+verify|sensor\s+placement|take\s+off|use\s+\w+\s+for|"
    r"for\s+\w+\s+only|shall\s+(be|not)|must\s+(be|not)|as\s+directed|"
    r"refer\s+to|see\s+sheet|per\s+(code|nec|nfpa)|"
    r"installation|coordination|approved\s+equal|"
    # Numbered KEY NOTES sentences (verified via OCR: Masonic Heights sheet) —
    # imperative electrical-contractor instructions that carry no room name,
    # but were not excluded, so the KEY NOTES panel's zone under-covered its
    # own text block and left a phantom room candidate sitting on the notes.
    r"circuit\s+breaker|respective\s+feeder|rough-in|"
    r"occupancy\s+sensor|coverplate|unused\s+gangs)",
    re.IGNORECASE,
)
_DOCUMENTATION_PATTERN = re.compile(
    r"(general\s+notes|symbol\s+list|legend|title\s+block|drawing\s+index|"
    r"abbreviation|schedule|requirements\s+of|fdny|nec\s+\d|nfpa\s+\d|"
    r"electrical\s+(general|symbol|drawing|device|equipment|circuit|notes)|"
    r"national\s+electrical|distribution\s+equipment|building\s+management\s+system)",
    re.IGNORECASE,
)

# Vendor/BOM/notes-panel markers (verified present via OCR on real sheets:
# "AVI-ON BOM", "AVI-ON NOTES", standalone "NOTES:", "KEY NOTES"). These panels
# sit outside the floorplan drawing and must never seed a room.
_FORBIDDEN_ZONE_PATTERN = re.compile(
    r"(avi[\s-]*on|^bom$|^notes?\s*:?$|^key\s+notes\s*:?$|avi[\s-]*on\s+notes|avi[\s-]*on\s+bom)",
    re.IGNORECASE,
)

# AVI-ON BOM part-number rows (verified via OCR: "AVI-SEN-DUCM-24",
# "AVI-XPP-16A-1CH-CL2", "AVI-DC-PIR"). These equipment rows sit below the
# "AVI-ON BOM" header; excluding them lets the BOM exclusion zone extend over
# the whole schedule instead of just its header, so rooms mislocalized onto the
# table's lower rows are dropped (verified: 3 TOILET boxes over the AVI-XPP row,
# Violet-electrical p000). Anchored to the AVI- vendor prefix — no room name
# carries it, so real rooms are unaffected.
_BOM_PARTCODE_PATTERN = re.compile(r"^AVI-[A-Z0-9-]+$", re.IGNORECASE)

# Generic AIA-style title-block field labels. Not firm-specific — these are
# standard drawing title-block fields (verified present on both Kennedy/PARTNERS
# and Madison/MKDA sheets this session despite different architects). A firm's
# logo graphic always sits inside/adjacent to this field cluster, so banning
# the cluster bans the logo by proxy without needing image/graphic detection.
_TITLE_BLOCK_PATTERN = re.compile(
    r"(project\s+name|project\s+no|sheet\s+no|sheet\s+name|drawing\s+no|"
    r"drawing\s+title|drawn\s+by|checked\s+by|approved\s+by|seal\s*&?\s*signature|"
    r"issues?\s*/\s*revisions|key\s+plan|architect\s+of\s+record|^owner$|^consultant$)",
    re.IGNORECASE,
)

# Street / avenue name labels sit OUTSIDE the building footprint (sidewalk,
# right-of-way). Boxes localised onto them are mislocalized (verified: Rockaway
# p001 giant TYPE-A1 boxes over "ROCKAWAY AVE (NARROW ST)"). Full street words
# match anywhere. The abbreviations "ST"/"AV" match ONLY when preceded by a name
# word in the same token (e.g. "29TH ST", "622.45TH ST") — a bare standalone
# "ST"/"AV" is a mis-split OCR fragment, not a street (verified: a stray "ST"
# split from "STORAGE" formed a spurious drawing zone that dropped a real room).
_STREET_PATTERN = re.compile(
    r"\b(avenue|ave|street|blvd|boulevard)\b|\S+\s+st\.?$|\S+\s+av\.?$|narrow\s+st",
    re.IGNORECASE,
)

# Intellectual-property / legal-boilerplate statement text. Firm-agnostic phrases
# (verified present via OCR: "Statement of Intellectual Property", "without the
# written consent", "PARTNERS in Architecture, PLC" copyright block). These sit in
# the title-block/logo margin outside the drawing; a box localised onto them is
# mislocalized (verified: Violet FLAT p002 giant CORRIDOR over this block).
# Phrases chosen to have no floor-plan-room collision.
_IP_STATEMENT_PATTERN = re.compile(
    r"(intellectual\s+propert|statement\s+of\s+intellectual|written\s+consent|"
    r"all\s+rights\s+reserved|not\s+to\s+be\s+(used|reproduced)|"
    r"copyright|©|in\s+architecture)",
    re.IGNORECASE,
)

# Electrical panel schedule boilerplate fields (verified present via OCR on a
# real sheet: "PANEL P3A" table containing "MOUNTING", "NEMA 3R", "DOUBLE LUG",
# "FEED THRU", "200% NEUTRAL", "I/G BUS", "VOLTS", "PHASE", "WIRE", "MAIN",
# "MLO", "A.I.C."). None of this table's own row/column-header text (numeric
# circuit loads, single-letter column abbreviations like the "K"/"I"/"T" stack
# in a "LTG/CONV/KIT/RECP/MISC" header row) was previously classified as an
# excluded token, so compute_exclusion_zones() never formed a zone over the
# table at all (needs >= min_cluster_tokens=3 excluded tokens in proximity) --
# a room label mislocalized onto the table (e.g. "K" -> CAFETERIA, sitting on
# the "KIT" column header) survived undetected. These phrases are corpus-wide
# rare (2-5 of 147 pages checked) and specific to panel-schedule templates --
# no collision risk with room names or general architectural notes.
_ELECTRICAL_SCHEDULE_FIELD_PATTERN = re.compile(
    r"(\bNEMA\b|DOUBLE\s+LUG|FEED\s+THRU|I\s*/\s*G\s+BUS|200\s*%\s*NEUTRAL|\bMLO\b)",
    re.IGNORECASE,
)


# Column headers of a lighting/fixture legend. Measured on
# sprint1_verify55 "Lesisure Town Clubhouse Lighting_page005": that sheet's
# left strip is a legend whose header row reads MARK / VOLT / MOUNT /
# WALL-CEILING, and whose rows then read 120 / SURFACE / HANGING / FAN. Its
# row labels survived as rooms ("BREAK ROOM" 155x116 at x=193, "STAIR 2"
# 140x85, "BD") because the only already-excluded token there was LEGEND --
# one token, under compute_exclusion_zones' 3-token cluster minimum, so no
# zone formed and all 5 zones on that page sat at x >= 1304.
#
# Scoped to header words rather than row contents on purpose: a zone still
# needs min_cluster_tokens of these clustered together, so a stray MOUNT or
# VOLT elsewhere in a drawing cannot create one on its own.
_LEGEND_HEADER_PATTERN = re.compile(
    r"^(MARK|VOLT|MOUNT|WALL\s*[/\-]\s*CEILING)$",
    re.IGNORECASE,
)


# Layout-sheet markers: logos, revision/reference tables and sheet reference
# codes. Measured on the 48 GT pages of the shipped run (plan doc
# xmarva_room_fallback_improvement_2026-12-09 sections 16-17): every xmarva room
# box left on the Avi-on logo carries "Layout Done By" and/or "(Bluetooth)
# Lighting Controls" in STEP 3's OCR (often noisy: "ayout Done By:", "ootho
# Lighting Controls"); every one left on a revision table carries DATE, dates,
# "ISSUED FOR ...", "REVISIONS" or "SHEET TITLE:". None of these passes
# _is_excluded_token, so no zone ever covered them.
#
# Used ONLY by layout_marker_zones(), which the room-combine step
# (deploy/combine_zones.py) adds to a page's saved zones for xmarva's boxes.
# Neither _is_excluded_token nor compute_exclusion_zones consults them, so label
# candidates and the zones that filter them are unchanged.
#
# Logo text forms a zone alone (a logo carries one or two of these tokens).
_LAYOUT_STRONG_MARKER_PATTERN = re.compile(
    r"(ayout\s*done\s*by|lighting\s*contro)",
    re.IGNORECASE,
)
# Table fields and sheet codes form a zone only as a cluster of
# min_cluster_tokens, like the pipeline's own generic tokens. A sheet code needs
# a letter prefix and exactly two decimals ("E-201.00", "E2.00C"), so room
# numbers such as "C-113" or "B105C" never match.
_LAYOUT_FIELD_PATTERN = re.compile(
    r"(^date:?$|issued\s+for|\brevisions?\b|submissions|sheet\s*title|"
    r"^\d{1,2}[./]\d{1,2}[./]\d{2,4}$|^[A-Z]{1,2}-?\d{1,3}\.\d{2}[A-Z]?$)",
    re.IGNORECASE,
)


# OCR splits the logo's "Lighting Controls" ("hoLighting", "Lighting"). Such a
# fragment joins a logo cluster and widens its zone over the graphic between the
# two text lines (measured: Masonic FLAT p001/p003), but never forms a zone alone.
_LOGO_FRAGMENT_PATTERN = re.compile(r"lighting$", re.IGNORECASE)

# Shared by the pipeline's zones and the layout-marker pass.
_CLUSTER_RADIUS = 300
_ZONE_PAD = 50


def _cluster_by_proximity(detections: List["TextDetection"], radius: float) -> List[List["TextDetection"]]:
    """Greedy single-link clustering: a token joins the first cluster holding a
    member within `radius` on both axes (centroid to centroid)."""
    clusters: list = []   # each entry = list of TextDetection
    for det in detections:
        # det.bbox is 4 corner points [[x,y],...], not flat (x,y,w,h) — use
        # the existing quad-aware centroid helper (matches _bbox_distance,
        # _same_line elsewhere in this file). The previous flat unpack
        # crashed with "unsupported operand type(s) for //: 'list' and 'int'".
        cx, cy = _centroid(det.bbox)
        placed = False
        for cluster in clusters:
            for member in cluster:
                mx, my = _centroid(member.bbox)
                if abs(cx - mx) <= radius and abs(cy - my) <= radius:
                    cluster.append(det)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            clusters.append([det])
    return clusters


def _padded_bbox(cluster: List["TextDetection"], pad: int) -> Tuple[int, int, int, int]:
    """The cluster's bounding rectangle, expanded by `pad` (clamped at 0)."""
    xs = [p[0] for d in cluster for p in d.bbox]
    ys = [p[1] for d in cluster for p in d.bbox]
    return (max(0, min(xs) - pad), max(0, min(ys) - pad), max(xs) + pad, max(ys) + pad)


def layout_marker_zones(
    detections: List["TextDetection"], min_cluster_tokens: int = 3,
) -> List[Tuple[int, int, int, int]]:
    """Zones over logos and revision/reference tables, one marker family at a time.

    Families are clustered apart so a logo and a neighbouring table never merge
    into one rectangle over the drawing between them (measured: Bradley Fair
    page000, a merged logo+revision cluster covered part of the MAIL ROOM).
    """
    logo = [d for d in detections
            if _LAYOUT_STRONG_MARKER_PATTERN.search(d.text) or _LOGO_FRAGMENT_PATTERN.search(d.text)]
    zones = [
        _padded_bbox(cluster, _ZONE_PAD)
        for cluster in _cluster_by_proximity(logo, _CLUSTER_RADIUS)
        if any(_LAYOUT_STRONG_MARKER_PATTERN.search(d.text) for d in cluster)
    ]
    fields = [d for d in detections if _LAYOUT_FIELD_PATTERN.search(d.text)]
    zones += [
        _padded_bbox(cluster, _ZONE_PAD)
        for cluster in _cluster_by_proximity(fields, _CLUSTER_RADIUS)
        if len(cluster) >= min_cluster_tokens
    ]
    return zones


def _is_excluded_token(text: str) -> bool:
    """Return True if the raw OCR text should never become a room candidate."""
    return bool(
        _LEGEND_HEADER_PATTERN.match(text.strip())
        or _PANEL_PATTERN.match(text)
        or _EQUIPMENT_ONLY_PATTERN.match(text)
        or _INSTRUCTION_PATTERN.search(text)
        or _DOCUMENTATION_PATTERN.search(text)
        or _FORBIDDEN_ZONE_PATTERN.search(text)
        or _BOM_PARTCODE_PATTERN.match(text)
        or _TITLE_BLOCK_PATTERN.search(text)
        or _STREET_PATTERN.search(text)
        or _IP_STATEMENT_PATTERN.search(text)
        or _ELECTRICAL_SCHEDULE_FIELD_PATTERN.search(text)
    )


def _normalized_bbox_to_quad(bbox: Tuple[float, float, float, float]) -> List[List[int]]:
    """Convert normalized bbox [x1, y1, x2, y2] to quadrilateral [[x,y], [x,y], [x,y], [x,y]].
    
    Args:
        bbox: (x1, y1, x2, y2) - top-left and bottom-right corners
        
    Returns:
        [[x1,y1], [x2,y1], [x2,y2], [x1,y2]] - counter-clockwise from top-left
    """
    x1, y1, x2, y2 = bbox
    return [[int(x1), int(y1)], [int(x2), int(y1)], [int(x2), int(y2)], [int(x1), int(y2)]]


def _centroid(bbox_points: List[List[int]]) -> Tuple[float, float]:
    """Return (cx, cy) centroid of a 4-point polygon bbox."""
    xs = [p[0] for p in bbox_points]
    ys = [p[1] for p in bbox_points]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _rect_gap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """(dx, dy) gap between two rects along each axis; 0 if they overlap on that axis."""
    dx = max(a[0] - b[2], b[0] - a[2], 0)
    dy = max(a[1] - b[3], b[1] - a[3], 0)
    return dx, dy


def _group_titleblock_zones(
    titleblock_zones: List[Tuple[int, int, int, int]],
    radius: float,
) -> List[List[Tuple[int, int, int, int]]]:
    """R3 (2026-09-14): group title-block-pattern zones by physical proximity
    before unioning them, instead of unioning every title-block match on the
    page unconditionally.

    Verified defect (220301_Elect_plans_05_page001, full-res visual + code
    read): the page's real title block is a narrow column on the RIGHT edge,
    but a second, unrelated title-block-pattern match elsewhere on the page
    (e.g. a footer stamp) got unioned into the same bbox before extension,
    making the union's width span nearly the full page -- which
    `_extend_titleblock_zone` then extended from x=0, producing a zone
    `[0, 363, 4500, 3046]` that swallowed the entire floor plan (40 raw rooms,
    all real, all lost). Confirmed systemic, not a one-page fluke: 8/141
    pages corpus-wide have an exclusion zone covering >30% of page area.

    Reuses the same proximity radius as the token-level clustering above it
    (`_CLUSTER_RADIUS`) so "close enough to be one title strip" means the same
    thing at both stages. Greedy single-link grouping, same structure as the
    token clustering: a zone joins a group if it is within `radius` of ANY
    existing member on both axes.
    """
    groups: List[List[Tuple[int, int, int, int]]] = []
    for zone in titleblock_zones:
        placed = False
        for group in groups:
            for member in group:
                dx, dy = _rect_gap(zone, member)
                if dx <= radius and dy <= radius:
                    group.append(zone)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            groups.append([zone])
    return groups


def _extend_titleblock_zone(
    titleblock_zones: List[Tuple[int, int, int, int]],
    image_width: int,
    image_height: int,
    near_edge_only: bool,
) -> Tuple[int, int, int, int]:
    """Extend the union of ONE title-block strip's field zones to the page
    edge along the strip's long axis.

    A firm's logo graphic sits inside/adjacent to the title-block field cluster
    (see _TITLE_BLOCK_PATTERN) but carries no OCR text, so proximity clustering
    leaves an uncovered gap between the field text and the page corner. A room
    box mislocalized onto the logo therefore survives (verified: Violet/Masonic
    FLAT p003, a CORRIDOR/CLASSROOM over the top-left logo). Extending the field
    region to the page edge along the strip closes that gap.

    The strip's long axis is the dimension with the larger span: a horizontal
    title strip (top/bottom margin) is extended across the full page width; a
    vertical strip (side-column title block) across the full page height. The
    short axis stays at the detected field extent, so floor-plan content beyond
    the margin strip is never covered.

    Callers MUST pass zones from a single spatially-coherent title-block strip
    (see `_group_titleblock_zones`) -- unioning disjoint, unrelated title-block
    matches from opposite sides of the page before calling this produces a
    union wide/tall enough to make the wrong axis "win", extending a narrow
    real title strip's zone across the entire page (verified defect, see
    `_group_titleblock_zones`'s docstring).
    """
    x1 = min(z[0] for z in titleblock_zones)
    y1 = min(z[1] for z in titleblock_zones)
    x2 = max(z[2] for z in titleblock_zones)
    y2 = max(z[3] for z in titleblock_zones)
    if (x2 - x1) >= (y2 - y1):
        if not near_edge_only:
            return (0, y1, image_width, y2)
        return (0, y1, x2, y2) if x1 <= image_width - x2 else (x1, y1, image_width, y2)
    if not near_edge_only:
        return (x1, 0, x2, image_height)
    return (x1, 0, x2, y2) if y1 <= image_height - y2 else (x1, y1, x2, image_height)


def _bbox_distance(a_points: List[List[int]], b_points: List[List[int]]) -> float:
    """Euclidean distance between the centroids of two polygon bboxes."""
    ax, ay = _centroid(a_points)
    bx, by = _centroid(b_points)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _same_line(a_points: List[List[int]], b_points: List[List[int]],
               y_tolerance: int = 20) -> bool:
    """True if the two detections are on the same horizontal text line."""
    ay = _centroid(a_points)[1]
    by = _centroid(b_points)[1]
    return abs(ay - by) <= y_tolerance


# ── Rotated-sheet OCR recovery ───────────────────────────────────────────────
# Some floor-plan sheets have the drawing (and its room labels) rotated 90° while
# the title block stays horizontal. PaddleOCR's angle classifier only handles
# 0°/180° (verified: label_list=["0","180"] in installed source), so 90°-rotated
# labels come back garbled. Rotating the whole image 90° brings those labels to
# a readable orientation; re-running OCR recovers them. A second pass is ADDITIVE
# — the original pass (horizontal title block etc.) is untouched.
#
# ROTATION_TEXT_VERTICAL_FRAC: a sheet is treated as rotated when this fraction
# of its multi-char text detections are taller-than-wide (vertical). Data-derived
# — measured over 58 sheets the split was bimodal with an empty band between
# 3.4% (not rotated) and 94.7% (rotated); the cut sits in that empty middle.
# ROTATION_MIN_TOKENS: guard against judging orientation from too few detections.
ROTATION_TEXT_VERTICAL_FRAC = 0.5
ROTATION_MIN_TOKENS = 10
_ROTATION_MIN_TOKEN_LEN = 3


def _vertical_text_fraction(detections: List["TextDetection"]) -> float:
    """Fraction of multi-char detections whose bbox is taller than wide.

    Near 1.0 on a 90°-rotated sheet, near 0.0 on a normal one. Returns 0.0 when
    there are too few tokens to judge (caller also guards on ROTATION_MIN_TOKENS).
    """
    considered = 0
    vertical = 0
    for d in detections:
        if len(d.text.strip()) < _ROTATION_MIN_TOKEN_LEN:
            continue
        xs = [p[0] for p in d.bbox]
        ys = [p[1] for p in d.bbox]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        if w <= 0:
            continue
        considered += 1
        if h > w:
            vertical += 1
    return (vertical / considered) if considered else 0.0


def _inverse_cw90_quad(quad: List[List[int]], orig_height: int) -> List[List[int]]:
    """Map a quad from a cv2 ROTATE_90_CLOCKWISE image back to original space.

    Verified empirically for cv2.ROTATE_90_CLOCKWISE: a point (nx, ny) in the
    rotated image came from original (ny, H-1-nx), where H is the ORIGINAL height.
    """
    return [[ny, (orig_height - 1) - nx] for (nx, ny) in quad]


class OCRError(Exception):
    """Raised when OCR processing fails."""

    pass


@dataclass
class RoomCandidate:
    """
    Represents a detected room label from OCR.

    IMMUTABILITY CONTRACT: room_name field is IMMUTABLE. It contains the original
    detected text from OCR and must NEVER be modified by downstream stages.
    
    If abbreviations are expanded (e.g., "BR" → "BEDROOM"), the expansion is
    tracked in the name_expanded field, not in room_name.

    Attributes:
        bbox: Bounding box as (x, y, width, height).
        room_number: Detected room number (e.g., "113", "S1.100").
        room_name: Detected room name (e.g., "BR", "MECH RM A") — IMMUTABLE.
        confidence: OCR confidence score (0.0 to 1.0).
        raw_text: Original text before classification.
        name_expanded: Abbreviation expansion if applicable (e.g., "BR" → "BEDROOM").
    """

    bbox: Tuple[int, int, int, int]
    room_number: str
    room_name: str  # ← IMMUTABLE — original OCR text only
    confidence: float
    raw_text: str = ""
    name_expanded: Optional[str] = None  # ← Expansion tracking only


@dataclass
@dataclass
class TextDetection:
    """
    Raw text detection result.

    Attributes:
        bbox: Bounding box as list of 4 corner points [[x,y], [x,y], [x,y], [x,y]].
        text: Detected text string.
        confidence: Detection confidence (0.0 to 1.0).
    """

    bbox: List[List[int]]
    text: str
    confidence: float


class MEPTextExtractor:
    """
    Extract text from floor plan images using pluggable OCR backends + domain-specific heuristics.

    This module handles all aspects of OCR-based text extraction:
      - image preprocessing (adaptive CLAHE)
      - raw text detection via configurable backend (EasyOCR or PaddleOCR)
      - room candidate identification (vertical stack merging, regex filters)
      - abbreviation recovery
      - room number ↔ room name linking

    Usage:
        config = OCRConfig(backend='paddleocr')  # or 'easyocr'
        extractor = MEPTextExtractor(config)
        candidates, raw_detections = extractor.extract_and_find_rooms("path/to/image.png")

    Attributes:
        config: OCRConfig instance for all settings.
        _ocr_backend: Lazy-initialized OCR backend (EasyOCR or PaddleOCR).
    """

    def __init__(self, config: OCRConfig):
        """Initialize the text extractor with OCR configuration.

        Args:
            config: OCRConfig instance containing model/preprocessing parameters.
                    The backend field determines which OCR engine to use ('easyocr' or 'paddleocr').
        """
        self.config = config
        self._ocr_backend = None

        # Compile patterns for efficiency
        self._room_number_pattern = re.compile(
            self.config.room_number_pattern, re.IGNORECASE
        )
        self._room_name_patterns = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in self.config.room_name_patterns
        ]
        self._room_name_placeholder_pattern = re.compile(
            self.config.room_name_placeholder_pattern
        )

    def strip_room_name_placeholders(self, text: str) -> str:
        """`text` without the drawing's own placeholder marks around a room
        name -- see OCRConfig.room_name_placeholder_pattern."""
        return " ".join(self._room_name_placeholder_pattern.sub(" ", text).split())

    def is_room_name(self, text: str) -> bool:
        """True when `text` matches one of OCRConfig.room_name_patterns."""
        name = self.strip_room_name_placeholders(text)
        return any(p.search(name) for p in self._room_name_patterns)

    def matches_room_label(self, text: str) -> bool:
        """True when `text` on its own is a room number or a room name."""
        return bool(self._room_number_pattern.match(text)) or self.is_room_name(text)

    def release(self) -> None:
        """Drop the OCR backend and return its native heap to the OS.

        PaddleOCR's CPU inference allocates a large glibc-arena pool that persists
        for the life of the process; dropping the Python object + gc reclaims only
        part of it, so malloc_trim(0) is needed to hand the rest back. Called once
        the OCR pass is complete so the freed memory is available before the VLM
        loads. No-op-safe: tolerates a non-glibc libc.
        """
        backend = self._ocr_backend
        if backend is not None and getattr(backend, "ocr", None) is not None:
            backend.ocr = None
        self._ocr_backend = None
        import gc
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError) as exc:
            logger.debug(f"malloc_trim unavailable ({exc}); relying on gc only")

    @property
    def ocr_backend(self):
        """Lazy initialization of OCR backend (EasyOCR or PaddleOCR)."""
        if self._ocr_backend is None:
            try:
                self._ocr_backend = OCRFactory.create(self.config)
                logger.info(
                    f"Initialized OCR backend: {self.config.backend} "
                    f"with languages={self.config.languages}, device={self.config.device}"
                )
            except Exception as e:
                raise OCRError(f"Failed to initialize OCR backend '{self.config.backend}': {e}") from e
        return self._ocr_backend

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Apply adaptive preprocessing to improve OCR accuracy on floor plans.

        Changes vs previous version:
        - CLAHE clip limit is now adapted to image contrast (std-dev based).
          High-contrast images (std > 60) get a mild clip (1.5) to avoid
          over-sharpening that causes OCR hallucinations at symbol edges.
          Low-contrast images (faint blueprints) get aggressive clip (3.5)
          to make faint text legible.
        - Previously used a fixed clipLimit=2.0 for all images regardless
          of source contrast, producing over-processing or under-processing.

        Args:
            image: Input image as BGR numpy array.

        Returns:
            Preprocessed grayscale image.
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Adaptive CLAHE: choose clip limit based on image contrast.
        std = float(gray.std())
        if std > 60:
            clip_limit = 1.5   # high-contrast scan → mild enhancement
        elif std > 30:
            clip_limit = 2.0   # normal contrast → default
        else:
            clip_limit = 3.5   # low-contrast / faint blueprint → aggressive

        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=self.config.clahe_grid_size,
        )
        enhanced = clahe.apply(gray)

        # Denoise while preserving edges
        denoised = cv2.bilateralFilter(enhanced, 9, 75, 75)

        return denoised

    def extract_text(self, image_path: str | Path) -> List[TextDetection]:
        """
        Extract all text with bounding boxes from an image.

        This method:
        1. Loads the image from disk
        2. Applies optional preprocessing (adaptive CLAHE)
        3. Runs the configured OCR backend (EasyOCR or PaddleOCR)
        4. Filters by length-aware confidence thresholds
        5. Returns normalized TextDetection objects

        Args:
            image_path: Path to the image file.

        Returns:
            List of TextDetection objects with bbox in [x1, y1, x2, y2] format.

        Raises:
            OCRError: If image cannot be loaded or OCR fails.
        """
        image_path = Path(image_path)

        if not image_path.exists():
            raise OCRError(f"Image file not found: {image_path}")

        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise OCRError(f"Failed to load image: {image_path}")

        # Optional preprocessing
        if self.config.preprocess:
            processed = self.preprocess_image(image)
        else:
            processed = image

        tile_max = getattr(self.config, "ocr_tile_max_px", 0) or 0
        if tile_max > 0 and max(processed.shape[0], processed.shape[1]) > tile_max:
            detections = self._detect_tiled(processed, tile_max, image_path.name)
        else:
            detections = self._detect_on_image(processed, image_path.name)

        logger.debug(f"Extracted {len(detections)} text regions from {image_path.name}")
        return detections

    def _detect_on_image(self, image: np.ndarray, label: str) -> List["TextDetection"]:
        """Run the OCR backend + length filter + rotated-sheet recovery on one
        (already-preprocessed) image, returning detections in that image's own
        pixel coordinates. Shared by the single-pass and tiled paths.
        """
        try:
            from ..orchestration.mlflow_tracking import traced
            with traced("ocr.extract_text", "TOOL"):
                raw_detections = self.ocr_backend.extract_text(image)
        except Exception as e:
            raise OCRError(f"OCR failed on {label}: {e}") from e

        detections = self._length_conf_filter(raw_detections)

        # Rotated-sheet recovery (additive): if this image's text is
        # predominantly vertical, its drawing labels are 90°-rotated and OCR
        # read them garbled. Rotate 90° CW, re-OCR, map boxes back, and ADD them.
        # The original detections are never removed.
        if (len(detections) >= ROTATION_MIN_TOKENS
                and _vertical_text_fraction(detections) >= ROTATION_TEXT_VERTICAL_FRAC):
            rotated = self._extract_rotated_detections(image)
            if rotated:
                logger.info(
                    f"Rotated-sheet recovery: {label} — added "
                    f"{len(rotated)} detections from 90° pass"
                )
                detections.extend(rotated)
        return detections

    def _detect_tiled(
        self, image: np.ndarray, tile_max: int, label: str
    ) -> List["TextDetection"]:
        """Detect text by splitting a large page into overlapping tiles, running
        detection on each tile, and remapping boxes to full-image coordinates.

        Bounds PaddleOCR-CPU peak memory (which scales with input area) without
        downscaling — each tile is detected at full resolution. Backend-agnostic.
        Adjacent-tile duplicates from the overlap are removed.
        """
        try:
            from .tile_splitter import TileSplitter
        except ImportError:
            from tile_splitter import TileSplitter

        h, w = image.shape[0], image.shape[1]
        cols = max(1, math.ceil(w / tile_max))
        rows = max(1, math.ceil(h / tile_max))
        overlap = getattr(self.config, "ocr_tile_overlap_pct", 0.10)
        splitter = TileSplitter(cols=cols, rows=rows, overlap_pct=overlap)

        pil_image = Image.fromarray(image)
        merged: List["TextDetection"] = []
        for tile_img, meta in splitter.split(pil_image):
            tile_arr = np.asarray(tile_img)
            tile_dets = self._detect_on_image(tile_arr, f"{label}[{meta.col},{meta.row}]")
            for det in tile_dets:
                merged.append(self._offset_detection(det, meta.x_offset, meta.y_offset))
        logger.info(
            f"OCR tiling: {label} {w}x{h} -> {cols}x{rows} tiles "
            f"(overlap={overlap:.0%})"
        )
        return self._dedupe_detections(merged)

    @staticmethod
    def _offset_detection(
        det: "TextDetection", x_offset: int, y_offset: int
    ) -> "TextDetection":
        """Translate a tile-local detection's quad into full-image coordinates."""
        shifted = [[p[0] + x_offset, p[1] + y_offset] for p in det.bbox]
        return TextDetection(bbox=shifted, text=det.text, confidence=det.confidence)

    @staticmethod
    def _dedupe_detections(
        detections: List["TextDetection"], center_tol: int = 20
    ) -> List["TextDetection"]:
        """Drop duplicate detections produced in tile-overlap regions: same text
        whose box centroids are within `center_tol` px. Keeps the higher
        confidence one. center_tol is a small pixel tolerance, not a tuned value.
        """
        kept: List["TextDetection"] = []
        for det in sorted(detections, key=lambda d: d.confidence, reverse=True):
            cx, cy = _centroid(det.bbox)
            dup = False
            for k in kept:
                if k.text == det.text:
                    kx, ky = _centroid(k.bbox)
                    if abs(cx - kx) <= center_tol and abs(cy - ky) <= center_tol:
                        dup = True
                        break
            if not dup:
                kept.append(det)
        return kept

    def _length_conf_filter(self, raw_detections) -> List["TextDetection"]:
        """Apply length-aware confidence thresholds + convert bbox to quad.

        OCR models underestimate confidence for short tokens (less context), so
        abbreviations like BR/LR at 0.6 are often correct while a 20-char token at
        0.6 is likely garbled; single chars need high confidence to avoid spurious
        symbol detections. Shared by the primary and rotated OCR passes.
        """
        MIN_CONF_BY_LEN = {1: 0.85, 2: 0.70, 3: 0.65, 4: 0.60}
        DEFAULT_MIN_CONF = self.config.confidence_threshold  # 0.50
        out = []
        for detection in raw_detections:
            min_conf = MIN_CONF_BY_LEN.get(len(detection.text.strip()), DEFAULT_MIN_CONF)
            if detection.confidence >= min_conf:
                out.append(
                    TextDetection(
                        bbox=_normalized_bbox_to_quad(detection.bbox),
                        text=detection.text,
                        confidence=detection.confidence,
                    )
                )
        return out

    def _extract_rotated_detections(self, image) -> List["TextDetection"]:
        """Run OCR on the image rotated 90° CW; map detections to original space.

        Recovers 90°-rotated drawing labels PaddleOCR cannot read in place. Bboxes
        are inverse-transformed back to the original (pre-rotation) coordinate
        frame so downstream consumers stay in one coordinate space. Returns [] on
        failure — recovery must never break the primary pass.
        """
        try:
            orig_height = image.shape[0]
            rotated_image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            raw = self.ocr_backend.extract_text(rotated_image)
            mapped = []
            for det in self._length_conf_filter(raw):
                mapped.append(
                    TextDetection(
                        bbox=_inverse_cw90_quad(det.bbox, orig_height),
                        text=det.text,
                        confidence=det.confidence,
                    )
                )
            return mapped
        except Exception as exc:  # noqa: BLE001 — recovery is best-effort, never fatal
            logger.warning(f"Rotated-sheet OCR recovery skipped: {exc}")
            return []

    def find_room_candidates(
        self, detections: List[TextDetection]
    ) -> List[RoomCandidate]:
        """
        Identify text detections that represent room labels.

        Pipeline:
        1. Exclude panel / equipment / documentation tokens early.
        2. Merge adjacent same-line tokens into compound labels
           (e.g. "BUILDING" + "STORAGE" → "BUILDING STORAGE").
        3. Classify merged tokens as room-number or room-name.
        4. Spatially link orphan room-numbers to their nearest room-name.

        Args:
            detections: List of TextDetection objects from extract_text().

        Returns:
            List of RoomCandidate objects for detected room labels.
        """
        # ------------------------------------------------------------------ #
        # Step 1: Early exclusion                                              #
        # ------------------------------------------------------------------ #
        surviving = [d for d in detections if not _is_excluded_token(d.text)]
        excluded = len(detections) - len(surviving)
        if excluded:
            logger.debug(f"Early exclusion removed {excluded} non-room tokens")

        # ------------------------------------------------------------------ #
        # Step 2: Compound-label merging                                       #
        #                                                                      #
        # Floor plan labels appear in TWO spatial arrangements:               #
        #   (a) Horizontal: "BUILDING STORAGE" side-by-side on one line       #
        #   (b) Vertical stack:  FIRE          ← separate OCR tokens          #
        #                        PUMP          ← on different text lines       #
        #                        ROOM          ← horizontal merge misses these #
        #                                                                      #
        # Root cause of missing compound rooms (confirmed 2026-02-23):        #
        # _merge_compound_labels only chains tokens whose centroids are within #
        # Y_LINE_TOLERANCE=20px — i.e., horizontally adjacent on the same     #
        # text row.  Vertically stacked labels span multiple rows so          #
        # _same_line() returns False and they never enter the same chain.     #
        # "FIRE"/"PUMP"/"ROOM" each fail every room pattern individually, so  #
        # all three are discarded in Step 3 classification.                   #
        #                                                                      #
        # Fix: run _merge_vertical_stacks FIRST (Step 2a), then the existing  #
        # horizontal merge (Step 2b) on the result.  Two-pass coverage        #
        # reconstructs all compound labels regardless of layout orientation.  #
        # ------------------------------------------------------------------ #
        _base_dpi = 200
        _current_dpi = getattr(getattr(self, "config", None), "dpi", _base_dpi) or _base_dpi
        MERGE_X_THRESHOLD = int(120 * _current_dpi / _base_dpi)
        Y_LINE_TOLERANCE = 20     # pixels; same-line check (horizontal pass)

        # Step 2a: Vertical-stack merging (new — handles FIRE/PUMP/ROOM etc.)
        after_vertical = self._merge_vertical_stacks(surviving, dpi=_current_dpi)

        # Step 2b: Horizontal merging (existing, now runs on vertically-merged output)
        merged_detections = self._merge_compound_labels(
            after_vertical, MERGE_X_THRESHOLD, Y_LINE_TOLERANCE
        )

        # ------------------------------------------------------------------ #
        # Step 3: Classify as room-number or room-name                        #
        # ------------------------------------------------------------------ #
        number_candidates: List[RoomCandidate] = []
        name_candidates: List[RoomCandidate] = []

        for detection in merged_detections:
            text = self.strip_room_name_placeholders(detection.text.strip())

            is_number = bool(self._room_number_pattern.match(text))
            is_name = self.is_room_name(text)

            if not (is_number or is_name):
                continue

            x_coords = [p[0] for p in detection.bbox]
            y_coords = [p[1] for p in detection.bbox]
            x = min(x_coords)
            y = min(y_coords)
            w = max(x_coords) - x
            h = max(y_coords) - y

            candidate = RoomCandidate(
                bbox=(x, y, w, h),
                room_number=text if is_number else "",
                room_name=text if is_name else "",
                confidence=detection.confidence,
                raw_text=text,
            )

            if is_number and not is_name:
                number_candidates.append(candidate)
            else:
                name_candidates.append(candidate)

        # ------------------------------------------------------------------ #
        # Step 4: Spatial linking – attach each orphan room-number to its     #
        # nearest room-name candidate within LINK_THRESHOLD pixels.           #
        # ------------------------------------------------------------------ #
        linked = self._link_room_numbers_to_names(number_candidates, name_candidates)
        candidates = name_candidates + linked

        logger.debug(
            f"find_room_candidates: {len(detections)} raw → "
            f"{len(surviving)} after exclusion → "
            f"{len(merged_detections)} after merge → "
            f"{len(candidates)} final candidates "
            f"({len(name_candidates)} names, {len(linked)} linked numbers)"
        )
        return candidates

    # ---------------------------------------------------------------------- #
    # Private helpers                                                          #
    # ---------------------------------------------------------------------- #

    def _merge_compound_labels(
        self,
        detections: List[TextDetection],
        x_threshold: int = 120,
        y_tolerance: int = 20,
    ) -> List[TextDetection]:
        """
        Merge adjacent same-line tokens into compound room labels.

        Algorithm — greedy window scan:
        1. Sort detections by (text-row, left-edge).
        2. Build adjacency chains: consecutive tokens on the same line within
           x_threshold pixels.
        3. Within each chain, scan left-to-right with windows of 2–4 tokens.
           For each position, try the longest window whose joined text matches
           a room pattern.  If a compound is found, emit it and advance past
           all constituent tokens.  If no compound is found, emit the single
           token and advance by 1.

        This correctly handles:
        - "BUILDING" + "STORAGE" → "BUILDING STORAGE"  (neither matches alone)
        - "FIRE" + "PUMP" + "ROOM" → "FIRE PUMP ROOM"  (none match alone)
        - "ELEVATOR" (self-matching) → emitted as-is, not absorbed
        - "BR" "LR" on same line → each emitted separately (each self-matches)
        """
        if not detections:
            return []

        def sort_key(d: TextDetection):
            _, cy = _centroid(d.bbox)
            return (round(cy / y_tolerance), min(p[0] for p in d.bbox))

        sorted_dets = sorted(detections, key=sort_key)

        def _make_merged(group: List[TextDetection]) -> TextDetection:
            """Produce a single TextDetection from a group of constituents."""
            g_sorted = sorted(group, key=lambda d: min(p[0] for p in d.bbox))
            combined_text = " ".join(d.text.strip() for d in g_sorted)
            all_x = [p[0] for d in group for p in d.bbox]
            all_y = [p[1] for d in group for p in d.bbox]
            combined_bbox = [
                [min(all_x), min(all_y)], [max(all_x), min(all_y)],
                [max(all_x), max(all_y)], [min(all_x), max(all_y)],
            ]
            total_len = sum(len(d.text) for d in group)
            avg_conf = (
                sum(d.confidence * len(d.text) for d in group) / total_len
                if total_len > 0 else group[0].confidence
            )
            return TextDetection(bbox=combined_bbox, text=combined_text, confidence=avg_conf)

        # ── Step 1: Build adjacency chains ─────────────────────────────────
        chains: List[List[TextDetection]] = []
        chain = [sorted_dets[0]]
        for det in sorted_dets[1:]:
            last = chain[-1]
            last_right = max(p[0] for p in last.bbox)
            next_left = min(p[0] for p in det.bbox)
            if (
                _same_line(last.bbox, det.bbox, y_tolerance)
                and (next_left - last_right) <= x_threshold
            ):
                chain.append(det)
            else:
                chains.append(chain)
                chain = [det]
        chains.append(chain)

        # ── Step 2: Greedy window scan within each chain ───────────────────
        result: List[TextDetection] = []
        MAX_WINDOW = 4  # max tokens to try combining

        for ch in chains:
            k = 0
            while k < len(ch):
                if len(ch) == 1 or k == len(ch) - 1:
                    result.append(ch[k])
                    k += 1
                    continue

                # Try longest window first, then shorter
                best_end: Optional[int] = None
                best_merged: Optional[TextDetection] = None

                for window in range(min(MAX_WINDOW, len(ch) - k), 1, -1):
                    group = ch[k: k + window]
                    merged = _make_merged(group)
                    if self.matches_room_label(merged.text.strip()):
                        best_end = k + window
                        best_merged = merged
                        logger.debug(
                            f"Compound found: {[d.text for d in group]} → "
                            f"'{merged.text}'"
                        )
                        break

                if best_merged is not None:
                    result.append(best_merged)
                    k = best_end
                else:
                    # No compound match at this position; emit single token
                    result.append(ch[k])
                    k += 1

        return result

    def _merge_vertical_stacks(
        self,
        detections: List[TextDetection],
        dpi: int = 200,
    ) -> List[TextDetection]:
        """
        Merge vertically stacked tokens that form a single compound room label.

        Problem solved
        ──────────────
        In architectural floor plans, multi-word room labels are frequently
        stacked vertically to fit inside narrow room boundaries:

            FIRE          BUILDING          COMMUNITY          ELEVATOR
            PUMP          STORAGE           FACILITY            MACHINE
            ROOM                                                  ROOM

        Each individual word (FIRE, PUMP, ROOM) fails every room-name pattern,
        so all three tokens are silently discarded in Step 3 classification.
        The horizontal merger in _merge_compound_labels never sees them in the
        same chain because _same_line() returns False across rows.

        Algorithm
        ─────────
        1.  Sort tokens top-to-bottom by Y centroid.
        2.  For each unprocessed token T, collect candidate "stack members":
            tokens below T whose X range overlaps T's by ≥ X_OVERLAP_FRACTION
            and whose top edge is within MAX_Y_GAP pixels of T's bottom edge.
        3.  Try combining T plus the next 1–3 stack members (longest first).
            Accept the first combination that matches a room pattern.
        4.  Emit the merged token and mark all constituent tokens as consumed.
            If no combination matches, emit T unchanged.

        Parameters
        ──────────
        dpi : int
            Extraction DPI.  Used to scale the Y-gap threshold so the same
            code works at 150 DPI (default), 200 DPI, and 300 DPI.
        """
        if not detections:
            return []

        def _x_range(d: TextDetection):
            xs = [p[0] for p in d.bbox]
            return min(xs), max(xs)

        def _x_overlap_frac(a: TextDetection, b: TextDetection) -> float:
            """Fraction of the shorter token's X span that overlaps the other."""
            a_min, a_max = _x_range(a)
            b_min, b_max = _x_range(b)
            overlap = max(0, min(a_max, b_max) - max(a_min, b_min))
            shorter = min(a_max - a_min, b_max - b_min)
            return overlap / shorter if shorter > 0 else 0.0

        def _make_stack_merge(group: List[TextDetection]) -> TextDetection:
            """Merge a vertical stack top-to-bottom."""
            g_sorted = sorted(group, key=lambda d: _centroid(d.bbox)[1])
            combined_text = " ".join(d.text.strip() for d in g_sorted)
            all_x = [p[0] for d in group for p in d.bbox]
            all_y = [p[1] for d in group for p in d.bbox]
            combined_bbox = [
                [min(all_x), min(all_y)], [max(all_x), min(all_y)],
                [max(all_x), max(all_y)], [min(all_x), max(all_y)],
            ]
            total_len = sum(len(d.text) for d in group)
            avg_conf = (
                sum(d.confidence * len(d.text) for d in group) / total_len
                if total_len > 0 else group[0].confidence
            )
            return TextDetection(bbox=combined_bbox, text=combined_text, confidence=avg_conf)

        # DPI-aware Y-gap threshold.
        # At 200 DPI: typical room-label text is ~20–25px tall; line spacing
        # ~1.2–1.5× that gives 24–38px.  Use 60px to be lenient.
        MAX_Y_GAP = int(60 * dpi / 200)
        X_OVERLAP_FRACTION = 0.30   # ≥30% X overlap → same column
        MAX_STACK_DEPTH = 4         # max tokens in one vertical stack

        # Sort top-to-bottom by Y centroid
        sorted_dets = sorted(detections, key=lambda d: _centroid(d.bbox)[1])
        consumed = [False] * len(sorted_dets)
        result: List[TextDetection] = []

        for i, anchor in enumerate(sorted_dets):
            if consumed[i]:
                continue

            # Collect tokens that could stack below anchor
            stack_candidates: List[tuple] = []   # (index, token)
            anchor_cx, anchor_cy = _centroid(anchor.bbox)
            anchor_bottom = max(p[1] for p in anchor.bbox)

            for j in range(i + 1, len(sorted_dets)):
                if consumed[j]:
                    continue
                below = sorted_dets[j]
                below_cx, below_cy = _centroid(below.bbox)
                below_top = min(p[1] for p in below.bbox)

                # Must be below anchor
                if below_cy <= anchor_cy:
                    continue
                # Top edge of below must be within MAX_Y_GAP of anchor's bottom
                if below_top - anchor_bottom > MAX_Y_GAP:
                    break  # sorted by Y — no further tokens can qualify
                # X ranges must overlap enough to be in the same column
                if _x_overlap_frac(anchor, below) < X_OVERLAP_FRACTION:
                    continue

                stack_candidates.append((j, below))
                if len(stack_candidates) >= MAX_STACK_DEPTH - 1:
                    break

            if not stack_candidates:
                # No vertical neighbours; emit as-is for horizontal pass
                result.append(anchor)
                consumed[i] = True
                continue

            # Try longest stack first, then shorter
            merged_token = None
            best_indices: List[int] = []

            for depth in range(min(MAX_STACK_DEPTH - 1, len(stack_candidates)), 0, -1):
                group_tokens = [anchor] + [t for _, t in stack_candidates[:depth]]
                group_indices = [i] + [idx for idx, _ in stack_candidates[:depth]]
                candidate_text = " ".join(d.text.strip() for d in
                                          sorted(group_tokens, key=lambda d: _centroid(d.bbox)[1]))
                if self.matches_room_label(candidate_text):
                    merged_token = _make_stack_merge(group_tokens)
                    best_indices = group_indices
                    logger.debug(
                        f"Vertical stack merged: "
                        f"{[d.text for d in sorted(group_tokens, key=lambda d: _centroid(d.bbox)[1])]} "
                        f"→ '{merged_token.text}'"
                    )
                    break

            if merged_token is not None:
                result.append(merged_token)
                for idx in best_indices:
                    consumed[idx] = True
            else:
                # No compound match for any stack depth; emit anchor alone
                result.append(anchor)
                consumed[i] = True

        return result

    def _link_room_numbers_to_names(
        self,
        number_candidates: List[RoomCandidate],
        name_candidates: List[RoomCandidate],
        link_threshold: int = 300,
    ) -> List[RoomCandidate]:
        """
        Attach orphan room-numbers to their nearest room-name candidate.

        For each number-only candidate, find the closest name candidate
        (by centroid distance).  If within link_threshold pixels, copy the
        room_number into the matched name candidate in-place and do NOT
        return the number as a standalone entry.

        Numbers that cannot be matched within the threshold are returned as
        standalone candidates so they are not silently dropped.

        Args:
            number_candidates: RoomCandidate objects with room_number set, room_name empty.
            name_candidates:   RoomCandidate objects with room_name set.
            link_threshold:    Max centroid distance (px) to consider a match.

        Returns:
            List of standalone (unmatched) number candidates.
        """
        unmatched: List[RoomCandidate] = []

        for num_cand in number_candidates:
            nx = num_cand.bbox[0] + num_cand.bbox[2] / 2
            ny = num_cand.bbox[1] + num_cand.bbox[3] / 2

            best_dist = float("inf")
            best_name_cand = None

            for name_cand in name_candidates:
                cnx = name_cand.bbox[0] + name_cand.bbox[2] / 2
                cny = name_cand.bbox[1] + name_cand.bbox[3] / 2
                dist = ((nx - cnx) ** 2 + (ny - cny) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_name_cand = name_cand

            if best_name_cand is not None and best_dist <= link_threshold:
                # Enrich the name candidate with the room number (in-place)
                if not best_name_cand.room_number:
                    best_name_cand.room_number = num_cand.room_number
                    logger.debug(
                        f"Linked room #{num_cand.room_number} → "
                        f"'{best_name_cand.room_name}' (dist={best_dist:.0f}px)"
                    )
            else:
                # Keep as standalone so it is not silently discarded
                unmatched.append(num_cand)
                logger.debug(
                    f"Unmatched room number #{num_cand.room_number} "
                    f"(nearest dist={best_dist:.0f}px > {link_threshold}px)"
                )

        return unmatched

    # Maximum pixel dimension for OCR input. OCR must run on the SAME resolution
    # as the annotation image_size field. PDF extraction produces 9600×7200 originals;
    # Step 3a VLM pre-resize targets 4500px. If OCR runs on 9600px, its bbox coords
    # are ≈2.13× larger than the annotation space → all OCR anchors mislocalized.
    # Running at ≤4500px keeps coord spaces aligned. 4608 det_limit is still used
    # (separately configured), giving full in-plan label recall at 4500px input.
    _OCR_MAX_DIM_PX: int = 4500

    @classmethod
    def ocr_scale_size(cls, size: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """The size OCR reads `size` at, or None when it reads it unchanged.

        Detection coordinates are in this space, so anything that crops the
        page from those coordinates -- crop re-read
        (ingestion/crop_reread.py) -- has to scale the image the same way.
        Extracted rather than duplicated: the two must not drift apart, and
        the OCR copy is a temp file deleted right after extraction, so a
        later consumer cannot simply reuse it.
        """
        longest = max(size)
        if longest <= cls._OCR_MAX_DIM_PX:
            return None
        scale = cls._OCR_MAX_DIM_PX / longest
        return int(size[0] * scale), int(size[1] * scale)

    # Y1 (2026-08-20 audit, corrects a wrong integration point from the
    # same-day PDF-text-layer prototype): "OCR already found something
    # HERE" tolerance for merging extra_detections into candidate
    # classification. Same centroid-proximity convention as
    # _dedupe_detections's own center_tol=20 default -- not a new value.
    _EXTRA_DETECTIONS_MERGE_TOL_PX: int = 20

    def extract_and_find_rooms(
        self,
        image_path: str | Path,
        extra_detections: Optional[List["TextDetection"]] = None,
    ):
        """
        Extract text and find room candidates, returning BOTH results.

        Resizes the image to ≤_OCR_MAX_DIM_PX before OCR so that OCR bbox
        coordinates match the annotation image_size (also ≤4500px after Step 3a
        VLM pre-resize). Without this, OCR on 9600px originals produces coords
        ≈2.13× off, causing all OCR anchors to be mislocalized.

        Args:
            image_path: Path to the image file.
            extra_detections: Optional additional TextDetections (currently:
                PDF text-layer recovery, pipeline.py's
                _pdf_text_layer_detections) to consider for room candidates,
                on top of what OCR itself found. Default None -- byte-
                identical to pre-Y1 behavior.

                CRITICAL, this is the fix Y1 exists for: extra_detections
                is merged ONLY into the list passed to
                find_room_candidates(). The returned raw_detections stays
                OCR-only, unchanged. raw_detections also feeds
                compute_exclusion_zones downstream (pipeline.py), which
                is CONFIRMED unsafe with PDF-sourced input -- measured on
                Lake Shore Electrical p002: merging there took exclusion
                zones from 3 to 16, the 13 new zones covering real
                classrooms, not BOM tables (see
                PipelineConfig.use_pdf_text_layer's docstring for the
                full incident). The original prototype merged into the
                wrong list; this signature exists so that mistake cannot
                be reintroduced by a future caller doing the obvious
                thing with the return value.

                OCR wins every collision: an extra_detections item is
                dropped, not added, when its centroid is within
                _EXTRA_DETECTIONS_MERGE_TOL_PX of anything OCR already
                found -- checked here, not by the caller, because this is
                the first point raw_detections actually exists.

        Returns:
            Tuple of (List[RoomCandidate], List[TextDetection]).
        """
        image_path = Path(image_path)
        ocr_path = image_path  # default: use original

        # Resize in-memory to ≤_OCR_MAX_DIM_PX if the image is larger
        import tempfile, os
        _tmp = None
        try:
            from PIL import Image as _PIL
            with _PIL.open(image_path) as _img:
                orig_w, orig_h = _img.size
            ocr_size = self.ocr_scale_size((orig_w, orig_h))
            if ocr_size is not None:
                new_w, new_h = ocr_size
                logger.info(
                    f"OCR resize: {orig_w}x{orig_h} → {new_w}x{new_h} "
                    f"(scale={new_w / orig_w:.3f}) to match annotation coordinate space"
                )
                with _PIL.open(image_path) as _img:
                    resized = _img.resize((new_w, new_h), _PIL.Resampling.LANCZOS)
                _fd, _tmp = tempfile.mkstemp(suffix=".png")
                os.close(_fd)
                resized.save(_tmp, "PNG")
                ocr_path = Path(_tmp)
        except Exception as _e:
            logger.warning(f"OCR pre-resize failed ({_e}), using original")

        try:
            raw_detections = self.extract_text(ocr_path)
        finally:
            if _tmp and os.path.exists(_tmp):
                try:
                    os.unlink(_tmp)
                except OSError:
                    pass

        candidate_input = raw_detections
        if extra_detections:
            existing_centroids = [_centroid(d.bbox) for d in raw_detections]
            tol = self._EXTRA_DETECTIONS_MERGE_TOL_PX
            non_colliding = []
            for det in extra_detections:
                cx, cy = _centroid(det.bbox)
                if any(
                    abs(cx - ex) <= tol and abs(cy - ey) <= tol
                    for ex, ey in existing_centroids
                ):
                    continue
                non_colliding.append(det)
            if non_colliding:
                logger.info(
                    f"  {image_path.name}: extra_detections contributed "
                    f"{len(non_colliding)} candidate-eligible detection(s) "
                    f"OCR missed (of {len(extra_detections)} offered)"
                )
                candidate_input = raw_detections + non_colliding

        candidates = self.find_room_candidates(candidate_input)
        return candidates, raw_detections

    def compute_exclusion_zones(
        self, detections: List[TextDetection],
        image_width: int, image_height: int,
        min_cluster_tokens: int = 3,
    ) -> List[Tuple[int, int, int, int]]:
        """Compute bounding-box exclusion zones from excluded-token clusters (FIX-4).

        Floor plans carry BOM tables, panel schedules, and title blocks whose text
        was detected by OCR but excluded from room candidates via _is_excluded_token().
        Rooms/spaces whose centroid lands inside one of these zones are mislocalized
        (VLM/OCR read a layout element label and placed a detection in the margin).

        Strategy:
          1. Collect all TextDetections where _is_excluded_token() is True.
          2. Cluster them spatially: any token within 300px of an existing cluster
             is joined to it.  Isolated excluded tokens (n < min_cluster_tokens)
             are ignored — they are rare equipment labels scattered in the drawing.
          3. Return the bounding rectangle of each qualifying cluster, expanded by
             50px on each side so a room centroid just outside the table still hits.

          4. Extend title-block field clusters to the page edge along the title
             strip so the untexted logo corner abutting them is also excluded
             (see _extend_titleblock_zone).

        Args:
            detections:          All raw TextDetection objects from extract_text().
            image_width:         Page width in pixels (title-strip edge extension).
            image_height:        Page height in pixels (title-strip edge extension).
            min_cluster_tokens:  Minimum tokens in a cluster to form a zone (default 3).

        Returns:
            List of (x1, y1, x2, y2) exclusion zone rectangles in image pixel coords.
        """
        excluded_dets = [d for d in detections if _is_excluded_token(d.text)]
        if not excluded_dets:
            return []

        # Simple greedy clustering by proximity (_CLUSTER_RADIUS, 300px)
        # Panel schedules place their boilerplate fields (NEMA/DOUBLE LUG/etc.)
        # one text-line above their column-header row -- measured on 2 real,
        # independently-sourced sheets (E-3.3 UNIT P3A, E-3.1 UNIT P2A): the
        # gap between the boilerplate cluster's bbox and the header row is
        # 55-59px, just past the default 50px pad, so a bare single-letter
        # header cell ("K" in a stacked "LTG/CONV/KIT/RECP/MISC" header) was
        # surviving as an unexcluded room candidate. A larger, gated pad
        # (applies ONLY to clusters matched via
        # _ELECTRICAL_SCHEDULE_FIELD_PATTERN, not BOM/title-block/street/IP
        # zones) comfortably clears the measured gap with margin.
        SCHEDULE_ZONE_PAD = 150
        clusters = _cluster_by_proximity(excluded_dets, _CLUSTER_RADIUS)

        zones = []
        titleblock_zones = []
        for cluster in clusters:
            # A cluster containing a strong marker (AVI-ON BOM/NOTES, title-block
            # field label) forms a zone alone — these are precise, low-FP phrases
            # by construction, unlike generic equipment labels which need the
            # min_cluster_tokens threshold to avoid false-positiving on a single
            # stray "PANEL" label in the drawing.
            has_strong_marker = any(
                _FORBIDDEN_ZONE_PATTERN.search(d.text) or _TITLE_BLOCK_PATTERN.search(d.text)
                or _STREET_PATTERN.search(d.text) or _IP_STATEMENT_PATTERN.search(d.text)
                for d in cluster
            )
            if len(cluster) < min_cluster_tokens and not has_strong_marker:
                continue
            is_schedule_cluster = any(
                _ELECTRICAL_SCHEDULE_FIELD_PATTERN.search(d.text) for d in cluster
            )
            pad = SCHEDULE_ZONE_PAD if is_schedule_cluster else _ZONE_PAD
            zone = _padded_bbox(cluster, pad)
            # Title-block field clusters are collected separately: their union is
            # extended to the page edge below so the untexted logo corner abutting
            # them is covered. Generic BOM/street/note zones stay at their
            # detected extent.
            if any(_TITLE_BLOCK_PATTERN.search(d.text) for d in cluster):
                titleblock_zones.append(zone)
            else:
                zones.append(zone)
            logger.debug(
                f"Exclusion zone: {len(cluster)} excluded tokens → "
                f"[{zone[0]},{zone[1]},{zone[2]},{zone[3]}]"
            )

        # R3 (2026-09-14): group before extending -- see _group_titleblock_zones
        # docstring. Each spatially-coherent group is one real title-block
        # strip and gets extended independently; disjoint groups no longer
        # union into one page-spanning zone.
        for group in _group_titleblock_zones(titleblock_zones, _CLUSTER_RADIUS):
            zones.append(_extend_titleblock_zone(
                group, image_width, image_height,
                self.config.extend_titleblock_zone_to_near_edge_only,
            ))

        return zones

    def get_label_centers(self, candidates: List[RoomCandidate]) -> List[Tuple[int, int]]:
        """
        Get center points of room label bounding boxes.

        Useful for providing prompts to SAM segmentation.

        Args:
            candidates: List of RoomCandidate objects.

        Returns:
            List of (x, y) center points.
        """
        centers = []
        for candidate in candidates:
            x, y, w, h = candidate.bbox
            center_x = x + w // 2
            center_y = y + h // 2
            centers.append((center_x, center_y))
        return centers
