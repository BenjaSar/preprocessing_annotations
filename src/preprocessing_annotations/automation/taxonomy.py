"""
Mandatory SFT Taxonomy — Single Source of Truth.

Implements the standardized room taxonomy (MANDATORY_CLASSES) required for Vision-Language
Model fine-tuning, while preserving fine-grained residential/utility classification
via extended_type for non-SFT use cases.

ALL room type mappings throughout the pipeline import from here.

Window/skylight/opening suffixes (e.g., "CONFERENCE w/ windows") are NOT
determined by room type — they are visual attributes computed by spatial
intersection of window detector output with room bboxes (window_detector.py).
Any base type can receive a window suffix; eligibility is not restricted by
room category.  Use add_window_suffix() to compose, strip_window_suffix() to
decompose back to the base mandatory type.

Usage
-----
    from automation.taxonomy import MANDATORY_CLASSES, VALID_TYPES, EXTENDED_TYPES
    from automation.taxonomy import normalize_to_mandatory, get_extended_type

    # For SFT output (mandatory taxonomy only)
    mandatory_type = normalize_to_mandatory("CONFERENCE ROOM")  # → "CONFERENCE"

    # For extended classification (backward compatibility)
    extended_type = get_extended_type("CONFERENCE ROOM")  # → "conference_room"
"""

from typing import Dict, List, NamedTuple, Optional, Sequence, Set
import logging
import re

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mandatory Taxonomy: Base Classes for SFT Training
# ---------------------------------------------------------------------------
# These are the ONLY types allowed in the "type" field of SFT-ready output.
# Window/skylight/opening variants are applied as post-processing suffixes.
# ---------------------------------------------------------------------------

MANDATORY_CLASSES: Dict[str, List[str]] = {
    # ── Residential Units ────────────────────────────────────────────────────
    # Covers apartment/condo unit layouts on residential and mixed-use plans.
    # Architectural unit-type codes (TYPE-A1, TYPE-B3, etc.) are common in
    # multi-family building plans; they all map here regardless of bedroom count.
    "RESIDENTIAL UNIT": [
        "RESIDENTIAL UNIT", "RESIDENTIAL", "APARTMENT", "DWELLING",
        "UNIT", "APARTMENT UNIT",
        # Bedroom-count unit codes (n-bedroom apartment)
        "STUDIO", "STUDIO APARTMENT",
        "0BR", "0 BR",
        "1BR", "1 BR", "1 BEDROOM",
        "2BR", "2 BR", "2 BEDROOM",
        "3BR", "3 BR", "3 BEDROOM",
        "4BR", "4 BR", "4 BEDROOM",
        # OBR is a common OCR misread of 0BR (digit-zero ↔ letter-O)
        "OBR",
        # Architectural unit-type code prefixes (TYPE-A1 OBR, TYPE-B3 1BR …)
        "TYPE-A", "TYPE-B", "TYPE-C", "TYPE-D",
        # Short residential abbreviations — listed here so _SURFACE_TO_MANDATORY
        # resolves them before normalize_to_mandatory's short-token guard (len≤4)
        # fires and falls back to STORAGE ROOM.
        "BR", "BD", "BDRM", "MBR", "MSTR",
        "LR", "LV",
        "DR", "DIN",
        "BEDROOM", "MASTER BEDROOM",
        "LIVING ROOM", "DINING ROOM",
        "FAMILY ROOM",
    ],

    # ── Office ──────────────────────────────────────────────────────────────
    "PRIVATE OFFICE": [
        "PRIVATE OFFICE", "PRIVATE", "INDIVIDUAL OFFICE",
        "EXECUTIVE OFFICE", "FACULTY OFFICE", "PERSONAL OFFICE",
        "OFFICE", "OFFICE ROOM", "SINGLE OFFICE",
        "GYM OFFICE", "BOYS COACH", "GIRLS COACH", "COACH OFFICE",
        "COUNC OFFICE", "COUNCILING OFFICE", "COUNSELING OFFICE",
        "PRINCIPAL",
        "WORK RM", "WORK ROOM", "TEACHER WORK ROOM",
        "SECRETARY", "VENDING", "MAIL ROOM", "MAIL RM",
        "PREP",
    ],
    "OPEN OFFICE": [
        "OPEN OFFICE", "OPEN PLAN", "OPEN PLAN WORKSPACE",
        "OPEN WORKSPACE", "BULLPEN", "OPEN FLOOR",
    ],

    # ── Meeting/Conference ──────────────────────────────────────────────────
    "CONFERENCE": [
        "CONFERENCE ROOM", "CONFERENCE", "BOARDROOM", "BOARD ROOM",
        "CONF RM", "CONF ROOM", "CONF",
    ],
    "MEETING": [
        "MEETING ROOM", "MEETING", "BREAKOUT ROOM", "BREAKOUT SPACE",
    ],
    "MULTIPURPOSE ROOM": [
        "MULTIPURPOSE ROOM", "MULTI-PURPOSE", "COMMUNITY ROOM",
        "AMENITY ROOM", "FLEXIBLE SPACE", "WORKSHOP",
        # Shared program/amenity spaces, per explicit taxonomy directive.
        # Previously absent here, so each fell through to the STORAGE ROOM
        # fallback in normalize_to_mandatory().
        "SOCIAL SERVICE", "SOCIAL SERVICES",
        "STUDENT SERVICES",
        "RECREATION", "RECREATION ROOM",
        "CHILDREN'S PLAY ROOM", "CHILDRENS PLAY ROOM", "PLAY ROOM",
    ],

    # ── Education ───────────────────────────────────────────────────────────
    "CLASSROOM": [
        "CLASSROOM", "CLASS ROOM", "LAB", "LABORATORY",
        "COMPUTER LAB", "SCIENCE LAB",
        "SPECIAL EDUCATION", "SPECIAL ED",
        "SCIENCE CLASSROOM", "LITERATURE CLASSROOM",
        # N3 (2026-10-10): GT-confirmed on 48-page eval (8/10 MEDIA CENTER
        # candidates inside GT media_center polygons). A school media center
        # is a library/resource space — nearest existing class is CLASSROOM.
        "MEDIA CENTER", "MEDIA ROOM",
    ],
    "LECTURE HALL": [
        "LECTURE HALL", "AUDITORIUM", "THEATER", "THEATRE",
        "ASSEMBLY ROOM",
    ],
    "TRAINING ROOM": [
        "TRAINING ROOM", "TRAINING", "INSTRUCTION ROOM",
    ],

    # ── Food Service ────────────────────────────────────────────────────────
    "RESTAURANT": [
        "RESTAURANT", "DINING HALL", "DINING ROOM", "DINING",
        "RESTAURANT DINING",
    ],
    "CAFETERIA": [
        "CAFETERIA", "CAFE", "BREAK ROOM", "BREAKROOM",
        # KITCHEN/KITCHENETTE moved to their own KITCHEN class (2026-10-13,
        # reviewer: "Cafeteria vs Kitchen: they are different"). LOUNGE and
        # PANTRY stay here -- reviewer kept lounge with cafeteria.
        "PANTRY", "BREAK AREA",
        "STAFF LOUNGE", "TEACHER LOUNGE",
        # Paired with OCRConfig.room_name_patterns ^TEACHERS?\s+LOUNGE$ (2026-10-13);
        # without it the plural fell back to STORAGE ROOM.
        "TEACHERS LOUNGE",
    ],

    # ── Retail ──────────────────────────────────────────────────────────────
    "RETAIL": [
        "RETAIL", "RETAIL SPACE", "SHOP", "STORE",
        "COMMERCIAL SPACE", "SHOWROOM",
    ],

    # ── Circulation ─────────────────────────────────────────────────────────
    "LOBBY": [
        # VESTIBULE and ENTRANCE VESTIBULE moved to their own VESTIBULE class
        # (2026-10-13, reviewer: "Vestibule different to Lobby"). ENTRANCE,
        # ENTRY, FOYER, RECEPTION and WAITING stay here.
        "LOBBY", "RECEPTION", "FOYER", "ENTRANCE",
        "ENTRY", "ENTRY AREA",
        "WAITING ROOM", "WAITING AREA",
        "RECP", "RECEP",
    ],
    "CORRIDOR": [
        "CORRIDOR", "HALLWAY", "PASSAGE", "WALKWAY", "HALL",
        "CIRCULATION", "HALLWAY/CORRIDOR", "CORR",
    ],

    # ── Sanitary ────────────────────────────────────────────────────────────
    "RESTROOM": [
        "RESTROOM", "BATHROOM", "WC", "LAVATORY",
        "POWDER ROOM", "MEN'S RESTROOM", "WOMEN'S RESTROOM",
        # R3 (2026-09-14): "REST 4-2" style numbered-restroom labels
        # (220301_Elect_plans_05) — sft_validator.py's keyword gate was
        # updated in parallel to admit "REST".
        "REST",
        # R3 side-finding, resolved (2026-09-14): bare "RR" abbreviation
        # ("MEN RR", "STAFF RR", "RR 204") — corpus-scanned, 100% restroom
        # context. Dotted "R.R." handled separately by
        # _REGEX_SURFACE_TO_MANDATORY below (trailing-punctuation defeats
        # this list's word-boundary matching).
        "RR",
    ],
    # TOILET is its own class (per taxonomy decision): school/institutional
    # plans label gendered toilet rooms distinctly from generic RESTROOM.
    "TOILET": [
        "TOILET", "BOYS TOILET", "GIRLS TOILET", "BOY TOILET", "GIRL TOILET",
        "MENS TOILET", "WOMENS TOILET", "MEN'S TOILET", "WOMEN'S TOILET",
        "STAFF TOILET", "STUDENT TOILET",
    ],

    # ── Vertical Circulation ────────────────────────────────────────────────
    "STAIRWELL": [
        "STAIRWELL", "STAIR", "STAIRS", "STAIRCASE",
        "EMERGENCY STAIRS", "EXIT STAIRS", "FIRE STAIR",
    ],

    # ── Storage ─────────────────────────────────────────────────────────────
    "STORAGE ROOM": [
        "STORAGE", "STORAGE ROOM", "STOREROOM", "STORE ROOM",
        "SUPPLY ROOM", "ARCHIVES", "FILE ROOM",
        "MECH ROOM",
        "ELEC ROOM",
        # ZOOM (a dealership's video-call room, OCR pattern ^ZOOM\s*\d*$)
        # already resolved here through the least-intrusive default. Made
        # explicit per user directive 2026-10-27 so it does not move if that
        # default ever changes -- same reasoning as VAULT below.
        "ZOOM",
        # VAULT per explicit taxonomy directive. Was resolving to STORAGE ROOM
        # only via the unknown-token fallback; made explicit so it does not
        # break silently if the fallback default ever changes.
        "VAULT",
        # STOR: the printed abbreviation, 15 of corpus_batch2_v2's 631 SFT
        # targets (2026-10-29). Four characters, so the short-token guard
        # needed an exact variant: it was reaching STORAGE ROOM through the
        # unknown-token fallback, which an SFT exporter must treat as "no
        # label at all". Same reasoning as VAULT and ZOOM above.
        "STOR",
    ],
    "JANITOR CLOSET": [
        "JANITOR", "JANITOR CLOSET", "JANITOR ROOM",
        "CUSTODIAL CLOSET", "CLEANING CLOSET", "CUSTODIAN",
    ],

    # ── MEP ─────────────────────────────────────────────────────────────────
    "ELECTRICAL ROOM": [
        "ELECTRICAL ROOM", "ELECTRICAL", "ELECTRIC ROOM",
        "ELECTRICAL/MECHANICAL ROOM", "TELECOM ROOM", "RISER",
        "SERVER ROOM", "DATA CENTER", "NETWORK ROOM",
        # N3 (2026-10-10): GT-confirmed on 48-page eval (3/4 MDF, 2/3 IDF
        # candidates inside GT mdf/idf_mail_idf polygons). MDF = Main
        # Distribution Frame, IDF = Intermediate Distribution Frame — both
        # are telecom/network closets, same class as TELECOM ROOM above.
        "MDF", "MDF ROOM", "IDF", "IDF ROOM",
    ],

    # ── Athletic ────────────────────────────────────────────────────────────
    "GYMNASIUM": [
        "GYMNASIUM", "GYM", "FITNESS CENTER", "EXERCISE ROOM",
    ],

    # ── Parking ─────────────────────────────────────────────────────────────
    "PARKING GARAGE": [
        "PARKING GARAGE", "PARKING", "GARAGE", "PARKING STRUCTURE",
    ],

    # ── Industrial ──────────────────────────────────────────────────────────
    "WAREHOUSE": [
        "WAREHOUSE", "LOADING DOCK", "RECEIVING", "WAREHOUSE SPACE",
    ],

    # ── Categories supplied by the GT reviewer (2026-10-13) ──────────────────
    # Room kinds the room GT annotates that had no mandatory class, so every
    # one of them resolved to the STORAGE ROOM fallback. Each variant list
    # holds the class name the reviewer gave; blast-radius measured over 266
    # distinct production labels (sprint1_verify54 + verify52): exactly one
    # label changes class, TEACHER COUNCELING, which is the intended fix.
    # A "ROOM" class was requested too and is NOT added: measured, it shadows
    # the extended-class room names at the substring step (BOILER ROOM and
    # MACHINE ROOM leave ELECTRICAL ROOM), a regression on 4 rooms.
    # Adding a class lets a detected room be classified correctly; it does not
    # make the room detected -- the room-name patterns and the semantic
    # keyword gate decide that, and they are a separate, paired change.
    "ART CLASSROOM": ["ART CLASSROOM"],
    "CHILDREN'S PLAYROOM": ["CHILDREN'S PLAYROOM"],
    # The clinic labels below already had OCR patterns (OCRConfig.
    # room_name_patterns, added 2026-09-16 with the SHOWROOM/TRIAGE work) but
    # no entry here, so each one became a candidate and then fell through
    # normalize_to_mandatory's "least-intrusive default" to STORAGE ROOM.
    # Measured 2026-10-27 on stored roomsRecognized types: DRAW x10,
    # EXAM RM x7, TRIAGE x4, NURSE STATION x2, PROCEDURE x1 across
    # corpus_batch2_v2 + sprint1_verify57 + track2_v2, all typed STORAGE ROOM.
    # room_type is an SFT training target, so each was teaching a wrong class.
    # Pattern and taxonomy halves must ship together -- the same pairing bug
    # as BLOOM/VEG, which had the taxonomy half and no pattern.
    "CLINIC": [
        "CLINIC",
        "EXAM RM", "EXAM ROOM", "TRIAGE", "NURSE STATION", "DRAW", "PROCEDURE",
    ],
    "FILE ROOM": ["FILE ROOM"],
    # Reviewer's spelling kept as the class name; the standard spelling is a
    # variant so a correctly spelled label still resolves here.
    "MAINTENACE ROOM": ["MAINTENACE ROOM", "MAINTENANCE ROOM"],
    "MUSIC ROOM": ["MUSIC ROOM"],
    "OFFICE ASSIST PRINCIPAL": ["OFFICE ASSIST PRINCIPAL"],
    "OFFICE FIRE COMMAND CENTER": ["OFFICE FIRE COMMAND CENTER"],
    "OFFICE IT": ["OFFICE IT"],
    "OPEN AREA": ["OPEN AREA"],
    "PACKAGE ROOM": ["PACKAGE ROOM"],
    "PLUMBING ROOM": ["PLUMBING ROOM"],
    "STAGE ROOM": ["STAGE ROOM"],
    # GT spells this category "teacher_counceling"; kept to match.
    "TEACHER COUNCELING": ["TEACHER COUNCELING"],

    # ── Splits the GT reviewer asked for (2026-10-13) ────────────────────────
    # Each of these was being merged into another class, so category scoring
    # could not tell the two apart. Blast radius measured per class before
    # shipping (266 distinct production labels, verify54 + verify52).
    # Kept merged by the same reviewer: lounge with CAFETERIA, vault with
    # STORAGE ROOM.
    "KITCHEN": ["KITCHEN", "KITCHENETTE"],
    "CLOSET": ["CLOSET"],
    # Only the unambiguous mechanical labels move. The mixed ones
    # ("ELECTRICAL/MECHANICAL ROOM", "MECHANICAL/ELECTRICAL ROOM", "HVAC ROOM",
    # "BUILDING SYSTEMS") stay with ELECTRICAL ROOM -- the reviewer separated
    # mechanical from electrical, not the combined rooms.
    "MECHANICAL ROOM": ["MECHANICAL ROOM", "MECHANICAL", "MECH ROOM"],
    "LIBRARY": ["LIBRARY"],
    "VESTIBULE": ["VESTIBULE", "ENTRANCE VESTIBULE"],

    # ── Class assigned by the project owner (2026-10-17) ────────────────────
    # "Utility room resolves to equipment room." Before this, UTILITY /
    # UTILITY ROOM / UTIL sat in EXTENDED_TYPES["laundry"], which maps to
    # RESIDENTIAL UNIT -- a utility room is not a dwelling unit -- and a bare
    # "EQUIPMENT ROOM" label fell through to the STORAGE ROOM fallback.
    # The utility variants are MOVED here, not copied, so each label has one
    # declaration (same as the KITCHEN / VESTIBULE splits above).
    # "UTIL" as in "UTIL 301" (220301_Elect_plans_05, R3 2026-09-14);
    # sft_validator.py's keyword gate admits "UTIL" and "UTILITY" already.
    "EQUIPMENT ROOM": ["EQUIPMENT ROOM", "UTILITY ROOM", "UTILITY", "UTIL"],

    # ── Other (kept, detected, but no dedicated class) ───────────────────────
    # Real spaces that must be DETECTED (not dropped) but do not fit any
    # specific mandatory class — per taxonomy decision: CUSTODIAL, LOCKER rooms.
    "OTHER": [
        "OTHER", "CUSTODIAL", "CUSTODIAN OFFICE",
        # Automotive-dealership spaces, per user directive 2026-10-27. Both
        # had OCR patterns from the 2026-09-16 dealership vocabulary work and
        # no entry here, so both resolved to STORAGE ROOM through the
        # least-intrusive default -- a service bay is not storage.
        "CAR WASH", "BAYS", "BAY", "DETAIL BAY", "DETAIL BAYS",
        "LOCKER", "LOCKERS", "LOCKER ROOM",
        "BOYS LOCKER", "GIRLS LOCKER", "BOYS LOCKERS", "GIRLS LOCKERS",
        "MENS LOCKER", "WOMENS LOCKER",
        "FITNESS ROOM", "YOGA/MEDITATION ROOM",
        # Same amenity family as YOGA/MEDITATION ROOM above; the slash form did
        # not resolve the space-separated label ("YOGA ROOM" is neither a
        # substring of it nor vice-versa), so it fell back to STORAGE ROOM.
        "YOGA ROOM", "YOGA",
        # Track 2 pilot (2026-09-15): cannabis-cultivation room types
        # ("Crooked Creek Bloom/Veg Room" PDFs) -- no existing mandatory class
        # fits a grow-facility flowering/vegetative room; OTHER is the same
        # honest catch-all already used for generic "ROOM N" labels. Paired
        # with sft_validator.py's matching VALID_ROOM_KEYWORDS entries.
        "BLOOM ROOM", "BLOOM RM", "VEG ROOM",
    ],
}

# ---------------------------------------------------------------------------
# Exact-only surface synonyms
# ---------------------------------------------------------------------------
# Whole labels that matched no table above, so the keyword gate
# (sft_validator.SemanticRoomValidator) dropped them as non-rooms, although
# each is a real room label. Found among the batch3/batch4 keyword-gate drops
# (plan/sft_readiness_check_2026-12-10_taxonomy_expansion.md, section 8.7).
#
# Exact, whole-string matches only. Unlike the MANDATORY_CLASSES variants,
# these never take part in the substring steps of resolve_mandatory, so they
# cannot capture a longer label: "WATER TREATMENT" must not become CLINIC.
# The keyword gate admits exactly these keys (anchored), so the two gates
# cannot drift apart.
#
# Bare gender words follow the existing convention (MEN'S, WOMEN'S and
# WOMEN already resolve to RESTROOM); a gendered toilet stays TOILET, as
# MEN'S TOILET does.
EXACT_SURFACE_SYNONYMS: Dict[str, str] = {
    "MEN": "RESTROOM",
    "MENS": "RESTROOM",
    "WOMEN": "RESTROOM",
    "WOMENS": "RESTROOM",
    "RESTRM": "RESTROOM",
    "TLT. MEN": "TOILET",
    "TLT. WOMEN": "TOILET",
    "W.I.C.": "CLOSET",
    "EXAM": "CLINIC",
    "TREATMENT": "CLINIC",
    "SURGERY": "CLINIC",
    "BOUTIQUE": "RETAIL",
}

# ---------------------------------------------------------------------------
# Generalized surface rules
# ---------------------------------------------------------------------------
# Label forms that a fixed variant list cannot express because they carry a
# variable part (a room number). Consulted by normalize_to_mandatory() AFTER
# the exact surface-form lookup and BEFORE the substring fallbacks, so a
# precise generic label is not captured by an unrelated variant through the
# bidirectional substring test — measured: "ROOM 2" matched the extended
# variant "BEDROOM 2" via `raw_upper in variant` and resolved to
# RESIDENTIAL UNIT.
#
# Deliberately anchored: an unanchored rule would reclassify any label merely
# containing a numbered-room fragment.
_REGEX_SURFACE_TO_MANDATORY: List[tuple] = [
    (re.compile(r"^ROOM\s*\d+$", re.IGNORECASE), "OTHER"),
    # R3 (2026-09-14): apartment unit-type-code + unit-number labels
    # ("1.1R 229", "2.1R 227", "1.1 217") — paired with sft_validator.py's
    # matching VALID_ROOM_REGEXES entry (see that file for the visual
    # verification and corpus false-positive scan). These are real
    # residential units, same class as "1BR"/"TYPE-A1" elsewhere in this
    # taxonomy, just a building-specific numbering convention.
    (re.compile(r"^\d\.\d[A-Z]?\s*\d{2,4}$"), "RESIDENTIAL UNIT"),
    # R3 side-finding, resolved (2026-09-14): dotted "R.R." restroom
    # abbreviation ("Men's R.R.", "224 R.R.", "NON-COMPLIANT R.R.") — paired
    # with sft_validator.py's matching VALID_ROOM_REGEXES entry (see that
    # file for the trailing-punctuation word-boundary defect this works
    # around, and the corpus-wide false-positive scan). Callers use
    # `.match()`, which anchors at position 0 only — this rule leads with
    # `.*` so it still matches when "R.R." isn't at the very start of the
    # string (e.g. "224 R.R.", "NON-COMPLIANT R.R."), unlike the other rules
    # in this list which are naturally start-anchored already.
    (re.compile(r".*R\.R\.?", re.IGNORECASE), "RESTROOM"),
]

# ---------------------------------------------------------------------------
# Extended Taxonomy: Fine-grained room types for non-SFT output
# ---------------------------------------------------------------------------
# These types are used when preserving backward compatibility or detailed
# classification beyond the SFT mandatory set (e.g., for internal analytics).
# These are NOT allowed in the "type" field of SFT-ready output.
# ---------------------------------------------------------------------------

EXTENDED_TYPES: Dict[str, List[str]] = {
    # ── MEP (not in mandatory taxonomy) ──────────────────────────────────────
    "mechanical": [
        "MECHANICAL ROOM", "MECHANICAL", "MECH ROOM",
        "MECHANICAL/ELECTRICAL ROOM", "HVAC ROOM", "BUILDING SYSTEMS",
    ],
    "machine_room": [
        "MACHINE ROOM", "MACHINE", "ELEVATOR MACHINE ROOM",
    ],
    "boiler": [
        "BOILER ROOM", "BOILER",
    ],
    "pump_room": [
        "PUMP ROOM", "PUMP", "FIRE PUMP ROOM", "FIRE PUMP",
    ],
    "compactor": [
        "COMPACTOR ROOM", "COMPACTOR", "TRASH ROOM", "REFUSE ROOM",
    ],
    "riser": [
        "RISER ROOM", "PIPE CHASE",
    ],

    # ── Circulation (not in mandatory taxonomy) ──────────────────────────────
    "elevator": [
        "ELEVATOR", "ELEVATOR CORE", "ELEVATOR AREA",
        "LIFT", "ELEVATOR MACHINE ROOM",
        # R3 (2026-09-14): "ELEV #1" style abbreviation (220301_Elect_plans_05);
        # sft_validator.py's keyword gate admits "ELEV" in parallel.
        "ELEV",
    ],

    # ── Storage variants (beyond mandatory) ──────────────────────────────────
    "bicycle_storage": [
        "BICYCLE STORAGE", "BICYCLE ROOM", "BICYCLE", "BIKE STORAGE",
        "BIKE ROOM",
    ],

    # ── Residential (not in mandatory taxonomy) ─────────────────────────────
    "bedroom": [
        "BEDROOM", "MASTER BEDROOM", "BEDROOM 1", "BEDROOM 2", "BEDROOM 3",
        "1 BEDROOM", "2 BEDROOM", "3 BEDROOM",
        # compact no-space (OCR sometimes omits the space)
        "BR", "BR1", "BR2", "BR3", "BR4", "BR5",
        # spaced BR-N form — canonical floor-plan label (OCR output)
        "BR 1", "BR 2", "BR 3", "BR 4", "BR 5",
        # BD abbreviation (common in residential plans)
        "BD", "BD1", "BD2", "BD3", "BD4",
        "BD 1", "BD 2", "BD 3", "BD 4",
        # master bedroom variants
        "MBR", "MBR1", "MBR2", "MSTR BR", "MSTR", "BDRM",
        # digit-first forms
        "1BR", "2BR", "3BR", "4BR",
        "1 BR", "2 BR", "3 BR", "4 BR",
        "MASTER BR",
    ],
    "living_room": [
        "LIVING ROOM", "LIVING", "GREAT ROOM", "FAMILY ROOM",
        "LR", "LV", "LVG",
        "LIVING RM", "LIV ROOM",
    ],
    # UTILITY / UTILITY ROOM / UTIL moved to the EQUIPMENT ROOM mandatory
    # class (2026-10-17, project owner's decision).
    "laundry": ["LAUNDRY", "LAUNDRY ROOM"],
    "garage": [
        "GARAGE",
    ],
    "studio": [
        "STUDIO", "STUDIO APARTMENT",
        "0BR", "0 BR",
    ],

    # ── Specialized (not in mandatory taxonomy) ──────────────────────────────
    "carpentry": [
        "CARPENTRY", "CARPENTRY SHOP", "WOOD SHOP", "SHOP",
    ],
    "community_facility": [
        "COMMUNITY FACILITY", "COMMUNITY CENTER",
    ],
    "cctv": [
        "CCTV ROOM", "CCTV", "SECURITY ROOM", "SECURITY",
    ],

    # ── Fallback ────────────────────────────────────────────────────────────
    "other": [
        "ROOM", "SPACE", "AREA", "MISC", "OTHER",
        "UNKNOWN", "UNDEFINED",
    ],
}

# ---------------------------------------------------------------------------
# Lookup structures (computed at import time)
# ---------------------------------------------------------------------------

# Flat set of valid mandatory class names (for SFT output validation)
VALID_TYPES: Set[str] = set(MANDATORY_CLASSES.keys())

# The class a room takes when nothing in this module places its name: the
# least-intrusive mandatory type. normalize_to_mandatory returns it so every
# room carries a valid class; resolve_mandatory returns None instead, so a
# caller that must not train on a guess can tell the two apart.
DEFAULT_MANDATORY_TYPE: str = "STORAGE ROOM"

# Flat set of valid extended class names
EXTENDED_ONLY_TYPES: Set[str] = set(EXTENDED_TYPES.keys())

# Reverse map: surface form (uppercase) → mandatory class
_SURFACE_TO_MANDATORY: Dict[str, str] = {}
for _mandatory, _variants in MANDATORY_CLASSES.items():
    for _v in _variants:
        _SURFACE_TO_MANDATORY[_v.upper()] = _mandatory

# Reverse map: surface form (uppercase) → extended class
_SURFACE_TO_EXTENDED: Dict[str, str] = {}
for _extended, _variants in EXTENDED_TYPES.items():
    for _v in _variants:
        _SURFACE_TO_EXTENDED[_v.upper()] = _extended

# ---------------------------------------------------------------------------
# VLM output category → mandatory type mapping
# ---------------------------------------------------------------------------
# Translates VLM outputs (which may use architectural convenience names)
# to mandatory SFT types.
# ---------------------------------------------------------------------------

VLM_CATEGORY_MAP: Dict[str, str] = {
    # Residential units
    "residential_unit": "RESIDENTIAL UNIT",
    "apartment": "RESIDENTIAL UNIT",
    "dwelling": "RESIDENTIAL UNIT",
    "studio": "RESIDENTIAL UNIT",
    "unit": "RESIDENTIAL UNIT",
    # Offices
    "office": "PRIVATE OFFICE",
    "open_plan_workspace": "OPEN OFFICE",
    "executive_office": "PRIVATE OFFICE",
    "cubicle_workstation": "OPEN OFFICE",
    "private_office": "PRIVATE OFFICE",

    # Conference/Meeting
    "conference_room": "CONFERENCE",
    "meeting_room": "MEETING",
    "training_room": "TRAINING ROOM",
    "breakout_space": "MEETING",

    # Circulation
    "lobby_reception": "LOBBY",
    "lobby": "LOBBY",
    "hallway_corridor": "CORRIDOR",
    "hallway": "CORRIDOR",
    "corridor": "CORRIDOR",

    # Sanitary
    "restroom": "RESTROOM",
    "bathroom": "RESTROOM",

    # Food Service
    "kitchen_break_room": "CAFETERIA",
    "kitchen": "KITCHEN",
    "break_room": "CAFETERIA",
    "dining_room": "RESTAURANT",
    "cafeteria": "CAFETERIA",

    # Vertical circulation
    "stairwell": "STAIRWELL",
    "stairwell_stairs": "STAIRWELL",
    "elevator": "CORRIDOR",  # Elevator shafts are circulation, not a mandatory class

    # Storage
    "storage": "STORAGE ROOM",
    "storage_room": "STORAGE ROOM",
    # CLOSET is not storage — folded into JANITOR CLOSET, which already
    # holds the closest existing synonyms (CUSTODIAL CLOSET, CLEANING CLOSET).
    "closet": "CLOSET",

    # Janitor
    "janitor": "JANITOR CLOSET",
    "custodial": "OTHER",  # per taxonomy decision: CUSTODIAL → OTHER, not janitor

    # Sanitary — gendered toilet rooms are their own TOILET class
    "toilet": "TOILET",
    "boys toilet": "TOILET",
    "girls toilet": "TOILET",
    "mens toilet": "TOILET",
    "womens toilet": "TOILET",

    # Other (detected, no dedicated class)
    "locker": "OTHER",
    "locker_room": "OTHER",

    # Education
    "classroom": "CLASSROOM",
    "auditorium": "LECTURE HALL",
    "lecture_hall": "LECTURE HALL",

    # Sports
    "gymnasium": "GYMNASIUM",
    "gym": "GYMNASIUM",

    # Parking
    "parking_garage": "PARKING GARAGE",
    "parking": "PARKING GARAGE",
    "garage": "PARKING GARAGE",

    # Warehouse
    "warehouse": "WAREHOUSE",

    # Retail
    "retail": "RETAIL",

    # Multipurpose
    "multipurpose_room": "MULTIPURPOSE ROOM",
    "community_room": "MULTIPURPOSE ROOM",

    # Fallback
    "other": "STORAGE ROOM",  # Default to least-intrusive class
    "unknown": "STORAGE ROOM",
}

# ---------------------------------------------------------------------------
# VLM prompt category list (mandatory classes for prompt)
# ---------------------------------------------------------------------------
# Sent to VLM to constrain its output to mandatory taxonomy.
# Used in vlm_backend.py prompts.
# ---------------------------------------------------------------------------

VLM_PROMPT_CATEGORIES: List[str] = [
    "RESIDENTIAL UNIT",
    "PRIVATE OFFICE",
    "OPEN OFFICE",
    "CONFERENCE",
    "MEETING",
    "MULTIPURPOSE ROOM",
    "CLASSROOM",
    "LECTURE HALL",
    "TRAINING ROOM",
    "RESTAURANT",
    "CAFETERIA",
    "RETAIL",
    "LOBBY",
    "CORRIDOR",
    "RESTROOM",
    "STAIRWELL",
    "STORAGE ROOM",
    "JANITOR CLOSET",
    "ELECTRICAL ROOM",
    "GYMNASIUM",
    "PARKING GARAGE",
    "WAREHOUSE",
    "TOILET",
    "OTHER",
]

# ---------------------------------------------------------------------------
# Window-suffix constants and eligibility sets
# ---------------------------------------------------------------------------
# The three suffix strings that add_window_suffix() can append.
WINDOW_SUFFIX = "w/ windows"
SKYLIGHT_SUFFIX = "w/ skylights"
OPENING_SUFFIX = "w/ side openings"

# Ordered most-specific first — used by strip_window_suffix().
_ALL_SUFFIXES = (SKYLIGHT_SUFFIX, OPENING_SUFFIX, WINDOW_SUFFIX)

# ---------------------------------------------------------------------------
# Eligibility sets — CLOSED LISTS from the mandatory SFT taxonomy.
#
# These sets answer the question: "does a suffixed class exist in the
# mandatory taxonomy for this base type?"  They are NOT a detection filter
# (the window detector runs on all rooms regardless).  They are a taxonomy
# constraint: only these base types have named suffixed variants in the SFT
# target class list.
#
# For example:
#   CONFERENCE + has_windows → "CONFERENCE w/ windows"  (eligible ✓)
#   STORAGE ROOM + has_windows → "STORAGE ROOM"          (not eligible,
#                                                          no such SFT class)
#
# The raw detection result (has_windows=True) is still stored in the
# room's attributes block regardless of eligibility, preserving the full
# detector output for non-SFT consumers.
# ---------------------------------------------------------------------------

# Base types that have a "w/ windows" SFT target class.
# Exactly the 9 types listed in the mandatory taxonomy specification.
WINDOW_ELIGIBLE: Set[str] = {
    "PRIVATE OFFICE",
    "OPEN OFFICE",
    "CONFERENCE",
    "MEETING",
    "MULTIPURPOSE ROOM",
    "CLASSROOM",
    "LECTURE HALL",
    "TRAINING ROOM",
    "LOBBY",
}

# Base types that have a "w/ skylights" SFT target class.
SKYLIGHT_ELIGIBLE: Set[str] = {
    "GYMNASIUM",
    "WAREHOUSE",
}

# Base types that have a "w/ side openings" SFT target class.
OPENING_ELIGIBLE: Set[str] = {
    "PARKING GARAGE",
}


# ---------------------------------------------------------------------------
# Normalization functions
# ---------------------------------------------------------------------------

class NormalizationResult(NamedTuple):
    """Result of room type normalization."""
    mandatory_type: str  # Always one of VALID_TYPES (for SFT output)
    extended_type: Optional[str] = None  # One of EXTENDED_ONLY_TYPES if applicable


# Single source of truth: extended class → nearest mandatory class.
# Used by both the exact short-token lookup and the step-5 substring resolution.
_EXTENDED_TO_MANDATORY = {
    "mechanical": "ELECTRICAL ROOM",
    "machine_room": "ELECTRICAL ROOM",
    "boiler": "ELECTRICAL ROOM",
    "pump_room": "ELECTRICAL ROOM",
    "compactor": "STORAGE ROOM",
    "riser": "ELECTRICAL ROOM",
    "elevator": "CORRIDOR",
    "bicycle_storage": "STORAGE ROOM",
    "bedroom": "RESIDENTIAL UNIT",
    "living_room": "RESIDENTIAL UNIT",
    "laundry": "RESIDENTIAL UNIT",
    "garage": "PARKING GARAGE",
    "studio": "RESIDENTIAL UNIT",
    "carpentry": "MULTIPURPOSE ROOM",
    "community_facility": "MULTIPURPOSE ROOM",
    "cctv": "ELECTRICAL ROOM",
    "other": "STORAGE ROOM",
}

# Exact variant string → mandatory class, built once at import.
# Lets short tokens (≤4 chars) that are EXACT members of a mandatory/extended
# variant list (e.g. "BR1", "LR", "0BR") resolve correctly instead of being
# blanket-dumped to STORAGE ROOM by the short-token guard. Exact match only —
# no substring — so noise tokens ("RM", "A1") are unaffected.
_EXACT_VARIANT_TO_MANDATORY: dict = {}
for _mandatory, _variants in MANDATORY_CLASSES.items():
    for _v in _variants:
        _EXACT_VARIANT_TO_MANDATORY.setdefault(_v.upper(), _mandatory)
for _extended, _variants in EXTENDED_TYPES.items():
    _mapped = _EXTENDED_TO_MANDATORY.get(_extended, DEFAULT_MANDATORY_TYPE)
    for _v in _variants:
        _EXACT_VARIANT_TO_MANDATORY.setdefault(_v.upper(), _mapped)


def resolve_exact_short_variant(raw: str) -> Optional[str]:
    """
    Exact-match a short (<=4 char) raw token against this module's own
    variant tables, bypassing abbreviation expansion and substring rules.

    Callers that pre-expand abbreviations before normalizing (e.g.
    TaxonomyNormalizer in sft_validator.py) can silently defeat an explicit
    short-code placement here. Example: "DR" is listed under RESIDENTIAL
    UNIT above (deliberately, for architectural unit-code sheets), but
    abbreviations.py expands "DR" -> "DINING ROOM" first, which resolves to
    RESTAURANT via _SURFACE_TO_MANDATORY instead. Checking the raw token
    here first lets this module's own explicit placement win, per its
    stated intent (see the short-token guard comment in
    normalize_to_mandatory below).

    Returns None (not a fallback class) when the raw token isn't an exact
    member of any variant list, so callers can tell "no opinion" apart from
    a genuine resolution and fall back to their own expansion logic.
    """
    if not raw:
        return None
    raw_upper = raw.strip().upper()
    if len(raw_upper) > 4:
        return None
    return _EXACT_VARIANT_TO_MANDATORY.get(raw_upper)


def normalize_to_mandatory(raw: str) -> str:
    """
    Normalize any raw room type string to a mandatory SFT class.

    Resolution order: see resolve_mandatory, which does the work. A string
    this module cannot place becomes DEFAULT_MANDATORY_TYPE, the
    least-intrusive class, so every caller gets an SFT-compliant type.

    A caller that must tell a real resolution apart from that default --
    an SFT exporter deciding whether a target's label is trustworthy -- uses
    resolve_mandatory instead; this wrapper exists so the pipeline's own
    behaviour is unchanged.

    Args:
        raw: Raw room type string from any source (OCR, VLM, abbreviation, etc.)

    Returns:
        Mandatory class name from VALID_TYPES, guaranteed to be SFT-compliant.
    """
    return resolve_mandatory(raw) or DEFAULT_MANDATORY_TYPE


def resolve_mandatory(raw: str) -> Optional[str]:
    """
    Resolve a raw room type string to a mandatory SFT class, or None.

    Resolution order:
    1. Already a mandatory type → return as-is.
    2. VLM category map → translate directly.
    3. Surface-form exact match (case-insensitive) → map to mandatory,
       then the exact-only EXACT_SURFACE_SYNONYMS.
    4. Substring match in mandatory classes.
    5. Substring match in extended classes → map to nearest mandatory.
    6. Unresolved → None.

    None means "this module has no opinion", not "storage": an empty string,
    a short noise token with no exact variant, or a name none of the tables
    place. normalize_to_mandatory turns that into DEFAULT_MANDATORY_TYPE.
    """
    if not raw:
        return None

    raw_stripped = raw.strip()
    raw_lower = raw_stripped.lower()
    raw_upper = raw_stripped.upper()

    # 1. Already a mandatory type
    if raw_upper in VALID_TYPES:
        return raw_upper

    # 2. VLM category map (exact, case-insensitive)
    if raw_lower in VLM_CATEGORY_MAP:
        return VLM_CATEGORY_MAP[raw_lower]

    # 3. Surface-form exact match (mandatory)
    if raw_upper in _SURFACE_TO_MANDATORY:
        return _SURFACE_TO_MANDATORY[raw_upper]

    # 3'. Exact-only synonyms. Whole-string only; never used by the substring
    # steps below (see EXACT_SURFACE_SYNONYMS).
    if raw_upper in EXACT_SURFACE_SYNONYMS:
        return EXACT_SURFACE_SYNONYMS[raw_upper]

    # 3a. Generalized surface rules (numbered generic rooms). Placed after the
    # exact surface lookup so a specific variant always wins, and before the
    # substring fallbacks so the variable part is not mis-captured by an
    # unrelated variant. See _REGEX_SURFACE_TO_MANDATORY.
    for _pattern, _mandatory_type in _REGEX_SURFACE_TO_MANDATORY:
        if _pattern.match(raw_stripped):
            logger.debug(f"Regex surface rule: '{raw}' → '{_mandatory_type}'")
            return _mandatory_type

    # 3b. Short-token guard. Before defaulting to STORAGE, try an EXACT lookup
    # against mandatory/extended variant lists so valid short codes (BR1, LR,
    # 0BR, BD) resolve correctly. Exact match only — noise tokens still fall
    # through to STORAGE ROOM.
    if len(raw_upper) <= 4:
        if raw_upper in _EXACT_VARIANT_TO_MANDATORY:
            return _EXACT_VARIANT_TO_MANDATORY[raw_upper]
        logger.debug(f"Short token '{raw}' no exact match → unresolved")
        return None

    # 4. Substring containment in mandatory classes.
    # Short variants (<=4 chars: DIN, BR, LR, WC, LAB, GYM...) must match on a
    # word boundary — plain `in` lets them match inside unrelated words
    # (e.g. 'DIN' inside 'buiLDINg', turning 'BUILDING STORAGE' into
    # RESIDENTIAL UNIT). Longer variants keep substring matching.
    for mandatory, variants in MANDATORY_CLASSES.items():
        for variant in variants:
            if len(variant) <= 4:
                if re.search(r'\b' + re.escape(variant) + r'\b', raw_upper):
                    logger.debug(f"Substring match (mandatory): '{raw}' → '{mandatory}'")
                    return mandatory
            elif variant in raw_upper or raw_upper in variant:
                logger.debug(f"Substring match (mandatory): '{raw}' → '{mandatory}'")
                return mandatory

    # 5. Check extended classes for fallback mapping
    for extended, variants in EXTENDED_TYPES.items():
        for variant in variants:
            if variant in raw_upper or raw_upper in variant:
                logger.debug(
                    f"Substring match (extended): '{raw}' → '{extended}', "
                    f"mapping to nearest mandatory"
                )
                return _EXTENDED_TO_MANDATORY.get(extended, DEFAULT_MANDATORY_TYPE)

    logger.debug(f"No match for room type: '{raw}' → unresolved")
    return None


# Labels whose class depends on the drawing they sit in, not on their own
# text. "LAB" is a science room in a school and a clinical lab in a clinic,
# and normalize_to_mandatory sees only the label, so it cannot tell them
# apart. Per user directive (2026-10-27) such a label takes CLINIC when the
# page's OTHER labels already say the page is clinical. Observed: 4 of 5 LAB
# labels in the corpora sit on clinical documents (UNMH Cancer Center,
# ANIMAL CLINIC, MCA CLINIC), 1 on a page of unknown type.
CONTEXT_DEPENDENT_LABELS: Dict[str, str] = {
    "LAB": "CLINIC",
}


def resolve_context_dependent_types(
    names: Sequence[str], types: Sequence[str]
) -> List[str]:
    """Re-type a page's context-dependent labels from the company they keep.

    A label in CONTEXT_DEPENDENT_LABELS takes its mapped class only when some
    OTHER room on the same page already carries that class on its own text --
    an unambiguous label like EXAM RM or TRIAGE. A page whose only evidence is
    the ambiguous label itself is left alone, so "LAB" on a school plan stays
    whatever its own text resolved to.

    Pure and page-local: takes this page's labels and the classes already
    resolved for them, returns the corrected classes in the same order.

    Args:
        names: Each room's label text, in page order.
        types: The class already resolved for each, same length and order.

    Returns:
        A new list of classes; unchanged where no rule applies.
    """
    resolved = list(types)
    ambiguous = {
        index: CONTEXT_DEPENDENT_LABELS[(name or "").strip().upper()]
        for index, name in enumerate(names)
        if (name or "").strip().upper() in CONTEXT_DEPENDENT_LABELS
    }
    if not ambiguous:
        return resolved

    unambiguous_classes = {
        resolved[index] for index in range(len(resolved)) if index not in ambiguous
    }
    for index, target in ambiguous.items():
        if target in unambiguous_classes:
            resolved[index] = target
    return resolved


def get_extended_type(raw: str) -> Optional[str]:
    """
    Get the fine-grained extended type classification.

    This is used for backward compatibility and non-SFT output only.
    For SFT, always use normalize_to_mandatory().

    Args:
        raw: Raw room type string.

    Returns:
        Extended class name from EXTENDED_ONLY_TYPES, or None if not found.
    """
    if not raw:
        return None

    raw_stripped = raw.strip()
    raw_lower = raw_stripped.lower()
    raw_upper = raw_stripped.upper()

    # 1. Already an extended type
    if raw_lower in EXTENDED_ONLY_TYPES:
        return raw_lower

    # 2. Surface-form exact match (extended)
    if raw_upper in _SURFACE_TO_EXTENDED:
        return _SURFACE_TO_EXTENDED[raw_upper]

    # 3. Short-token guard
    if len(raw_upper) <= 4:
        return None

    # 4. Substring match in extended
    for extended, variants in EXTENDED_TYPES.items():
        for variant in variants:
            if variant in raw_upper or raw_upper in variant:
                logger.debug(f"Extended substring match: '{raw}' → '{extended}'")
                return extended

    return None


def get_vlm_categories_string() -> str:
    """Return comma-separated VLM prompt categories."""
    return ", ".join(VLM_PROMPT_CATEGORIES)


def strip_window_suffix(suffixed_type: str) -> str:
    """
    Remove a window/skylight/opening suffix and return the base mandatory type.

    Inverse of add_window_suffix().  Safe to call on types that have no suffix.

    Examples:
        "CONFERENCE w/ windows" → "CONFERENCE"
        "GYMNASIUM w/ skylights" → "GYMNASIUM"
        "CONFERENCE" → "CONFERENCE"

    Args:
        suffixed_type: Type string, optionally containing a window suffix.

    Returns:
        Base mandatory class name.
    """
    if not suffixed_type:
        return suffixed_type
    for suffix in _ALL_SUFFIXES:
        candidate = f" {suffix}"
        if suffixed_type.endswith(candidate):
            return suffixed_type[: -len(candidate)]
    return suffixed_type


def add_window_suffix(
    base_type: str,
    has_windows: bool = False,
    has_skylights: bool = False,
    has_openings: bool = False,
) -> str:
    """
    Compose the final SFT type string from a base mandatory type and window
    attribute flags produced by the window detector.

    Two independent axes are combined here:
      - Room type (semantic): base_type — what the space IS.
      - Window attribute (visual): has_windows / has_skylights / has_openings
        — what the detector found in the space.

    Not every base type has a suffixed variant in the mandatory SFT taxonomy.
    The eligibility sets (WINDOW_ELIGIBLE, SKYLIGHT_ELIGIBLE, OPENING_ELIGIBLE)
    define which base types do.  If a room is not eligible, this function
    returns base_type unchanged even when detection flags are True — meaning
    the detector found windows in a CORRIDOR, but "CORRIDOR w/ windows" is not
    a defined SFT class, so the composed type is still "CORRIDOR".

    The raw detection result is preserved in the room's attributes block
    regardless of eligibility; only the SFT type string is gated here.

    Priority when multiple flags are True: skylights > openings > windows.

    Args:
        base_type:     Mandatory class name (must be in VALID_TYPES).
        has_windows:   True if the window detector found windows in this room.
        has_skylights: True if skylights were detected.
        has_openings:  True if side openings were detected.

    Returns:
        Suffixed string (e.g., "CONFERENCE w/ windows") when base_type is
        eligible and the corresponding flag is True; base_type unchanged
        otherwise.
    """
    if not base_type or base_type not in VALID_TYPES:
        return base_type

    # Priority: skylights > openings > windows > base
    if has_skylights and base_type in SKYLIGHT_ELIGIBLE:
        return f"{base_type} {SKYLIGHT_SUFFIX}"
    if has_openings and base_type in OPENING_ELIGIBLE:
        return f"{base_type} {OPENING_SUFFIX}"
    if has_windows and base_type in WINDOW_ELIGIBLE:
        return f"{base_type} {WINDOW_SUFFIX}"

    return base_type
