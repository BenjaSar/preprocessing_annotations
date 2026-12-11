"""Count taxonomy-mismatch effects on persisted run dirs (read-only, CPU).

Usage: python taxonomy_mismatch_count.py <src_dir> <run_dir> [<run_dir> ...]
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from preprocessing_annotations.automation import taxonomy as T  # noqa: E402


def step_of(name: str):
    """Which resolve_mandatory step places `name` (None = unplaceable)."""
    if not name:
        return "empty"
    s = name.strip()
    up, lo = s.upper(), s.lower()
    if up in T.VALID_TYPES or lo in T.VLM_CATEGORY_MAP or up in T._SURFACE_TO_MANDATORY:
        return "exact"
    if any(p.match(s) for p, _ in T._REGEX_SURFACE_TO_MANDATORY):
        return "regex"
    if len(up) <= 4:
        return "short_exact" if up in T._EXACT_VARIANT_TO_MANDATORY else "none"
    return "substring" if T.resolve_mandatory(s) else "none"


def main():
    runs = [Path(p) for p in sys.argv[2:]]
    kept = Counter()
    kept_default_none = Counter()
    sem_named, sem_none, sem_resolved = 0, Counter(), Counter()
    sem_total = 0
    unresolved_textless = 0
    nonascii = 0
    for run in runs:
        files = list((run / "processed_annotations").glob("*.json"))
        files += list((run / "dropped_page_attribution").glob("*.json"))
        for f in files:
            d = json.loads(f.read_text())
            if f.parent.name == "processed_annotations":
                for r in d.get("roomsRecognized") or []:
                    name = (r.get("name") or "").strip()
                    st = step_of(name)
                    kept[st] += 1
                    if r.get("type") == T.DEFAULT_MANDATORY_TYPE and T.resolve_mandatory(name) is None:
                        kept_default_none[name.upper()] += 1
            dd = d.get("drop_detail") or {}
            unresolved_textless += len(dd.get("ocr_name_unresolved") or [])
            for rec in dd.get("semantic") or []:
                sem_total += 1
                name = (rec.get("name") or rec.get("room_name") or "").strip()
                if not name:
                    continue
                sem_named += 1
                if re.search(r"[^\x00-\x7f]", name):
                    nonascii += 1
                if T.resolve_mandatory(name) is None:
                    sem_none[name.upper()] += 1
                else:
                    sem_resolved[name.upper()] += 1
    out = {
        "runs": [r.name for r in runs],
        "kept_rooms_by_resolution_step": dict(kept),
        "kept_rooms_total": sum(kept.values()),
        "kept_typed_default_and_unplaceable": sum(kept_default_none.values()),
        "kept_typed_default_and_unplaceable_top": kept_default_none.most_common(25),
        "semantic_drops_total": sem_total,
        "semantic_drops_named": sem_named,
        "semantic_named_nonascii": nonascii,
        "semantic_named_taxonomy_resolves": sum(sem_resolved.values()),
        "semantic_named_taxonomy_none": sum(sem_none.values()),
        "semantic_none_distinct": len(sem_none),
        "semantic_none_top": sem_none.most_common(60),
        "semantic_resolved_top": sem_resolved.most_common(20),
        "ocr_name_unresolved_textless": unresolved_textless,
    }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
