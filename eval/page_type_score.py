"""Score eval/page_type_probe.py's answers as a floor-plan gate. CPU only.

A page passes the gate when the page-type check answers "floor_plan" (the only
answer that names a floor plan in prompt_templates.PAGE_TYPE_CATEGORIES).
Reported per seed and for the per-page majority across seeds; a page whose
seeds all disagree has no majority and does not pass.

On the pages with a class (the page list's "class"):
  plans_kept        plan pages that pass        (PLAN_CLASSES)
  non_plans_passed  non-plan pages that pass    (every other class)
broken down by class and by the page list's "page_reason". Pages without a
class are listed with their answers only.

With --xmarva, the same counts for the gate "check passes AND xmarva finds at
least --xmarva-min-rooms boxes of --xmarva-label at score >= --xmarva-min-score",
from stored xmarva_predict.py output; a page joins its prediction by the page
list's "xmarva_key". "disagreements" lists every classed page whose majority
verdict differs from its class, for a person to rule on: the classes may be
drafts.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PASS_ANSWER = "floor_plan"
NO_MAJORITY = "no_majority"
# The plan classes of plan/sft_readiness_stage0_page_labels_2026-12-02.json.
PLAN_CLASSES = ("floor_plan_labelled", "floor_plan_unlabelled")


def majority(answers: List[str]) -> str:
    """The answer most seeds gave; NO_MAJORITY when no answer has more than half."""
    answer, count = Counter(answers).most_common(1)[0]
    return answer if count * 2 > len(answers) else NO_MAJORITY


def gate_counts(pages: List[Dict[str, Any]], passes: Callable[[Dict[str, Any]], bool]) -> Dict[str, Any]:
    """Plans kept and non-plans passed, overall, by class and by page_reason."""
    classed = [p for p in pages if p.get("class")]
    by_class: Dict[str, Dict[str, int]] = {}
    by_reason: Dict[str, Dict[str, int]] = {}
    for page in classed:
        for table, key in ((by_class, page["class"]), (by_reason, page.get("page_reason") or "none")):
            row = table.setdefault(key, {"pages": 0, "passed": 0})
            row["pages"] += 1
            row["passed"] += passes(page)
    plans = [p for p in classed if p["class"] in PLAN_CLASSES]
    others = [p for p in classed if p["class"] not in PLAN_CLASSES]
    return {
        "plans": len(plans), "plans_kept": sum(passes(p) for p in plans),
        "non_plans": len(others), "non_plans_passed": sum(passes(p) for p in others),
        "by_class": by_class, "by_reason": by_reason,
    }


def xmarva_rooms(boxes: List[Dict[str, Any]], label: str, min_score: float) -> int:
    return sum(b["label"] == label and b["score"] >= min_score for b in boxes)


def score(
    pages: List[Dict[str, Any]], probe: Dict[str, Any],
    xmarva: Optional[Dict[str, Any]] = None, xmarva_label: str = "room",
    xmarva_min_score: float = 0.0, xmarva_min_rooms: int = 0,
) -> Dict[str, Any]:
    answers = probe["answers"]
    seeds = sorted(answers, key=int)
    per_page = {p["image"]: [answers[s][p["image"]]["page_type"] for s in seeds] for p in pages}
    voted = {image: majority(given) for image, given in per_page.items()}

    report: Dict[str, Any] = {"seeds": seeds, "pages": len(pages)}
    report["per_seed"] = {
        s: gate_counts(pages, lambda p, s=s: answers[s][p["image"]]["page_type"] == PASS_ANSWER) for s in seeds}
    report["majority"] = gate_counts(pages, lambda p: voted[p["image"]] == PASS_ANSWER)
    report["pages_whose_seeds_disagree"] = sorted(i for i, given in per_page.items() if len(set(given)) > 1)
    report["no_majority"] = sorted(i for i, v in voted.items() if v == NO_MAJORITY)
    report["seconds_per_answer"] = round(
        sum(answers[s][i]["seconds"] for s in seeds for i in per_page) / (len(seeds) * len(pages)), 2)

    if xmarva is not None:
        def rooms(page):
            return xmarva_rooms(xmarva["pages"][page["xmarva_key"]], xmarva_label, xmarva_min_score)
        with_key = [p for p in pages if p.get("xmarva_key")]
        report["xmarva_cut"] = {"label": xmarva_label, "min_score": xmarva_min_score, "min_rooms": xmarva_min_rooms,
                                "pages": len(with_key)}
        report["xmarva_alone"] = gate_counts(with_key, lambda p: rooms(p) >= xmarva_min_rooms)
        report["majority_and_xmarva"] = gate_counts(
            with_key, lambda p: voted[p["image"]] == PASS_ANSWER and rooms(p) >= xmarva_min_rooms)

    report["disagreements"] = [
        {"image": p["image"], "class": p["class"], "page_reason": p.get("page_reason"),
         "answers": per_page[p["image"]],
         "rationale": answers[seeds[0]][p["image"]]["rationale"]}
        for p in pages if p.get("class")
        and (voted[p["image"]] == PASS_ANSWER) != (p["class"] in PLAN_CLASSES)]
    report["unclassed"] = [
        {"image": p["image"], "label_source": p.get("label_source"), "answers": per_page[p["image"]],
         "rationale": answers[seeds[0]][p["image"]]["rationale"]}
        for p in pages if not p.get("class")]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pages", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True, help="eval/page_type_probe.py output")
    parser.add_argument("--xmarva", type=Path, default=None, help="stored xmarva_predict.py output")
    parser.add_argument("--xmarva-label", default="room")
    parser.add_argument("--xmarva-min-score", type=float, default=0.0)
    parser.add_argument("--xmarva-min-rooms", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = score(json.loads(args.pages.read_text()), json.loads(args.probe.read_text()),
                   json.loads(args.xmarva.read_text()) if args.xmarva else None,
                   args.xmarva_label, args.xmarva_min_score, args.xmarva_min_rooms)
    args.out.write_text(json.dumps(report, indent=1))
    m = report["majority"]
    print(f"majority: plans kept {m['plans_kept']}/{m['plans']}, non-plans passed {m['non_plans_passed']}/{m['non_plans']}")


if __name__ == "__main__":
    main()
