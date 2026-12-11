"""eval/page_type_score.py (the gate scorer) and eval/page_type_probe.py's release settings.
No model, no GPU: the probe's model call is measured, not tested here."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

from page_type_probe import release_backend_settings  # noqa: E402
from page_type_score import NO_MAJORITY, PLAN_CLASSES, majority, score  # noqa: E402
import release  # noqa: E402  (page_type_probe puts deploy/ on the path)


def _answers(table):
    """{seed: {image: page_type}} -> the probe's answers block."""
    return {"answers": {seed: {image: {"page_type": t, "rationale": f"r-{t}", "seconds": 1.0}
                               for image, t in row.items()} for seed, row in table.items()}}


PAGES = [
    {"image": "plan_a", "class": "floor_plan_unlabelled", "page_reason": "ALL_CANDIDATES_FILTERED", "xmarva_key": "a"},
    {"image": "plan_b", "class": "floor_plan_labelled", "page_reason": "NO_ROOM_LABEL_CANDIDATES", "xmarva_key": "b"},
    {"image": "sheet_c", "class": "not_floor_plan", "page_reason": "CLASSIFIER_SKIP", "xmarva_key": "c"},
    {"image": "extra_d", "class": None, "label_source": "none"},
]
PROBE = _answers({
    "1234": {"plan_a": "floor_plan", "plan_b": "other", "sheet_c": "floor_plan", "extra_d": "floor_plan"},
    "777": {"plan_a": "floor_plan", "plan_b": "floor_plan", "sheet_c": "non_architectural_document",
            "extra_d": "floor_plan"},
    "31337": {"plan_a": "floor_plan", "plan_b": "other", "sheet_c": "floor_plan", "extra_d": "other"},
})


@pytest.mark.parametrize("answers, expected", [
    (["floor_plan"] * 3, "floor_plan"),
    (["floor_plan", "other", "floor_plan"], "floor_plan"),
    (["floor_plan", "other", "non_architectural_document"], NO_MAJORITY),
    (["floor_plan", "other"], NO_MAJORITY),          # a tie is not a majority
    (["other"], "other"),
])
def test_majority(answers, expected):
    assert majority(answers) == expected


def test_counts_per_seed_and_by_majority():
    report = score(PAGES, PROBE)
    assert report["seeds"] == ["777", "1234", "31337"]
    seed = report["per_seed"]["1234"]
    assert (seed["plans_kept"], seed["plans"], seed["non_plans_passed"], seed["non_plans"]) == (1, 2, 1, 1)
    vote = report["majority"]
    assert (vote["plans_kept"], vote["non_plans_passed"]) == (1, 1)     # plan_b: other x2; sheet_c: floor_plan x2
    assert vote["by_class"]["floor_plan_unlabelled"] == {"pages": 1, "passed": 1}
    assert vote["by_reason"]["CLASSIFIER_SKIP"] == {"pages": 1, "passed": 1}


def test_unclassed_pages_are_reported_but_never_counted():
    report = score(PAGES, PROBE)
    assert report["majority"]["plans"] + report["majority"]["non_plans"] == 3
    assert [u["image"] for u in report["unclassed"]] == ["extra_d"]


def test_disagreements_list_every_classed_page_the_vote_contradicts():
    report = score(PAGES, PROBE)
    assert sorted(d["image"] for d in report["disagreements"]) == ["plan_b", "sheet_c"]


def test_seed_flips_are_listed():
    assert score(PAGES, PROBE)["pages_whose_seeds_disagree"] == ["extra_d", "plan_b", "sheet_c"]


def test_the_xmarva_cut_alone_and_combined_with_the_check():
    xmarva = {"pages": {
        "a": [{"label": "room", "score": 0.9}] * 3,
        "b": [{"label": "room", "score": 0.9}] * 3,
        "c": [{"label": "room", "score": 0.2}] * 3 + [{"label": "wall", "score": 0.99}] * 5,
    }}
    report = score(PAGES, PROBE, xmarva, "room", 0.3, 3)
    assert report["xmarva_cut"]["pages"] == 3
    alone = report["xmarva_alone"]
    assert (alone["plans_kept"], alone["non_plans_passed"]) == (2, 0)
    both = report["majority_and_xmarva"]
    assert (both["plans_kept"], both["non_plans_passed"]) == (1, 0)


def test_plan_classes_are_the_label_files_plan_classes():
    assert set(PLAN_CLASSES) == {"floor_plan_labelled", "floor_plan_unlabelled"}


def test_the_probe_uses_what_the_release_declares():
    manifest = release.load_manifest()
    settings = release_backend_settings(manifest)
    flags = manifest["invocation"]["flags"]
    assert settings["backend"] == flags[flags.index("--vlm-backend") + 1]
    assert settings["unsloth_model"] == flags[flags.index("--unsloth-model") + 1]
    assert settings["unsloth_room_prompt"] == flags[flags.index("--unsloth-room-prompt") + 1]
    assert settings["adapter"] == str(release.resolve_adapter(manifest))
    assert settings["env"] == manifest["invocation"]["env"]
