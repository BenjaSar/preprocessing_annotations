"""eval/page_type_raw_text.py: page selection, parser-fallback detection, raw-text capture.
No model, no GPU: the re-asked generations are measured, not tested here."""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

from page_type_raw_text import (  # noqa: E402
    add_included,
    document_of,
    is_parse_fallback,
    merge_selections,
    page_type_system_prompt,
    record_raw_text,
    reproduced,
    run,
    select_pages,
    system_prompt_text,
)
from preprocessing_annotations.vlm import prompt_templates  # noqa: E402
from preprocessing_annotations.vlm.vlm_backend import UnslothQwenBackend  # noqa: E402


@pytest.mark.parametrize("text", ["no braces here", "{not json", '{"page_type": "blueprint"}'])
def test_every_parser_fallback_is_recognised(text):
    # Ties the rationale strings to the parser itself, not to a copy of them.
    assert is_parse_fallback(UnslothQwenBackend._parse_page_type_response(text))


def test_a_parsed_answer_is_not_a_fallback():
    answer = UnslothQwenBackend._parse_page_type_response('{"page_type": "floor_plan", "rationale": "walls"}')
    assert not is_parse_fallback(answer)


def test_other_given_by_the_model_is_not_a_fallback():
    answer = UnslothQwenBackend._parse_page_type_response('{"page_type": "other", "rationale": "cover sheet"}')
    assert answer["page_type"] == "other"
    assert not is_parse_fallback(answer)


def test_document_of_cuts_at_the_last_page_suffix():
    assert document_of("/x/A_page_set_page003.png") == "A_page_set"
    assert document_of("plain.png") == "plain.png"


def _seed(rows):
    return {image: {"page_type": "other", "rationale": rationale} for image, rationale in rows.items()}


SEED = _seed({
    "/d/B_page001.png": "unparseable response",
    "/d/A_page002.png": "unparseable response",
    "/d/A_page001.png": "invalid JSON",
    "/d/C_page000.png": "walls and rooms",
    "/d/C_page001.png": "walls again",
    "/d/D_page000.png": "title sheet",
})


def test_selection_is_sorted_and_one_page_per_document():
    chosen = select_pages(SEED, failed=5, parsed=5)
    assert chosen["failed"] == ["/d/A_page001.png", "/d/B_page001.png"]
    assert chosen["parsed"] == ["/d/C_page000.png", "/d/D_page000.png"]


def test_selection_respects_the_limits():
    chosen = select_pages(SEED, failed=1, parsed=0)
    assert chosen == {"failed": ["/d/A_page001.png"], "parsed": []}


def test_selection_rejects_negative_limits():
    with pytest.raises(ValueError):
        select_pages(SEED, failed=-1, parsed=1)


def test_selection_of_a_seed_without_failures_is_empty():
    assert select_pages(_seed({"/d/C_page000.png": "walls"}), failed=3, parsed=0)["failed"] == []


class _Ids:
    def __init__(self, length):
        self.shape = (1, length)


class _Backend:
    def _decode_generated(self, output_ids, input_len):
        return f"decoded {output_ids.shape[-1] - input_len}"


def test_recorder_keeps_text_and_generated_token_count_and_returns_the_text():
    backend = _Backend()
    captured = record_raw_text(backend)
    assert backend._decode_generated(_Ids(140), 12) == "decoded 128"
    assert captured == [{"text": "decoded 128", "generated_tokens": 128}]


def test_recorder_does_not_touch_other_instances():
    recorded, untouched = _Backend(), _Backend()
    record_raw_text(recorded)
    assert "_decode_generated" not in vars(untouched)


def test_reproduced_compares_page_type_and_rationale():
    answer = {"page_type": "other", "rationale": "unparseable response"}
    assert reproduced(None, answer) is None
    assert reproduced(dict(answer, seconds=3.0), answer) is True
    assert reproduced({"page_type": "other", "rationale": "invalid JSON"}, answer) is False


def test_merged_selections_keep_order_and_drop_repeats():
    first = {"failed": ["/d/A.png", "/d/B.png"], "parsed": ["/d/C.png"]}
    second = {"failed": ["/d/B.png", "/d/E.png"], "parsed": []}
    assert merge_selections([first, second]) == {"failed": ["/d/A.png", "/d/B.png", "/d/E.png"], "parsed": ["/d/C.png"]}


def test_merging_one_selection_returns_it():
    only = {"failed": ["/d/A.png"], "parsed": ["/d/C.png"]}
    assert merge_selections([only]) == only


def test_included_pages_form_their_own_group_without_repeats():
    selection = {"failed": ["/d/A.png"], "parsed": []}
    assert add_included(selection, ["/d/A.png", "/d/X.png", "/d/X.png"]) == {
        "failed": ["/d/A.png"], "parsed": [], "included": ["/d/X.png"]}


def test_nothing_to_include_adds_no_group():
    selection = {"failed": ["/d/A.png"], "parsed": []}
    assert add_included(selection, []) == selection
    assert add_included(selection, ["/d/A.png"]) == selection


def test_each_form_names_its_template_and_pipeline_names_none():
    assert system_prompt_text(prompt_templates, "pipeline") is None
    assert system_prompt_text(prompt_templates, "array") == prompt_templates.build_json_array_system_prompt()
    assert system_prompt_text(prompt_templates, "object") == prompt_templates.build_json_object_system_prompt()


def test_forced_system_prompt_is_scoped_to_the_block_even_on_error():
    original = prompt_templates.build_json_object_system_prompt()
    with pytest.raises(RuntimeError):
        with page_type_system_prompt(prompt_templates, "forced"):
            assert prompt_templates.build_json_object_system_prompt() == "forced"
            raise RuntimeError("generation failed")
    assert prompt_templates.build_json_object_system_prompt() == original


def test_no_forced_system_prompt_leaves_the_template_alone():
    original = prompt_templates.build_json_object_system_prompt
    with page_type_system_prompt(prompt_templates, None):
        assert prompt_templates.build_json_object_system_prompt is original


def test_unknown_system_prompt_is_refused_before_any_model_work(tmp_path):
    with pytest.raises(ValueError):
        run({"answers": {}}, [1], [1], 0, 0, [], "markdown", tmp_path / "out.json")
    assert not (tmp_path / "out.json").exists()
