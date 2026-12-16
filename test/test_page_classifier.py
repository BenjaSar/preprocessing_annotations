#!/usr/bin/env python3
"""
AV-6 Page-Type Classifier Tests — validate response parsing and the
PageClassifier adapter without loading any model (UnslothQwenBackend
is faked, same pattern as test_door_detector.py's _FakeCubiCasa).

Covers:
  - _parse_page_type_response: valid JSON, JSON wrapped in prose/
    markdown, invalid JSON, unrecognized page_type, missing rationale
  - UnslothPageClassifier.classify translates the backend's dict into
    a PageTypeResult without touching model internals
  - AnnotationPipeline.page_classifier is None when use_page_type is
    off (no VLM constructed) and resolves to an adapter when on with
    an Unsloth backend configured
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing_annotations.vlm.vlm_backend import UnslothQwenBackend
from preprocessing_annotations.vlm.classify import PageTypeResult, UnslothPageClassifier


def test_parse_valid_json():
    result = UnslothQwenBackend._parse_page_type_response(
        '{"page_type": "floor_plan", "rationale": "shows labeled rooms"}'
    )
    assert result == {"page_type": "floor_plan", "rationale": "shows labeled rooms"}


def test_parse_json_wrapped_in_prose():
    text = 'Sure, here is the answer:\n{"page_type": "other", "rationale": "unclear"}\nDone.'
    result = UnslothQwenBackend._parse_page_type_response(text)
    assert result["page_type"] == "other"
    assert result["rationale"] == "unclear"


def test_parse_invalid_json_falls_back_to_other():
    result = UnslothQwenBackend._parse_page_type_response("not json at all")
    assert result["page_type"] == "other"


def test_parse_unrecognized_page_type_falls_back_to_other():
    result = UnslothQwenBackend._parse_page_type_response(
        '{"page_type": "site_plan", "rationale": "x"}'
    )
    assert result["page_type"] == "other"
    assert "site_plan" in result["rationale"]


def test_parse_missing_rationale_defaults_to_empty_string():
    result = UnslothQwenBackend._parse_page_type_response('{"page_type": "floor_plan"}')
    assert result == {"page_type": "floor_plan", "rationale": ""}


# Raw answers measured with eval/page_type_raw_text.py (page_type_probe/sysprompt_*.json):
# the page_type field is complete and first, the JSON around it is not.
_UNBALANCED_QUOTE = (
    '{"page_type": "floor_plan", "rationale": "The image is labeled as an \'ELECTRICAL 4TH FLOOR '
    'PLANNING" and shows a floor plan of a single building floor."}'
)
_CUT_AT_TOKEN_LIMIT = (
    '[{"page_type": "non_architectural_document", "rationale": "The document is an electrical '
    'schematic diagram showing various components, labels, and notes'
)


def test_parse_recovers_page_type_when_the_rationale_breaks_the_json():
    result = UnslothQwenBackend._parse_page_type_response(_UNBALANCED_QUOTE)
    assert result["page_type"] == "floor_plan"
    assert result["rationale"] == UnslothQwenBackend.PAGE_TYPE_FIELD_ONLY_RATIONALE


def test_parse_recovers_page_type_from_a_response_cut_at_the_token_limit():
    result = UnslothQwenBackend._parse_page_type_response(_CUT_AT_TOKEN_LIMIT)
    assert result["page_type"] == "non_architectural_document"
    assert result["rationale"] == UnslothQwenBackend.PAGE_TYPE_FIELD_ONLY_RATIONALE


def test_parse_object_inside_an_array_keeps_its_rationale():
    result = UnslothQwenBackend._parse_page_type_response(
        '[{"page_type": "floor_plan", "rationale": "rooms of one floor"}]'
    )
    assert result == {"page_type": "floor_plan", "rationale": "rooms of one floor"}


def test_recovered_page_type_outside_the_categories_still_falls_back():
    result = UnslothQwenBackend._parse_page_type_response('{"page_type": "electrical_plan", "rationale": "a "x" b"}')
    assert result["page_type"] == "other"
    assert "electrical_plan" in result["rationale"]


def test_parse_an_empty_array_is_still_unparseable():
    # Seed 31337's answer under the JSON-array system message: no page_type to recover.
    assert UnslothQwenBackend._parse_page_type_response("[]") == {
        "page_type": "other", "rationale": "unparseable response"}


def test_parse_broken_json_without_a_page_type_field_is_still_invalid():
    result = UnslothQwenBackend._parse_page_type_response('{"rationale": "a "b" c"}')
    assert result == {"page_type": "other", "rationale": "invalid JSON"}


class _FakeBackend:
    """Mimics UnslothQwenBackend's classify_page_type return shape,
    without model internals."""

    def __init__(self, response: dict):
        self._response = response
        self.calls = []

    def classify_page_type(self, image_path):
        self.calls.append(image_path)
        return self._response


def test_adapter_translates_backend_dict_to_result():
    fake = _FakeBackend({"page_type": "non_architectural_document", "rationale": "a schedule"})
    adapter = UnslothPageClassifier(fake)

    result = adapter.classify("page000.png")

    assert result == PageTypeResult(
        page_type="non_architectural_document", rationale="a schedule"
    )
    assert fake.calls == ["page000.png"]


def test_pipeline_page_classifier_none_when_disabled():
    from preprocessing_annotations.orchestration.pipeline import AnnotationPipeline
    from preprocessing_annotations.config import PipelineConfig

    pipeline = AnnotationPipeline(PipelineConfig())  # use_page_type defaults False

    assert pipeline.page_classifier is None
    # Confirms no VLM was constructed as a side effect of the check.
    assert pipeline._vlm_annotator is None


def test_pipeline_page_classifier_resolves_for_unsloth_backend():
    from preprocessing_annotations.orchestration.pipeline import AnnotationPipeline
    from preprocessing_annotations.config import PipelineConfig

    config = PipelineConfig()
    config.use_page_type = True
    config.vlm.backend = "unsloth"
    pipeline = AnnotationPipeline(config)
    # Avoid a real model load: inject a fake already-constructed backend
    # the same way pipeline.py's lazy `vlm_annotator` property would.
    pipeline._vlm_annotator = UnslothQwenBackend(config.vlm)

    classifier = pipeline.page_classifier

    assert isinstance(classifier, UnslothPageClassifier)
    # Resolved once, cached -- second access returns the same instance.
    assert pipeline.page_classifier is classifier


# ── System message of the page-type call ──────────────────────────────────────
# Measured (page_type_probe/sysprompt_array.json vs sysprompt_object.json, same
# 14 pages, same seeds): under the JSON-array system message every local call
# shares, seed 31337 answered "[]" on all 14 pages; under the object form it
# answered a page type on all 14.

from preprocessing_annotations.vlm import prompt_templates  # noqa: E402


def test_object_system_prompt_mirrors_the_array_one():
    array = prompt_templates.build_json_array_system_prompt()
    assert prompt_templates.build_json_object_system_prompt() == array.replace(
        "valid JSON arrays", "a valid JSON object").replace("'['", "'{'").replace("JSON array.", "JSON object.")


def test_object_system_prompt_is_versioned():
    assert prompt_templates.PROMPT_VERSIONS["build_json_object_system_prompt"] == prompt_templates._hash(
        prompt_templates.build_json_object_system_prompt())


def _bare_backend():
    backend = UnslothQwenBackend.__new__(UnslothQwenBackend)
    backend.config = type("Cfg", (), {"page_type_max_new_tokens": 128})()
    return backend


def test_page_type_call_sends_the_object_system_prompt():
    backend = _bare_backend()
    sent = {}
    backend._open_image_rgb = lambda path: "image"
    backend._resize_for_detection = lambda image: (image, 1.0)

    def generate(image, prompt, max_new_tokens, system_prompt=None):
        sent.update(prompt=prompt, system_prompt=system_prompt)
        return '{"page_type": "floor_plan", "rationale": "rooms"}'

    backend._generate_for_image = generate
    assert backend.classify_page_type("page.png")["page_type"] == "floor_plan"
    assert sent["system_prompt"] == prompt_templates.build_json_object_system_prompt()
    assert sent["prompt"] == prompt_templates.build_page_type_prompt_unsloth()


class _ChatTokenizer:
    def __init__(self):
        self.messages = None

    def apply_chat_template(self, messages, add_generation_prompt):
        self.messages = messages
        return "templated"

    def __call__(self, image, text, add_special_tokens, return_tensors):
        return type("Enc", (), {"to": lambda self, device: self})()


def _system_text(tokenizer):
    return tokenizer.messages[0]["content"][0]["text"]


def test_encoding_keeps_the_array_system_prompt_by_default():
    backend = _bare_backend()
    backend.tokenizer, backend.device = _ChatTokenizer(), "cpu"
    backend._encode_image_prompt("image", "prompt")
    assert _system_text(backend.tokenizer) == prompt_templates.build_json_array_system_prompt()


def test_encoding_uses_the_system_prompt_it_is_given():
    backend = _bare_backend()
    backend.tokenizer, backend.device = _ChatTokenizer(), "cpu"
    backend._encode_image_prompt("image", "prompt", system_prompt="custom")
    assert _system_text(backend.tokenizer) == "custom"
