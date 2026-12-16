"""Re-ask pages whose page-type answer failed to parse, keeping the raw model text. GPU.

eval/page_type_probe.py stores only what classify_page_type returns, so an
answer that fell back to "other" because the model's text could not be parsed
says nothing about what the model wrote. This re-asks a few such pages through
the same release backend and the same classify_page_type call, and records the
decoded text and the number of generated tokens next to the parsed answer.

The text is captured by wrapping the backend instance's _decode_generated, the
step every generation already passes through; nothing in src/ changes and the
call path is the one the pipeline uses.

Pages are chosen from a probe.json: for each --select-seed, the first --failed
pages whose answer is a parser fallback and the first --parsed pages that
parsed, each at most one per document, in sorted path order; with several
seeds, their selections are joined in the order given, without repeats.
--include adds named pages to the "included" group. Each chosen page is
re-asked for every --seeds value. "reproduced" says whether the re-asked parsed
answer equals the one stored in the probe for that seed (None when the probe
has none).

--system-prompt array|object sets, for each page-type call only, the system
message the backend sends: prompt_templates' JSON-array or JSON-object message.
"pipeline", the default, sends whatever the backend sends (the object message
since 2026-12-15; the array one before). Measured with it: page_type_probe/
sysprompt_{array,object}.json.
"""

import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import page_type_probe  # noqa: E402

# The rationales UnslothQwenBackend._parse_page_type_response returns when it
# falls back to "other" (src/preprocessing_annotations/vlm/vlm_backend.py).
PARSE_FALLBACK_RATIONALES = ("unparseable response", "invalid JSON")
UNRECOGNIZED_PREFIX = "unrecognized page_type:"

PIPELINE_SYSTEM_PROMPT = "pipeline"
SYSTEM_PROMPTS = (PIPELINE_SYSTEM_PROMPT, "array", "object")


def is_parse_fallback(answer: Dict[str, Any]) -> bool:
    rationale = str(answer.get("rationale", ""))
    return rationale in PARSE_FALLBACK_RATIONALES or rationale.startswith(UNRECOGNIZED_PREFIX)


def document_of(image: str) -> str:
    """The page's document: its file name up to the last "_page"."""
    name = Path(image).name
    return name.rsplit("_page", 1)[0]


def _first_per_document(images: List[str], limit: int) -> List[str]:
    chosen, seen = [], set()
    for image in sorted(images):
        if len(chosen) == limit:
            break
        if document_of(image) not in seen:
            seen.add(document_of(image))
            chosen.append(image)
    return chosen


def select_pages(seed_answers: Dict[str, Dict[str, Any]], failed: int, parsed: int) -> Dict[str, List[str]]:
    if failed < 0 or parsed < 0:
        raise ValueError("--failed and --parsed must not be negative")
    failures = [image for image, answer in seed_answers.items() if is_parse_fallback(answer)]
    successes = [image for image, answer in seed_answers.items() if not is_parse_fallback(answer)]
    return {"failed": _first_per_document(failures, failed), "parsed": _first_per_document(successes, parsed)}


def merge_selections(selections: List[Dict[str, List[str]]]) -> Dict[str, List[str]]:
    """Join per-seed selections group by group, in order, dropping repeats."""
    merged: Dict[str, List[str]] = {}
    for selection in selections:
        for group, images in selection.items():
            chosen = merged.setdefault(group, [])
            chosen.extend(image for image in images if image not in chosen)
    return merged


def add_included(selection: Dict[str, List[str]], images: List[str]) -> Dict[str, List[str]]:
    """The selection plus an "included" group of the named pages not already chosen."""
    already = {image for chosen in selection.values() for image in chosen}
    extra = [image for image in dict.fromkeys(images) if image not in already]
    return {**selection, "included": extra} if extra else dict(selection)


def system_prompt_text(prompt_module: Any, form: str) -> Optional[str]:
    """The system message `form` names; None for "pipeline" (the backend's own)."""
    if form not in SYSTEM_PROMPTS:
        raise ValueError(f"system prompt must be one of {SYSTEM_PROMPTS}")
    return {
        PIPELINE_SYSTEM_PROMPT: None,
        "array": prompt_module.build_json_array_system_prompt(),
        "object": prompt_module.build_json_object_system_prompt(),
    }[form]


@contextmanager
def page_type_system_prompt(prompt_module: Any, text: Optional[str]):
    """Within the block, the page-type call's system message (build_json_object_system_prompt) is `text`.

    None leaves it alone."""
    if text is None:
        yield
        return
    original = prompt_module.build_json_object_system_prompt
    prompt_module.build_json_object_system_prompt = lambda: text
    try:
        yield
    finally:
        prompt_module.build_json_object_system_prompt = original


def record_raw_text(backend: Any) -> List[Dict[str, Any]]:
    """Wrap backend._decode_generated so each decode appends {text, generated_tokens}."""
    captured: List[Dict[str, Any]] = []
    decode: Callable[..., str] = backend._decode_generated

    def recording(output_ids: Any, input_len: int) -> str:
        text = decode(output_ids, input_len)
        captured.append({"text": text, "generated_tokens": int(output_ids.shape[-1]) - int(input_len)})
        return text

    backend._decode_generated = recording
    return captured


def reproduced(stored: Optional[Dict[str, Any]], answer: Dict[str, Any]) -> Optional[bool]:
    if stored is None:
        return None
    return stored.get("page_type") == answer["page_type"] and stored.get("rationale") == answer["rationale"]


def run(
    probe: Dict[str, Any], select_seeds: List[int], seeds: List[int], failed: int, parsed: int,
    include: List[str], system_prompt: str, out: Path,
) -> Dict[str, Any]:
    from preprocessing_annotations.vlm import prompt_templates

    forced = system_prompt_text(prompt_templates, system_prompt)
    selection = add_included(
        merge_selections([select_pages(probe["answers"][str(seed)], failed, parsed) for seed in select_seeds]),
        include,
    )
    manifest = page_type_probe.release.load_manifest()
    settings = page_type_probe.release_backend_settings(manifest)
    adapter_check = page_type_probe.release.check_adapter(manifest, Path(settings["adapter"]))
    if not adapter_check["ok"]:
        raise SystemExit(f"the release's adapter is not usable: {json.dumps(adapter_check)}")

    backend = page_type_probe.build_backend(settings)
    backend.initialize()
    captured = record_raw_text(backend)
    result: Dict[str, Any] = {
        "settings": settings,
        "code_fingerprint": page_type_probe.release.current_fingerprint(),
        "do_sample": backend.config.do_sample,
        "temperature": backend.config.temperature,
        "max_new_tokens": backend.config.page_type_max_new_tokens,
        "selected_from_seeds": select_seeds,
        "system_prompt": system_prompt,
        "system_prompt_text": forced,
        "selection": selection,
        "answers": {},
    }
    for seed in seeds:
        backend.config.seed = seed
        done = result["answers"].setdefault(str(seed), {})
        for group, images in selection.items():
            for image in images:
                captured.clear()
                started = time.monotonic()
                with page_type_system_prompt(prompt_templates, forced):
                    answer = backend.classify_page_type(image)
                raw = captured[-1] if captured else {"text": None, "generated_tokens": None}
                done[image] = {
                    "group": group,
                    **answer,
                    "raw_text": raw["text"],
                    "generated_tokens": raw["generated_tokens"],
                    "seconds": round(time.monotonic() - started, 2),
                    "reproduced": reproduced(probe["answers"].get(str(seed), {}).get(image), answer),
                }
                out.write_text(json.dumps(result, indent=1))
                print(f"seed {seed} [{group}] {Path(image).name}: {answer['page_type']} "
                      f"tokens={raw['generated_tokens']} reproduced={done[image]['reproduced']}", flush=True)
    out.write_text(json.dumps(result, indent=1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe", type=Path, required=True, help="probe.json from eval/page_type_probe.py")
    parser.add_argument("--select-seed", type=int, nargs="+", required=True,
                        help="seeds whose answers choose the pages")
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="seeds to re-ask each page with")
    parser.add_argument("--failed", type=int, required=True, help="pages with a parser-fallback answer")
    parser.add_argument("--parsed", type=int, required=True, help="pages whose answer parsed, as controls")
    parser.add_argument("--include", nargs="*", default=[], help="page images to re-ask as well")
    parser.add_argument("--system-prompt", choices=SYSTEM_PROMPTS, default=PIPELINE_SYSTEM_PROMPT,
                        help="system message for the page-type call: the backend's own, or the array/object form")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    probe = json.loads(args.probe.read_text())
    missing = [seed for seed in args.select_seed if str(seed) not in probe.get("answers", {})]
    if missing:
        raise SystemExit(f"seed(s) {missing} have no answers in {args.probe}")
    absent = [image for image in args.include if not Path(image).is_file()]
    if absent:
        raise SystemExit(f"--include page(s) not found: {absent}")
    run(probe, args.select_seed, args.seeds, args.failed, args.parsed, args.include, args.system_prompt, args.out)


if __name__ == "__main__":
    main()
