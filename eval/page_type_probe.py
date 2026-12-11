"""Measure the pipeline's page-type check (use_page_type, AV-6) on labelled pages. GPU.

Asks UnslothQwenBackend.classify_page_type -- the call STEP 3 makes when
--use-page-type is set -- for every page of a page list, once per seed, with
the model, adapter, room prompt and sampling environment the release declares
(deploy/release.json), through the pipeline's own VLMFactory. The adapter must
pass the release's own digest check, or nothing runs.

The model is loaded once. The backend re-seeds from config.seed before every
generation (_seed_generation), so setting config.seed per pass reproduces what
a run with that VLM_SEED would answer.

Page list (--pages): JSON list of {"image": path, "class": str or null,
"label_source": str}. Output (--out): the configuration used and, per seed,
per image: page_type, rationale, seconds. Written after every page; a rerun
with the same --out skips what is already answered. Scored by
eval/page_type_score.py (CPU).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "deploy"))

import release  # noqa: E402

# The pipeline's own option names for what the backend needs (pipeline.py main()).
_BACKEND_OPTIONS = ("--vlm-backend", "--unsloth-model", "--unsloth-room-prompt")


def release_backend_settings(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Backend, model, room prompt, adapter and env exactly as the release declares them."""
    parser = argparse.ArgumentParser(add_help=False)
    for option in _BACKEND_OPTIONS:
        parser.add_argument(option)
    flags = parser.parse_known_args(manifest["invocation"]["flags"])[0]
    return {
        "backend": flags.vlm_backend,
        "unsloth_model": flags.unsloth_model,
        "unsloth_room_prompt": flags.unsloth_room_prompt,
        "adapter": str(release.resolve_adapter(manifest)),
        "env": dict(manifest["invocation"]["env"]),
    }


def build_backend(settings: Dict[str, Any]):
    """The backend pipeline.vlm_annotator builds for these settings."""
    # VLMConfig reads its sampling fields from the environment at construction,
    # as a release run does from release.json's invocation env.
    os.environ.update(settings["env"])
    release._expose_pipeline()
    from preprocessing_annotations.config import PipelineConfig
    from preprocessing_annotations.vlm.vlm_backend import VLMFactory

    config = PipelineConfig()
    config.vlm.backend = settings["backend"]
    config.vlm.unsloth_model = settings["unsloth_model"]
    config.vlm.unsloth_room_prompt = settings["unsloth_room_prompt"]
    config.vlm.unsloth_adapter_path = settings["adapter"]
    return VLMFactory.create(config.vlm)


def run(pages: List[Dict[str, Any]], seeds: List[int], out: Path) -> Dict[str, Any]:
    manifest = release.load_manifest()
    settings = release_backend_settings(manifest)
    adapter_check = release.check_adapter(manifest, Path(settings["adapter"]))
    if not adapter_check["ok"]:
        raise SystemExit(f"the release's adapter is not usable: {json.dumps(adapter_check)}")

    result = json.loads(out.read_text()) if out.is_file() else {}
    result.update({"settings": settings, "code_fingerprint": release.current_fingerprint()})
    answers = result.setdefault("answers", {})
    backend = build_backend(settings)
    backend.initialize()
    result.update({"do_sample": backend.config.do_sample, "temperature": backend.config.temperature,
                   "max_new_tokens": backend.config.page_type_max_new_tokens})
    for seed in seeds:
        backend.config.seed = seed
        done = answers.setdefault(str(seed), {})
        for page in pages:
            image = page["image"]
            if image in done:
                continue
            started = time.monotonic()
            answer = backend.classify_page_type(image)
            done[image] = {**answer, "seconds": round(time.monotonic() - started, 2)}
            out.write_text(json.dumps(result, indent=1))
            print(f"seed {seed} {Path(image).name}: {answer['page_type']} ({done[image]['seconds']}s)", flush=True)
    out.write_text(json.dumps(result, indent=1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pages", type=Path, required=True, help="JSON list of {image, class, label_source}")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pages = json.loads(args.pages.read_text())
    missing = [p["image"] for p in pages if not Path(p["image"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} page image(s) missing, first: {missing[0]}")
    run(pages, args.seeds, args.out)


if __name__ == "__main__":
    main()
