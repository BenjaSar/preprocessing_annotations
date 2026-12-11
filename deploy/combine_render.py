"""xmarva's input images: the run's pages rendered without the PDF's annotation layer.

Decision 2026-12-10 (plan/xmarva_room_fallback_improvement_2026-12-09.md
sections 16-17): on 31 of the 48 GT pages the Avi-on overlay (logo, device
markups) is stored as PDF annotations over the sheet. Rendering those pages
with annotations hidden removed every logo box xmarva drew there and raised
extent precision .7040 -> .7097 on those pages; a control render with
annotations shown was pixel-identical to the run's image on 31/31.

Per page of the run's images/, staged under one directory with the same file
names (the predictions are keyed by file name):
  * its source PDF page has annotations -> rendered with them hidden, by the
    pipeline's own renderer and scale (PDFExtractor.render_page, the run's
    recorded pdf dpi);
  * otherwise the run's image itself (hard link, else copy): with no
    annotations to hide it is already that render.
The run's image is used, and the reason recorded, also when the run's input
is not a PDF, the source PDF is gone, or the render's size differs from the
run's image (the predictions must stay in the image's pixel space).

Nothing under the run directory is written but `staging`.
"""

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF
from PIL import Image

from preprocessing_annotations.config import PDFConfig
from preprocessing_annotations.ingestion.pdf_extractor import PDFExtractor, page_source

CONFIG_FILE = "pipeline_config.json"
MANIFEST_GLOB = "run_manifest_*.json"
PDF_SUFFIX = ".pdf"

RENDERED = "rendered_without_annotations"
RUN_IMAGE = "run_image"

# Why a page used the run's image.
NO_ANNOTATIONS = "no_pdf_annotations"
NO_SOURCE_PDF = "no_source_pdf"
SIZE_MISMATCH = "render_size_differs"


def run_input(run_dir: Path) -> Optional[Path]:
    """The input the pipeline ran on (`-i/--input` of the run's latest manifest), or None."""
    manifests = sorted(Path(run_dir).glob(MANIFEST_GLOB))
    if not manifests:
        return None
    argv = json.loads(manifests[-1].read_text()).get("argv") or []
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--input", "-i")
    value = parser.parse_known_args(argv[1:])[0].input
    return Path(value) if value else None


def source_pdf(input_path: Optional[Path], stem: str) -> Optional[Path]:
    """The page's source PDF, by the pipeline's own rule (AnnotationPipeline._source_pdf_for)."""
    source = page_source(stem)
    if input_path is None or source is None:
        return None
    candidate = input_path if input_path.suffix.lower() == PDF_SUFFIX else input_path / f"{source[0]}{PDF_SUFFIX}"
    return candidate if candidate.is_file() else None


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _render_without_annotations(extractor: PDFExtractor, pdf: Path, index: int) -> Optional[Image.Image]:
    """The page with its annotations hidden, or None when it has none."""
    with fitz.open(pdf) as doc:
        page = doc[index]
        if page.first_annot is None:
            return None
        return extractor.render_page(page, annotations=False)


def stage_inputs(run_dir: Path, names: List[str], staging: Path) -> Dict[str, Any]:
    """Write xmarva's input for each page name under `staging`; return the record of what each page used."""
    run_dir = Path(run_dir)
    images = run_dir / "images"
    dpi = json.loads((run_dir / CONFIG_FILE).read_text())["pdf"]["dpi"]
    extractor = PDFExtractor(PDFConfig(dpi=dpi))
    input_path = run_input(run_dir)
    staging.mkdir(parents=True, exist_ok=True)
    pages: Dict[str, Dict[str, Any]] = {}
    for name in names:
        stem = Path(name).stem
        pdf = source_pdf(input_path, stem)
        rendered = _render_without_annotations(extractor, pdf, page_source(stem)[1]) if pdf else None
        reason = None if rendered else (NO_ANNOTATIONS if pdf else NO_SOURCE_PDF)
        if rendered is not None:
            with Image.open(images / name) as original:
                if rendered.size != original.size:
                    rendered, reason = None, SIZE_MISMATCH
        if rendered is not None:
            rendered.save(staging / name)
            pages[name] = {"input": RENDERED}
        else:
            _link_or_copy(images / name, staging / name)
            pages[name] = {"input": RUN_IMAGE, "reason": reason}
    counts: Dict[str, int] = {}
    for page in pages.values():
        key = page.get("reason") or page["input"]
        counts[key] = counts.get(key, 0) + 1
    return {"input_path": str(input_path) if input_path else None, "dpi": dpi,
            "pages_by_input": counts, "pages": pages}
