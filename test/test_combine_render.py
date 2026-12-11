"""deploy/combine_render.py: xmarva's input, rendered without the PDF's annotation layer,
and PDFExtractor.render_page, through which the pipeline renders every page.

Real PDFs made here with PyMuPDF; no model, no GPU.
"""

import json
import os
import sys
from pathlib import Path

import fitz
import pytest
from PIL import Image, ImageChops

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "deploy"))

from combine_render import (  # noqa: E402
    NO_ANNOTATIONS, NO_SOURCE_PDF, RENDERED, RUN_IMAGE, SIZE_MISMATCH,
    run_input, source_pdf, stage_inputs,
)
from preprocessing_annotations.config import PDFConfig  # noqa: E402
from preprocessing_annotations.ingestion.pdf_extractor import PDFExtractor  # noqa: E402

DPI = 72
DOC = "plan"


def _pdf(path: Path) -> Path:
    """Two pages with a line drawing; page 0 also carries a rectangle annotation."""
    doc = fitz.open()
    for index in range(2):
        page = doc.new_page(width=200, height=150)
        page.draw_line((10, 10), (190, 140))
        if index == 0:
            page.add_rect_annot(fitz.Rect(120, 20, 180, 60))
    doc.save(path)
    doc.close()
    return path


def _same_pixels(a: Image.Image, b: Image.Image) -> bool:
    return a.size == b.size and ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox() is None


def _run(tmp_path: Path, input_arg=None, argv=None) -> Path:
    """A run whose images/ are the pipeline's own renders of the PDF's pages."""
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    pdf = _pdf(inputs / f"{DOC}.pdf")
    run = tmp_path / "run"
    (run / "images").mkdir(parents=True)
    for image, index in PDFExtractor(PDFConfig(dpi=DPI)).extract(pdf):
        image.save(run / "images" / f"{DOC}_page{index:03d}.png")
    (run / "pipeline_config.json").write_text(json.dumps({"pdf": {"dpi": DPI}}))
    argv = argv or ["main.py", "-i", str(input_arg or inputs), "-o", str(run)]
    (run / "run_manifest_2026-12-10_000000.json").write_text(json.dumps({"argv": argv}))
    return run


NAMES = [f"{DOC}_page000.png", f"{DOC}_page001.png"]


# --- the pipeline's own render is unchanged ---------------------------------

def test_render_page_by_default_is_the_page_extract_writes(tmp_path):
    pdf = _pdf(tmp_path / "p.pdf")
    extractor = PDFExtractor(PDFConfig(dpi=DPI))
    extracted = dict((index, image) for image, index in extractor.extract(pdf))
    with fitz.open(pdf) as doc:
        for index, page in enumerate(doc):
            scale = extractor._page_scale(page)
            legacy = page.get_pixmap(matrix=fitz.Matrix(scale, scale))  # extract()'s call before render_page
            legacy_image = Image.frombytes("RGB", (legacy.width, legacy.height), legacy.samples)
            assert _same_pixels(extracted[index], legacy_image)
            assert _same_pixels(extractor.render_page(page), extracted[index])


def test_render_page_can_hide_the_annotation_layer(tmp_path):
    pdf = _pdf(tmp_path / "p.pdf")
    extractor = PDFExtractor(PDFConfig(dpi=DPI))
    with fitz.open(pdf) as doc:
        annotated, plain = doc[0], doc[1]
        assert not _same_pixels(extractor.render_page(annotated), extractor.render_page(annotated, annotations=False))
        assert _same_pixels(extractor.render_page(plain), extractor.render_page(plain, annotations=False))


# --- staging -----------------------------------------------------------------

def test_an_annotated_page_is_rendered_without_its_annotations(tmp_path):
    run = _run(tmp_path)
    record = stage_inputs(run, NAMES, tmp_path / "staged")

    assert record["pages"][NAMES[0]] == {"input": RENDERED}
    with Image.open(tmp_path / "staged" / NAMES[0]) as staged, Image.open(run / "images" / NAMES[0]) as original:
        assert staged.size == original.size and not _same_pixels(staged, original)
        with fitz.open(tmp_path / "inputs" / f"{DOC}.pdf") as doc:
            hidden = PDFExtractor(PDFConfig(dpi=DPI)).render_page(doc[0], annotations=False)
        assert _same_pixels(staged, hidden)


def test_a_page_without_annotations_is_the_run_image_itself(tmp_path):
    run = _run(tmp_path)
    record = stage_inputs(run, NAMES, tmp_path / "staged")

    assert record["pages"][NAMES[1]] == {"input": RUN_IMAGE, "reason": NO_ANNOTATIONS}
    assert os.path.samefile(tmp_path / "staged" / NAMES[1], run / "images" / NAMES[1])
    assert record["pages_by_input"] == {RENDERED: 1, NO_ANNOTATIONS: 1}
    assert record["dpi"] == DPI


def test_the_run_images_are_never_changed(tmp_path):
    run = _run(tmp_path)
    before = {p.name: p.read_bytes() for p in (run / "images").iterdir()}
    stage_inputs(run, NAMES, tmp_path / "staged")
    assert {p.name: p.read_bytes() for p in (run / "images").iterdir()} == before


def test_a_missing_source_pdf_falls_back_to_the_run_image(tmp_path):
    run = _run(tmp_path)
    (tmp_path / "inputs" / f"{DOC}.pdf").unlink()
    record = stage_inputs(run, NAMES, tmp_path / "staged")
    assert {p["reason"] for p in record["pages"].values()} == {NO_SOURCE_PDF}


def test_a_render_of_another_size_falls_back_to_the_run_image(tmp_path):
    run = _run(tmp_path)
    Image.new("RGB", (10, 10), "white").save(run / "images" / NAMES[0])
    record = stage_inputs(run, NAMES, tmp_path / "staged")
    assert record["pages"][NAMES[0]] == {"input": RUN_IMAGE, "reason": SIZE_MISMATCH}
    with Image.open(tmp_path / "staged" / NAMES[0]) as staged:
        assert staged.size == (10, 10)


def test_an_image_that_is_not_a_pdf_page_uses_the_run_image(tmp_path):
    run = _run(tmp_path)
    Image.new("RGB", (20, 20), "white").save(run / "images" / "photo.png")
    record = stage_inputs(run, ["photo.png"], tmp_path / "staged")
    assert record["pages"]["photo.png"] == {"input": RUN_IMAGE, "reason": NO_SOURCE_PDF}


# --- where the run's input was ------------------------------------------------

def test_a_single_pdf_input_is_its_own_source(tmp_path):
    run = _run(tmp_path, input_arg=tmp_path / "inputs" / f"{DOC}.pdf")
    record = stage_inputs(run, NAMES, tmp_path / "staged")
    assert record["pages"][NAMES[0]] == {"input": RENDERED}


@pytest.mark.parametrize("form", ["--input", "-i", "--input="])
def test_every_spelling_of_the_input_option_is_read(tmp_path, form):
    run = tmp_path / "run"
    run.mkdir()
    argv = ["main.py", "--use-vlm", "--vlm-backend", "unsloth"]
    argv += [f"--input={tmp_path}"] if form.endswith("=") else [form, str(tmp_path)]
    (run / "run_manifest_x.json").write_text(json.dumps({"argv": argv}))
    assert run_input(run) == tmp_path


def test_the_latest_manifest_names_the_input(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_manifest_2026-01-01_000000.json").write_text(json.dumps({"argv": ["m", "-i", "/old"]}))
    (run / "run_manifest_2026-02-01_000000.json").write_text(json.dumps({"argv": ["m", "-i", "/new"]}))
    assert run_input(run) == Path("/new")


def test_a_run_without_a_manifest_has_no_input(tmp_path):
    assert run_input(tmp_path) is None
    assert source_pdf(None, f"{DOC}_page000") is None
