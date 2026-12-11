"""
PDF extraction module for converting floor plan PDFs to images.

This module handles high-resolution rasterization of PDF pages,
optimized for MEP floor plans where small symbols require high DPI.
"""

import logging
import re
from pathlib import Path
from typing import Generator, Optional, Tuple, List

import fitz  # PyMuPDF
from PIL import Image
import io

try:
    from ..config import PDFConfig
except ImportError:
    from config import PDFConfig

try:
    from .ocr_extractor import TextDetection, _normalized_bbox_to_quad
except ImportError:
    from ocr_extractor import TextDetection, _normalized_bbox_to_quad

logger = logging.getLogger(__name__)

# Page images are written as ``{pdf_stem}_page{N:03d}`` (extract_to_directory).
_PAGE_STEM = re.compile(r"^(?P<pdf_stem>.+)_page(?P<index>\d+)$")


def page_source(stem: str) -> Optional[Tuple[str, int]]:
    """(pdf stem, page index) encoded in a page image's stem, or None."""
    match = _PAGE_STEM.match(stem)
    return (match["pdf_stem"], int(match["index"])) if match else None


class PDFExtractionError(Exception):
    """Raised when PDF extraction fails."""

    pass


class PDFExtractor:
    """
    Extracts pages from PDF files as high-resolution images.

    Attributes:
        config: PDFConfig with extraction parameters.

    Example:
        extractor = PDFExtractor(PDFConfig(dpi=300))
        for image, page_num in extractor.extract("floorplan.pdf"):
            image.save(f"page_{page_num}.png")
    """

    # PDF user-space is defined at 72 points per inch.
    _PDF_POINTS_PER_INCH = 72.0

    # extract_text_layer: PDF text has no OCR recognition score. Fixed,
    # named placeholder -- NOT a real confidence, so downstream
    # length-aware confidence thresholds see a value, not None/garbage.
    PDF_TEXT_LAYER_CONFIDENCE = 1.0

    def __init__(self, config: Optional[PDFConfig] = None):
        self.config = config or PDFConfig()

    def render_page(self, page: "fitz.Page", annotations: bool = True) -> Image.Image:
        """One page at the pipeline's scale (_page_scale), as a PIL image.

        extract() renders every page image through this. annotations=False hides
        the PDF's annotation layer (markups drawn over the sheet); only the
        room-combine step asks for that (deploy/combine_render.py), as xmarva's
        input. PyMuPDF renders annotations by default, so the default is the
        same pixels the pipeline has always rendered.
        """
        scale = self._page_scale(page)
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), annots=annotations)
        return Image.open(io.BytesIO(pix.tobytes("png")))

    def _page_scale(self, page: "fitz.Page") -> float:
        """Rasterization scale: the configured flat dpi, adjusted toward
        `config.min_longest_edge_px` depending on `config.enforce_min_edge_floor`.

        `min_longest_edge_px` is documented (see its own comment) as a FLOOR —
        every page should rasterize to at least that many pixels on its longest
        edge, raising dpi for small physical sheets whose glyphs would otherwise
        be too small for OCR/VLM. That floor was never actually implemented here:
        this method used to only ever cap large sheets DOWN to that value,
        contradicting the field's own contract, because up-scaling small sheets
        was tried previously and, on a CPU-only OCR host, drove those pages'
        detection memory past the RAM ceiling.

        `enforce_min_edge_floor=False` (default) preserves that legacy cap-only
        behavior exactly, pending a memory measurement. Once validated, flipping
        it to True makes this raise dpi for small sheets as the field always
        claimed — downstream stages (OCR's own resize, the VLM pre-resize, the
        bbox validators) already independently cap back down to the same
        ceiling regardless of how a page got up there, so this should land
        small sheets in the same already-proven-safe 4500px territory large
        sheets run in today, not beyond it — an inference, not yet measured.
        """
        base_scale = self.config.dpi / self._PDF_POINTS_PER_INCH
        longest_edge_pts = max(page.rect.width, page.rect.height)
        if longest_edge_pts <= 0:
            return base_scale
        floor_scale = self.config.min_longest_edge_px / longest_edge_pts
        if self.config.enforce_min_edge_floor:
            return max(base_scale, floor_scale)
        return min(base_scale, floor_scale)

    def extract_text_layer(
        self, pdf_path: str | Path, page_index: int
    ) -> List[TextDetection]:
        """PDF text-layer extraction (Prototype, 2026-08-20 audit): recover
        room labels present in a PDF's embedded text but missed by OCR on
        the rasterized page -- confirmed real on Lake Shore Electrical
        p002 ('JANITOR' exists in the PDF text layer, OCR found nothing at
        the same location).

        NOT a fix for every source: 4 of 13 project PDFs carry substantial
        room-label text (the Electrical-series PDFs); the "...FLAT" PDFs
        and some others have zero extractable words (text outlined to
        curves) -- this method returns [] there, which is the correct,
        harmless answer, not a failure.

        Uses self._page_scale(page) -- the SAME scale that produced the
        raster this detection's coordinates must align with. Recomputing
        scale independently here would silently misalign every returned
        bbox; reusing the existing method is the point, not a style choice.

        Confidence is a fixed placeholder (PDF text has no OCR score) --
        callers that threshold on confidence must treat this value as
        "not OCR-comparable", not as a real recognition score.
        """
        pdf_path = Path(pdf_path)
        detections: List[TextDetection] = []
        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            logger.warning(f"extract_text_layer: could not open {pdf_path}: {e}")
            return detections

        try:
            if page_index < 0 or page_index >= len(doc):
                return detections
            page = doc[page_index]
            scale = self._page_scale(page)
            for x0, y0, x1, y1, text, *_ in page.get_text("words"):
                detections.append(
                    TextDetection(
                        bbox=_normalized_bbox_to_quad(
                            (x0 * scale, y0 * scale, x1 * scale, y1 * scale)
                        ),
                        text=text,
                        confidence=self.PDF_TEXT_LAYER_CONFIDENCE,
                    )
                )
        except Exception as e:
            logger.warning(
                f"extract_text_layer: failed on {pdf_path} page {page_index}: {e}"
            )
        finally:
            doc.close()

        return detections

    def extract(
        self, pdf_path: str | Path
    ) -> Generator[Tuple[Image.Image, int], None, None]:
        """
        Extract pages from a PDF as PIL Images.

        Args:
            pdf_path: Path to the PDF file.

        Yields:
            Tuple of (PIL.Image, page_number) for each page.

        Raises:
            PDFExtractionError: If the PDF cannot be opened or processed.
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise PDFExtractionError(f"PDF file not found: {pdf_path}")

        if not pdf_path.suffix.lower() == ".pdf":
            raise PDFExtractionError(f"Not a PDF file: {pdf_path}")

        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            raise PDFExtractionError(f"Failed to open PDF {pdf_path}: {e}") from e

        try:
            # Determine page range
            if self.config.page_range:
                start, end = self.config.page_range
                pages = range(start, min(end, len(doc)))
            else:
                pages = range(len(doc))

            for page_num in pages:
                try:
                    image = self.render_page(doc[page_num])

                    logger.debug(
                        f"Extracted page {page_num} from {pdf_path.name}: "
                        f"{image.width}x{image.height}px"
                    )

                    yield image, page_num

                except Exception as e:
                    logger.error(f"Failed to extract page {page_num} from {pdf_path}: {e}")
                    continue

        finally:
            doc.close()

    def extract_to_directory(
        self,
        pdf_path: str | Path,
        output_dir: str | Path,
        filename_prefix: Optional[str] = None,
    ) -> List[Path]:
        """
        Extract all pages from a PDF and save to a directory.

        Args:
            pdf_path: Path to the PDF file.
            output_dir: Directory to save extracted images.
            filename_prefix: Optional prefix for output files. Defaults to PDF stem.

        Returns:
            List of paths to extracted image files.

        Raises:
            PDFExtractionError: If extraction or saving fails.
        """
        pdf_path = Path(pdf_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        prefix = filename_prefix or pdf_path.stem
        output_paths = []

        for image, page_num in self.extract(pdf_path):
            output_path = output_dir / f"{prefix}_page{page_num:03d}.png"

            try:
                image.save(output_path, self.config.output_format)
                output_paths.append(output_path)
                logger.info(f"Saved: {output_path}")
            except Exception as e:
                logger.error(f"Failed to save {output_path}: {e}")

        return output_paths

    def batch_extract(
        self, pdf_dir: str | Path, output_dir: str | Path
    ) -> dict[str, List[Path]]:
        """
        Extract all PDFs from a directory.

        Args:
            pdf_dir: Directory containing PDF files.
            output_dir: Directory to save extracted images.

        Returns:
            Dictionary mapping PDF names to lists of extracted image paths.
        """
        pdf_dir = Path(pdf_dir)
        output_dir = Path(output_dir)

        if not pdf_dir.exists():
            raise PDFExtractionError(f"PDF directory not found: {pdf_dir}")

        results = {}
        pdf_files = sorted(pdf_dir.glob("*.pdf"))

        if not pdf_files:
            logger.warning(f"No PDF files found in {pdf_dir}")
            return results

        logger.info(f"Processing {len(pdf_files)} PDF files")

        for pdf_path in pdf_files:
            try:
                output_paths = self.extract_to_directory(pdf_path, output_dir)
                results[pdf_path.name] = output_paths
                logger.info(f"Extracted {len(output_paths)} pages from {pdf_path.name}")
            except PDFExtractionError as e:
                logger.error(f"Skipping {pdf_path.name}: {e}")
                results[pdf_path.name] = []

        return results


# ---------------------------------------------------------------------------
# Plan-type classifier
# ---------------------------------------------------------------------------

class PageTypeClassifier:
    """
    Classify extracted PDF pages by content type before running OCR.

    The pipeline previously ran full OCR+filter on every page, including
    legend pages, schedule pages, general notes sheets, and title blocks.
    These pages contain hundreds of text tokens that generate false room
    candidates, requiring extensive downstream filtering.

    This classifier runs a fast lightweight heuristic pass first:
    - If a page is a notes/legend/schedule page, it is written to a
      ``skipped/`` directory with a reason code instead of being processed.
    - Floor plan pages proceed normally.

    This eliminates 30–50% of false positive candidates at their source and
    reduces total OCR runtime proportionally.

    Detection method:
    1. Extract embedded text from the PDF page (fast, no OCR).
    2. Check text-to-page-area ratio: pages with dense text are usually
       documentation, not floor plans.
    3. Match header patterns against known legend/schedule/notes keywords.
    """

    # Fraction of page area covered by text bounding boxes.
    # Above this threshold the page is considered "text-heavy" (notes/schedule).
    TEXT_AREA_THRESHOLD: float = 0.12

    # Manufacturer product cut-sheets (lighting fixture spec sheets, etc.)
    # embed the spec tables/photos as raster images with almost no
    # extractable text layer -- just a thin title-block boilerplate.
    # Measured against corpus_batch2 (75 confirmed real floor-plan pages,
    # 6 confirmed cut-sheet pages from one PDF): cut-sheet pages topped out
    # at 621 chars of embedded text; the shortest genuine floor plan (after
    # excluding the same two cut-sheet pages that separately false-positive
    # via FLOOR_PLAN_PATTERNS, a pre-existing and separate issue) was 1195
    # chars. 1000 sits in that gap with margin on both sides.
    SPARSE_TEXT_THRESHOLD_CHARS: int = 1000

    # Keywords that appear on cut-sheet/catalog pages but are otherwise too
    # common in general-notes boilerplate ("refer to specifications...") to
    # use standalone -- 17/75 confirmed real floor-plan pages in this corpus
    # contain "SPECIFICATION" somewhere. Only safe when combined with the
    # sparse-text-length gate above.
    _SPARSE_PAGE_PATTERNS = re.compile(r"SPECIFICATION", re.IGNORECASE)

    # Master sheet-index / drawing-index pages list OTHER sheets' titles in a
    # table (e.g. a row reading "SITE LIGHTING PLANS"), so FLOOR_PLAN_PATTERNS
    # (checked first, below) matches on a REFERENCED title instead of the
    # page's own content -- confirmed real case: a page titled "SHEET INDEX &
    # GENERAL NOTES" was misclassified "floor_plan" because its own index
    # table listed a sheet called "SITE LIGHTING PLANS", matching
    # LIGHTING\s+(PLAN|LAYOUT). This override runs BEFORE FLOOR_PLAN_PATTERNS
    # to fix that.
    #
    # Deliberately excludes "TITLE SHEET" (present in NOTES_PATTERNS below,
    # which runs after FLOOR_PLAN_PATTERNS and is not affected by this): a
    # corpus-wide check found "TITLE\nSHEET" false-matching on every page of
    # an unrelated real floor-plan PDF (220301_Elect_plans_05.pdf, all 8
    # pages) -- PyMuPDF's text extraction scrambles the title-block field
    # label "SHEET TITLE:" (present on every drawing sheet) into
    # "...TITLE\nSHEET NO..." across a line break, which a bare
    # `TITLE\s+SHEET` pattern matches regardless of intent. "SHEET INDEX" and
    # "DRAWING INDEX" do not have this failure mode (checked corpus-wide,
    # zero false collisions) because there is no equally common title-block
    # field pair that reorders into either phrase.
    _INDEX_PAGE_OVERRIDE_PATTERN = re.compile(
        r"(SHEET\s+INDEX|DRAWING\s+INDEX)", re.IGNORECASE
    )

    # Patterns that strongly indicate this is NOT a floor plan page.
    #
    # IMPORTANT: Only include patterns that are EXCLUSIVELY found on
    # notes/legend/schedule pages.  Standard architectural title block
    # boilerplate (DRAWING TITLE, PROJECT NO., SEAL & SIGNATURE,
    # ARCHITECT OF RECORD, NYC DOB NUMBER, WORKING DWG, etc.) appears
    # on EVERY page of a drawing set and must NOT be included here.
    # Including them caused false-positive classification of valid floor
    # plans as "notes_page", silently removing them from the pipeline.
    NOTES_PATTERNS = re.compile(
        r"(GENERAL\s+NOTES?|SYMBOL\s+LIST|LEGEND|ABBREVIATIONS?"
        r"|ELECTRICAL\s+SCHEDULE|PANEL\s+SCHEDULE|FIXTURE\s+SCHEDULE"
        r"|DOOR\s+SCHEDULE|WINDOW\s+SCHEDULE|FINISH\s+SCHEDULE"
        r"|SHEET\s+INDEX|DRAWING\s+INDEX|TITLE\s+SHEET"
        r"|SCOPE\s+OF\s+WORK"
        r"|FDNY\s+REQUIREMENTS?|ENERGY\s+CODE\s+COMPLIANCE"
        r"|BEFORE\s+COMMENCING\s+WORK)",
        re.IGNORECASE,
    )

    # Title block boilerplate — present on every page of a drawing set.
    # These are NOT classification signals on their own.  They are used
    # only as secondary evidence alongside the text-area heuristic to
    # strengthen a "notes_page" classification that is already indicated
    # by the text density ratio.
    _TITLE_BLOCK_PATTERNS = re.compile(
        r"(NYC\s+DOB\s+NUMBER|PLACE\s+STICKER\s+HERE"
        r"|DRAWING\s+TITLE|PROJECT\s+NO\.?"
        r"|REVISIONS?\s+DATE\s+DESCRIPTION"
        r"|SEAL\s+&\s+SIGNATURE"
        r"|THESE\s+PLANS?\s+ARE\s+THE\s+SOLE\s+PROPERTY"
        r"|WORKING\s+DWG|ARCHITECT\s+OF\s+RECORD"
        r"|REFER\s+TO\s+[A-Z]-\d+\s+SERIES"
        r"|FOR\s+GENERAL\s+NOTES,?\s+SYMBOL"
        r"|SPECIFICATIONS?)",
        re.IGNORECASE,
    )

    # Patterns that strongly indicate this IS a floor plan page.
    # Broadened to handle common drawing-title variants that PDF text
    # extraction may split across blocks (e.g. "ELECTRICAL" in one block,
    # "PLAN" in another).  Also covers "LAYOUT" (used by AVI-ON sets)
    # and MEP drawing-number prefixes.
    FLOOR_PLAN_PATTERNS = re.compile(
        r"(FLOOR\s+PLAN|PLAN\s+VIEW|REFLECTED\s+CEILING|RCP"
        r"|ELECTRICAL\s+(PLAN|LAYOUT)|MECHANICAL\s+(PLAN|LAYOUT)"
        r"|PLUMBING\s+(PLAN|LAYOUT)|LIGHTING\s+(PLAN|LAYOUT)"
        r"|POWER\s+(PLAN|LAYOUT)|LIFE\s+SAFETY\s+(PLAN|LAYOUT)"
        # Common drawing titles without "PLAN" suffix
        r"|\d+\w*\s+FLOOR"               # "29TH FLOOR", "1ST FLOOR", etc.
        r"|[EMP]-\d{3}"                   # MEP drawing numbers: E-229, M-101, P-300
        r"|AVI-ON\s+LAYOUT"              # AVI-ON set naming convention
        # Room label clusters (≥2 present → almost certainly a floor plan)
        r"|CONFERENCE\s+\d{3,4}|OFFICE\s+\d{3,4}|RECEPTION\s+\d{3,4}"
        r"|OPEN\s+AREA\s+\d{3,4}|PANTRY\s+\d{3,4})",
        re.IGNORECASE,
    )

    import re  # make re available at class level for patterns above

    def classify_page(self, page) -> tuple:
        """
        Classify a PyMuPDF page object.

        Classification priority:
        1. FLOOR_PLAN_PATTERNS → "floor_plan" (high confidence, immediate)
        2. NOTES_PATTERNS → "notes_page" (exclusive notes/schedule keywords)
        3. Text-area ratio > threshold AND title block patterns present
           → "notes_page" (secondary evidence, never standalone)
        4. Text-area ratio > elevated threshold (no title block match needed)
           → "notes_page" (very high text density alone is sufficient)
        5. Default → "floor_plan" (safe fallback)

        Args:
            page: fitz.Page object.

        Returns:
            Tuple of (page_type, reason) where page_type is one of:
            "floor_plan" | "notes_page" | "schedule" | "title_sheet" | "unknown"
        """
        import re as _re

        # Extract embedded text (fast, no image processing)
        try:
            text = page.get_text("text")
        except Exception:
            return "unknown", "failed to extract text"

        text_upper = text.upper()

        # Sheet/drawing-index override: must run BEFORE FLOOR_PLAN_PATTERNS.
        # An index page lists other sheets' titles in a table, which can
        # match FLOOR_PLAN_PATTERNS on a referenced title rather than the
        # page's own content (see field comment above).
        index_match = self._INDEX_PAGE_OVERRIDE_PATTERN.search(text_upper)
        if index_match:
            return "notes_page", f"sheet/drawing index page: '{index_match.group()}'"

        # Check explicit floor-plan indicators first (high confidence)
        if self.FLOOR_PLAN_PATTERNS.search(text_upper):
            return "floor_plan", "floor plan keyword found"

        # Check notes/legend/schedule indicators (exclusive keywords only)
        match = self.NOTES_PATTERNS.search(text_upper)
        if match:
            return "notes_page", f"notes/schedule keyword: '{match.group()}'"

        # Manufacturer cut-sheet / product-spec pages: almost no extractable
        # text (spec tables/photos are raster images) AND a specification
        # keyword. Neither signal is safe alone (see field comments above);
        # the combination is empirically clean on this corpus.
        if len(text) < self.SPARSE_TEXT_THRESHOLD_CHARS:
            spec_match = self._SPARSE_PAGE_PATTERNS.search(text_upper)
            if spec_match:
                return "notes_page", (
                    f"sparse page ({len(text)} chars) with cut-sheet keyword: "
                    f"'{spec_match.group()}'"
                )

        # Text-area heuristic: dense text pages are documentation.
        # Title block boilerplate is used as secondary evidence to lower
        # the confidence threshold — pages with high text density AND
        # title block patterns (but no floor plan keywords) are very
        # likely documentation pages.
        try:
            page_area = page.rect.width * page.rect.height
            if page_area > 0:
                blocks = page.get_text("blocks")
                text_area = sum(
                    (b[2] - b[0]) * (b[3] - b[1])
                    for b in blocks
                    if b[6] == 0  # type 0 = text block
                )
                ratio = text_area / page_area

                has_title_block = bool(self._TITLE_BLOCK_PATTERNS.search(text_upper))

                # Lower threshold when title block boilerplate is the ONLY
                # text signal (no floor plan keywords, no notes keywords).
                # This catches pure-notes pages that only have title block
                # text plus dense paragraph content.
                if has_title_block and ratio > self.TEXT_AREA_THRESHOLD:
                    return "notes_page", (
                        f"text-area ratio {ratio:.2f} > {self.TEXT_AREA_THRESHOLD} "
                        f"with title block boilerplate (secondary evidence)"
                    )

                # Very high text density alone is sufficient — even without
                # any keyword match, a page that is >20% text is almost
                # certainly documentation.
                ELEVATED_THRESHOLD = 0.20
                if ratio > ELEVATED_THRESHOLD:
                    return "notes_page", f"text-area ratio {ratio:.2f} > {ELEVATED_THRESHOLD}"
        except Exception:
            pass

        return "floor_plan", "default (no notes indicators found)"

    def classify_image(self, image_path: str | Path) -> tuple:
        """
        Classify an already-extracted PNG by running lightweight OCR-free checks.

        Falls back to "floor_plan" when classification is uncertain — it is
        better to process a notes page (and rely on downstream filtering) than
        to silently skip a real floor plan.

        Args:
            image_path: Path to extracted PNG.

        Returns:
            Tuple of (page_type, reason).
        """
        # Without the original PDF page we cannot use embedded-text extraction.
        # Return floor_plan as the safe default.
        return "floor_plan", "image-only classification not available (PDF page needed)"


import re  # needed for PageTypeClassifier patterns above (module-level re)
