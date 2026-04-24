"""
LexiScan Auto - Week 1: Robust OCR Pipeline
--------------------------------------------
Converts scanned/image-based PDF contracts into
clean, processable text ready for NLP.

Pipeline:
  PDF file → pdf2image → PIL Images → Tesseract OCR → Clean Text

Handles:
  - Native text PDFs (via PyMuPDF/fitz for speed)
  - Scanned/image-based PDFs (via Tesseract OCR)
  - Noisy, low-quality scans (preprocessing with OpenCV)
"""

import re
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from PIL import Image

# pdf2image converts PDF pages → PIL images for Tesseract
try:
    from pdf2image import convert_from_path
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False
    print("[OCR] Warning: pdf2image not installed. Install with: pip install pdf2image")

# PyMuPDF: fast native text extraction (no OCR needed for text-layer PDFs)
try:
    import fitz  # PyMuPDF
    FITZ_AVAILABLE = True
except ImportError:
    FITZ_AVAILABLE = False
    print("[OCR] Warning: PyMuPDF not installed. Install with: pip install pymupdf")

# Tesseract OCR
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("[OCR] Warning: pytesseract not installed. Install with: pip install pytesseract")


# ── Data Classes ───────────────────────────────────────────────────────────────

@dataclass
class PageOCRResult:
    """Result of OCR processing for a single PDF page."""
    page_number: int
    raw_text: str
    cleaned_text: str
    confidence: float          # Tesseract confidence score (0-100)
    extraction_method: str     # "native" or "ocr"
    word_count: int = field(init=False)

    def __post_init__(self):
        self.word_count = len(self.cleaned_text.split())


@dataclass
class DocumentOCRResult:
    """Aggregated OCR result for a full PDF document."""
    file_path: str
    pages: list[PageOCRResult]
    full_text: str = field(init=False)
    total_pages: int = field(init=False)
    avg_confidence: float = field(init=False)

    def __post_init__(self):
        self.full_text = "\n\n".join(p.cleaned_text for p in self.pages)
        self.total_pages = len(self.pages)
        ocr_pages = [p for p in self.pages if p.extraction_method == "ocr"]
        self.avg_confidence = (
            sum(p.confidence for p in ocr_pages) / len(ocr_pages)
            if ocr_pages else 100.0
        )


# ── Image Preprocessor ────────────────────────────────────────────────────────

class ImagePreprocessor:
    """
    Applies OpenCV preprocessing to improve Tesseract accuracy
    on low-quality, noisy scanned documents.

    Techniques:
      1. Grayscale conversion
      2. Deskewing (rotation correction)
      3. Adaptive thresholding (handles uneven lighting)
      4. Noise removal (median blur)
      5. Morphological cleanup
    """

    def preprocess(self, pil_image: Image.Image) -> Image.Image:
        """Full preprocessing pipeline. Returns a cleaned PIL image."""
        img = np.array(pil_image)

        # 1. Convert to grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img

        # 2. Deskew
        gray = self._deskew(gray)

        # 3. Noise removal
        gray = cv2.medianBlur(gray, 3)

        # 4. Adaptive thresholding — handles shadows and uneven illumination
        thresh = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=10
        )

        # 5. Morphological closing — fills small gaps in characters
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        return Image.fromarray(cleaned)

    def _deskew(self, gray: np.ndarray) -> np.ndarray:
        """Detect and correct document skew using Hough line transform."""
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=100)

        if lines is None or len(lines) < 5:
            return gray  # Not enough lines to determine skew

        angles = []
        for line in lines[:20]:
            rho, theta = line[0]
            angle = (theta * 180 / np.pi) - 90
            if abs(angle) < 10:  # Only consider near-horizontal lines
                angles.append(angle)

        if not angles:
            return gray

        median_angle = float(np.median(angles))
        if abs(median_angle) < 0.5:
            return gray  # Skew too small to correct

        h, w = gray.shape
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        return cv2.warpAffine(
            gray, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE
        )


# ── Text Cleaner ──────────────────────────────────────────────────────────────

class TextCleaner:
    """
    Post-processes raw OCR text to fix common Tesseract artifacts:
    - Ligature corrections (ﬁ → fi)
    - Hyphenation at line breaks
    - Excessive whitespace and blank lines
    - Common OCR character confusions (0/O, l/1 in context)
    """

    LIGATURE_MAP = {
        "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff",
        "ﬃ": "ffi", "ﬄ": "ffl", "\u00a0": " ",
    }

    def clean(self, raw_text: str) -> str:
        text = raw_text

        # Fix ligatures
        for lig, rep in self.LIGATURE_MAP.items():
            text = text.replace(lig, rep)

        # Fix hyphenated line breaks (e.g., "agree-\nment" → "agreement")
        text = re.sub(r"-\n(\w)", r"\1", text)

        # Normalize multiple spaces
        text = re.sub(r"[ \t]+", " ", text)

        # Normalize multiple newlines (max 2)
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Strip leading/trailing whitespace per line
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines)

        return text.strip()


# ── Core OCR Engine ───────────────────────────────────────────────────────────

class OCRPipeline:
    """
    Main OCR orchestrator. Decides per-page whether to use:
      - Fast native text extraction (if PDF has a text layer)
      - Full Tesseract OCR (if page is a scanned image)

    Week 1 deliverable: processes a PDF → returns DocumentOCRResult.
    """

    TESSERACT_CONFIG = "--oem 3 --psm 6"  # LSTM engine, uniform block of text
    MIN_NATIVE_TEXT_LENGTH = 50           # Chars threshold to trust native extraction

    def __init__(self, dpi: int = 300, lang: str = "eng"):
        self.dpi = dpi
        self.lang = lang
        self.preprocessor = ImagePreprocessor()
        self.cleaner = TextCleaner()

    def process_pdf(self, pdf_path: str) -> DocumentOCRResult:
        """
        Full pipeline entry point.
        Accepts a path to any PDF and returns structured text.
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        print(f"[OCR] Processing: {pdf_path.name}")
        pages = []

        # --- Attempt native extraction first (fast path) ---
        if FITZ_AVAILABLE:
            native_pages = self._extract_native_text(str(pdf_path))
        else:
            native_pages = {}

        import os
        # --- Convert PDF pages to images for OCR fallback ---
        if PDF2IMAGE_AVAILABLE:
            poppler_path = os.environ.get("POPPLER_PATH", r"D:\Release-25.12.0-0\poppler-25.12.0\Library\bin")
            images = convert_from_path(
                str(pdf_path), 
                dpi=self.dpi, 
                poppler_path=poppler_path if os.path.exists(poppler_path) else None
            )
        else:
            images = []
            print("[OCR] pdf2image unavailable — only native extraction possible.")

        total = max(len(native_pages), len(images))

        for i in range(total):
            page_num = i + 1
            native_text = native_pages.get(i, "")

            if len(native_text.strip()) >= self.MIN_NATIVE_TEXT_LENGTH:
                # Use native text — much faster, higher quality
                cleaned = self.cleaner.clean(native_text)
                result = PageOCRResult(
                    page_number=page_num,
                    raw_text=native_text,
                    cleaned_text=cleaned,
                    confidence=100.0,
                    extraction_method="native"
                )
            elif i < len(images) and TESSERACT_AVAILABLE:
                # Fall back to Tesseract OCR on the page image
                result = self._ocr_page(images[i], page_num)
            else:
                print(f"[OCR] Page {page_num}: no text extracted (no image or Tesseract unavailable)")
                continue

            pages.append(result)
            print(f"[OCR] Page {page_num}: {result.word_count} words "
                  f"via {result.extraction_method} "
                  f"(conf: {result.confidence:.1f}%)")

        doc_result = DocumentOCRResult(file_path=str(pdf_path), pages=pages)
        print(f"[OCR] Complete: {doc_result.total_pages} pages, "
              f"avg confidence: {doc_result.avg_confidence:.1f}%")
        return doc_result

    def _extract_native_text(self, pdf_path: str) -> dict[int, str]:
        """Extract text directly from the PDF's text layer using PyMuPDF."""
        native = {}
        doc = fitz.open(pdf_path)
        for i, page in enumerate(doc):
            native[i] = page.get_text("text")
        doc.close()
        return native

    def _ocr_page(self, image: Image.Image, page_num: int) -> PageOCRResult:
        """Run Tesseract OCR on a single page image with preprocessing."""
        # Preprocess for better accuracy
        cleaned_image = self.preprocessor.preprocess(image)

        # Get raw text
        raw_text = pytesseract.image_to_string(
            cleaned_image, lang=self.lang, config=self.TESSERACT_CONFIG
        )

        # Get confidence score
        data = pytesseract.image_to_data(
            cleaned_image, lang=self.lang,
            config=self.TESSERACT_CONFIG,
            output_type=pytesseract.Output.DICT
        )
        confidences = [int(c) for c in data["conf"] if str(c) != "-1"]
        avg_conf = float(np.mean(confidences)) if confidences else 0.0

        cleaned_text = self.cleaner.clean(raw_text)
        return PageOCRResult(
            page_number=page_num,
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            confidence=avg_conf,
            extraction_method="ocr"
        )


# ── Batch Processor ───────────────────────────────────────────────────────────

def batch_process_pdfs(input_dir: str, output_dir: str) -> list[DocumentOCRResult]:
    """
    Process all PDFs in a directory.
    Saves each document's text as a .txt file in output_dir.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    pipeline = OCRPipeline(dpi=300)
    results = []

    pdf_files = list(input_path.glob("*.pdf"))
    print(f"[Batch] Found {len(pdf_files)} PDF(s) to process.")

    for pdf_file in pdf_files:
        try:
            doc_result = pipeline.process_pdf(str(pdf_file))
            results.append(doc_result)

            # Save extracted text
            out_file = output_path / (pdf_file.stem + ".txt")
            out_file.write_text(doc_result.full_text, encoding="utf-8")
            print(f"[Batch] Saved → {out_file.name}")

        except Exception as e:
            print(f"[Batch] ERROR processing {pdf_file.name}: {e}")

    return results


if __name__ == "__main__":
    batch_process_pdfs(
        input_dir="data/raw_pdfs",
        output_dir="data/processed_text"
    )
