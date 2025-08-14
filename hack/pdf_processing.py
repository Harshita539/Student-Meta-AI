from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import io
import os
import re

import fitz  # PyMuPDF
from PIL import Image  # type: ignore
import pytesseract  # type: ignore


@dataclass
class Chunk:
    """A single passage derived from a PDF page.

    Attributes:
        id: Numeric id aligned with its position in the FAISS index
        source_file: Original PDF file name
        page_number: 1-based page number
        chunk_index: 0-based index of the chunk within the page
        text: The chunk text content
    """

    id: int
    source_file: str
    page_number: int
    chunk_index: int
    text: str


def extract_pages_from_pdfs(pdf_inputs: List[Tuple[str, bytes]]) -> List[Dict[str, Any]]:
    """Extract plain text per page from uploaded PDFs.

    Args:
        pdf_inputs: List of tuples of (filename, raw_bytes)

    Returns:
        A list of dicts with keys: source_file, page_number, text
    """

    pages: List[Dict[str, Any]] = []
    for filename, raw_bytes in pdf_inputs:
        if not raw_bytes:
            continue
        try:
            with fitz.open(stream=io.BytesIO(raw_bytes), filetype="pdf") as doc:
                for page_index in range(len(doc)):
                    page = doc.load_page(page_index)
                    text = _extract_text_with_fallbacks(page)
                    cleaned = _clean_text(text)
                    pages.append(
                        {
                            "source_file": filename,
                            "page_number": page_index + 1,
                            "text": cleaned,
                        }
                    )
        except Exception as exc:  # pylint: disable=broad-except
            raise RuntimeError(f"Failed to read PDF '{filename}': {exc}") from exc

    if not pages:
        raise ValueError("No text could be extracted from the provided PDFs.")
    return pages


def chunk_pages_into_passages(
    pages: List[Dict[str, Any]],
    chunk_size_tokens: int = 500,
    overlap_tokens: int = 50,
) -> List[Chunk]:
    """Split each page's text into overlapping passages.

    Token count is approximated using words (1 token ≈ 0.75 words).

    Args:
        pages: Output of extract_pages_from_pdfs
        chunk_size_tokens: Target chunk size in tokens
        overlap_tokens: Overlap size between consecutive chunks

    Returns:
        List of Chunk objects with id initially set to -1 (to be filled when indexing)
    """

    approx_words_per_token = 0.75
    chunk_words = max(10, int(chunk_size_tokens * approx_words_per_token))
    overlap_words = max(0, int(overlap_tokens * approx_words_per_token))

    chunks: List[Chunk] = []
    for page in pages:
        words = _split_into_words(page["text"]) if page["text"] else []
        if not words:
            continue
        start = 0
        chunk_idx = 0
        while start < len(words):
            end = min(len(words), start + chunk_words)
            text = " ".join(words[start:end]).strip()
            if text:
                chunks.append(
                    Chunk(
                        id=-1,
                        source_file=page["source_file"],
                        page_number=page["page_number"],
                        chunk_index=chunk_idx,
                        text=text,
                    )
                )
            if end == len(words):
                break
            start = end - overlap_words if overlap_words > 0 else end
            chunk_idx += 1

    if not chunks:
        raise ValueError("No chunks were generated from the provided PDFs.")
    return chunks


def _clean_text(text: str) -> str:
    """Basic cleanup of extracted text."""
    # Replace multiple spaces/newlines with single spaces; trim
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _split_into_words(text: str) -> List[str]:
    """Split text into word tokens while preserving alphanumerics and punctuation boundaries."""
    # A simple splitter that treats whitespace as separators
    return text.split()


def _extract_text_with_fallbacks(page: fitz.Page) -> str:
    """Extract text from a PDF page using multiple strategies, with OCR fallback."""
    # 1) Standard text extraction
    try:
        text = page.get_text("text") or ""
        if text and text.strip():
            return text
    except Exception:
        pass

    # 2) Blocks-based extraction
    try:
        blocks = page.get_text("blocks") or []
        pieces: List[str] = []
        for block in blocks:
            if isinstance(block, (list, tuple)) and len(block) >= 6:
                blk_text = block[4]
                if isinstance(blk_text, str) and blk_text.strip():
                    pieces.append(blk_text)
        if pieces:
            return "\n".join(pieces)
    except Exception:
        pass

    # 3) OCR fallback for scanned/image-only pages
    try:
        # Allow configuring Tesseract path via environment
        tesseract_cmd = os.getenv("TESSERACT_CMD") or os.getenv("TESSERACT_PATH")
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        pix = page.get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_bytes))
        ocr_text = pytesseract.image_to_string(img, lang="eng")
        if ocr_text and ocr_text.strip():
            return ocr_text
    except Exception:
        # If Tesseract is not installed or OCR fails, silently continue
        pass

    return ""


