"""Multi-page document ingestion, OpenCV preprocessing, and dual-engine OCR."""

from __future__ import annotations

import base64
import importlib.util
import logging
import re
import shutil
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import fitz  # PyMuPDF
import numpy as np

from sage.config import settings
from sage.schemas import OCRResult

logger = logging.getLogger(__name__)

_EASYOCR_READER = None


def easyocr_available() -> bool:
    """Return True if easyocr and torch are installed."""
    return importlib.util.find_spec("easyocr") is not None and importlib.util.find_spec("torch") is not None


def _get_device_gpu() -> bool:
    """Return True if CUDA or Apple MPS acceleration is available for EasyOCR."""
    try:
        import torch

        if torch.cuda.is_available():
            return True
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return True
    except Exception:
        pass
    return False


def get_easyocr_reader():
    """Lazy-load and cache the EasyOCR reader singleton."""
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        import easyocr

        settings.ensure_dirs()
        _EASYOCR_READER = easyocr.Reader(
            ["en"],
            gpu=_get_device_gpu(),
            model_storage_directory=str(settings.sage_models_dir),
            verbose=False,
        )
    return _EASYOCR_READER


def tesseract_available() -> bool:
    """Check whether the tesseract system binary and pytesseract are installed."""
    return shutil.which("tesseract") is not None and importlib.util.find_spec("pytesseract") is not None


def _groq_vision_ocr(image_path: str | Path) -> str:
    """Fallback multimodal Vision-LLM OCR via Groq when GROQ_API_KEY is configured."""
    if not settings.groq_api_key:
        return ""
    try:
        from groq import Groq

        img_bytes = Path(image_path).read_bytes()
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        ext = Path(image_path).suffix.lower().lstrip(".") or "png"
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
        client = Groq(api_key=settings.groq_api_key, timeout=settings.sage_llm_timeout)
        resp = client.chat.completions.create(
            model=settings.sage_vision_model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Transcribe all printed and handwritten text from this exam page verbatim. Preserve question numbers (Q1, Ans 1, etc.). Return ONLY the transcribed text.",
                        },
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }
            ],
            temperature=0.0,
            max_tokens=2048,
        )
        return _clean_ocr_text(resp.choices[0].message.content or "")
    except Exception as exc:
        logger.warning("Groq Vision OCR failed on %s: %s", image_path, exc)
        return ""


def _clean_ocr_text(text: str) -> str:
    """Normalize whitespace and strip non-printable artifacts from OCR output."""
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _text_quality_score(text: str, conf: float = 0.7) -> float:
    """Score OCR text quality combining length, alphanumeric density, and confidence."""
    words = text.split()
    if not words:
        return 0.0
    alpha_words = sum(1 for w in words if re.search(r"[A-Za-z0-9]{2,}", w))
    alpha_ratio = alpha_words / max(len(words), 1)
    return len(words) * (0.5 + 0.5 * alpha_ratio) * (0.6 + 0.4 * max(conf, 0.3))


def preprocess_image(
    image_path: str | Path,
    save_processed_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, Optional[Path]]:
    """Preprocess an image for OCR: grayscale -> denoise -> Otsu threshold -> deskew -> sharpen."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    coords = np.column_stack(np.where(binary < 128))
    if len(coords) > 100:
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = 90 + angle
        if 0.5 < abs(angle) < 25.0:
            h, w = binary.shape
            center = (w // 2, h // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            binary = cv2.warpAffine(
                binary,
                matrix,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )

    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    processed = cv2.filter2D(binary, -1, kernel)

    out_path: Optional[Path] = None
    if save_processed_dir is not None:
        save_processed_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_processed_dir / f"proc_{uuid.uuid4().hex[:10]}.png"
        cv2.imwrite(str(out_path), processed)

    return processed, out_path


def render_pdf_to_images(pdf_path: str | Path, output_dir: Path, dpi: int = 200) -> Tuple[List[Path], str]:
    """Render each PDF page to PNG and also extract embedded native PDF text if present."""
    output_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    image_paths: List[Path] = []
    native_text_chunks: List[str] = []

    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    for idx, page in enumerate(doc):
        page_text = page.get_text("text").strip()
        if page_text:
            native_text_chunks.append(page_text)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img_out = output_dir / f"{Path(pdf_path).stem}_page_{idx + 1}.png"
        pix.save(str(img_out))
        image_paths.append(img_out)

    doc.close()
    return image_paths, "\n\n".join(native_text_chunks).strip()


def extract_text_from_image(
    image_path: str | Path,
    engine: str = "auto",
    save_processed_dir: Optional[Path] = None,
) -> OCRResult:
    """Run OpenCV preprocessing and extract text from an image using Tesseract and/or EasyOCR."""
    processed, proc_path = preprocess_image(image_path, save_processed_dir=save_processed_dir)

    tess_text = ""
    easy_text = ""
    easy_conf = 0.0

    if engine in ("tesseract", "auto") and tesseract_available():
        try:
            import pytesseract

            raw_tess = pytesseract.image_to_string(processed, config="--psm 6 --oem 3")
            tess_text = _clean_ocr_text(raw_tess)
        except Exception as exc:
            logger.warning("Tesseract failed on %s: %s", image_path, exc)

    if engine in ("easyocr", "auto") and easyocr_available():
        try:
            reader = get_easyocr_reader()
            results = reader.readtext(str(image_path))
            if results:
                kept = [(t, c) for (_, t, c) in results if c > 0.25]
                if not kept:
                    kept = [(t, c) for (_, t, c) in results]
                easy_text = _clean_ocr_text(" ".join(t for (t, _) in kept))
                easy_conf = float(sum(c for (_, c) in kept) / max(len(kept), 1))
        except Exception as exc:
            logger.warning("EasyOCR failed on %s: %s", image_path, exc)

    vision_text = ""
    if (engine == "vision") or (engine == "auto" and not easy_text and settings.groq_api_key):
        vision_text = _groq_vision_ocr(image_path)

    if engine == "tesseract":
        final_text, engine_used = tess_text, "tesseract"
    elif engine == "easyocr":
        final_text, engine_used = easy_text, "easyocr"
    elif engine == "vision":
        final_text, engine_used = vision_text, "groq_vision"
    else:
        candidates = []
        if tess_text:
            candidates.append((_text_quality_score(tess_text, conf=0.72), tess_text, "tesseract"))
        if easy_text:
            candidates.append((_text_quality_score(easy_text, conf=easy_conf or 0.65), easy_text, "easyocr"))
        if vision_text:
            candidates.append((_text_quality_score(vision_text, conf=0.85), vision_text, "groq_vision"))
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            _, final_text, engine_used = candidates[0]
        else:
            final_text, engine_used = "", "none"

    conf_out = easy_conf if engine_used == "easyocr" else (0.85 if engine_used == "groq_vision" else (0.72 if final_text else 0.0))
    return OCRResult(
        text=final_text,
        engine_used=engine_used,
        tess_text=tess_text,
        easy_text=easy_text,
        confidence=round(conf_out, 3),
        page_count=1,
        processed_image_paths=[str(proc_path)] if proc_path else [],
    )


def extract_text_from_documents(
    file_paths: List[str | Path],
    engine: str = "auto",
    save_processed_dir: Optional[Path] = None,
) -> OCRResult:
    """Ingest one or more images, PDFs, or text files and merge OCR output across pages."""
    settings.ensure_dirs()
    proc_dir = save_processed_dir or (settings.sage_data_dir / "processed")
    page_texts: List[str] = []
    tess_texts: List[str] = []
    easy_texts: List[str] = []
    confidences: List[float] = []
    processed_paths: List[str] = []
    engines_used: List[str] = []
    total_pages = 0

    for fp in file_paths:
        path = Path(fp)
        suffix = path.suffix.lower()

        if suffix in (".txt", ".md"):
            content = _clean_ocr_text(path.read_text(encoding="utf-8", errors="ignore"))
            page_texts.append(content)
            engines_used.append("plain_text")
            confidences.append(1.0)
            total_pages += 1
            continue

        if suffix == ".pdf":
            rendered_imgs, native_text = render_pdf_to_images(path, proc_dir)
            total_pages += max(len(rendered_imgs), 1)
            # If PDF already has substantial selectable text, prefer native text while preserving preview images
            if len(native_text.split()) >= 15:
                page_texts.append(_clean_ocr_text(native_text))
                engines_used.append("pdf_native")
                confidences.append(0.98)
                for img_p in rendered_imgs:
                    _, proc_p = preprocess_image(img_p, save_processed_dir=proc_dir)
                    if proc_p:
                        processed_paths.append(str(proc_p))
                continue

            for img_p in rendered_imgs:
                res = extract_text_from_image(img_p, engine=engine, save_processed_dir=proc_dir)
                page_texts.append(res.text)
                tess_texts.append(res.tess_text)
                easy_texts.append(res.easy_text)
                confidences.append(res.confidence)
                engines_used.append(res.engine_used)
                processed_paths.extend(res.processed_image_paths)
            continue

        # Standard image file
        total_pages += 1
        res = extract_text_from_image(path, engine=engine, save_processed_dir=proc_dir)
        page_texts.append(res.text)
        tess_texts.append(res.tess_text)
        easy_texts.append(res.easy_text)
        confidences.append(res.confidence)
        engines_used.append(res.engine_used)
        processed_paths.extend(res.processed_image_paths)

    avg_conf = round(sum(confidences) / max(len(confidences), 1), 3)
    primary_engine = engines_used[0] if len(set(engines_used)) == 1 else "+".join(dict.fromkeys(engines_used))

    return OCRResult(
        text="\n\n".join(t for t in page_texts if t).strip(),
        engine_used=primary_engine or engine,
        tess_text="\n\n".join(t for t in tess_texts if t).strip(),
        easy_text="\n\n".join(t for t in easy_texts if t).strip(),
        confidence=avg_conf,
        page_count=total_pages,
        processed_image_paths=processed_paths,
    )
