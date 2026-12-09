import os
import shutil

import cv2
import numpy as np
import pytesseract


def _configure_tesseract_cmd() -> None:
    """Locate Tesseract executable from PATH, env var, or common Windows locations."""
    in_path = shutil.which("tesseract")
    if in_path:
        pytesseract.pytesseract.tesseract_cmd = in_path
        return

    env_candidates = [
        os.environ.get("TESSERACT_CMD"),
        os.environ.get("TESSERACT_PATH"),
    ]
    common_windows_candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ]

    for candidate in env_candidates + common_windows_candidates:
        if candidate and os.path.exists(candidate):
            pytesseract.pytesseract.tesseract_cmd = candidate
            return

    raise RuntimeError(
        "Tesseract is not installed or not configured. "
        "Install Tesseract OCR and ensure tesseract.exe is in PATH, "
        "or set env var TESSERACT_CMD to the full executable path."
    )


def preprocess_image(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Unable to read uploaded image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=25)

    # Improve local contrast to make OCR more stable on screenshots.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrast = clahe.apply(denoised)

    binary = cv2.adaptiveThreshold(
        contrast,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        11,
    )

    return binary


def detect_roi(preprocessed: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(preprocessed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return preprocessed

    h, w = preprocessed.shape
    min_area = (h * w) * 0.05

    best_rect = (0, 0, w, h)
    best_area = 0
    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        area = cw * ch
        if area > min_area and area > best_area:
            best_rect = (x, y, cw, ch)
            best_area = area

    x, y, cw, ch = best_rect
    roi = preprocessed[y : y + ch, x : x + cw]
    return roi if roi.size > 0 else preprocessed


def extract_text(processed_image: np.ndarray) -> str:
    _configure_tesseract_cmd()
    config = "--oem 3 --psm 6"
    text = pytesseract.image_to_string(processed_image, config=config)
    return text.strip()


def run_ocr_pipeline(image_path: str):
    preprocessed = preprocess_image(image_path)
    roi = detect_roi(preprocessed)

    # OCR from multiple views: raw image keeps colored header text,
    # while ROI often gives cleaner body text.
    raw_img = cv2.imread(image_path)
    raw_text = ""
    if raw_img is not None:
        _configure_tesseract_cmd()
        raw_text = pytesseract.image_to_string(raw_img, config="--oem 3 --psm 6").strip()

    full_text = extract_text(preprocessed)
    roi_text = extract_text(roi)

    chunks = [raw_text, full_text, roi_text]
    deduped = []
    for chunk in chunks:
        cleaned = (chunk or "").strip()
        if cleaned and cleaned not in deduped:
            deduped.append(cleaned)

    text = "\n".join(deduped)
    return {"text": text}
