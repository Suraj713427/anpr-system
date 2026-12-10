import re
import cv2
import numpy as np
import easyocr
from ultralytics import YOLO

# Initialize EasyOCR once
reader = easyocr.Reader(["en"], gpu=False)

ALPHANUMERIC_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
INDIAN_PLATE_REGEX = re.compile(r"[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}")

# Common OCR confusion maps
DICT_CHAR_TO_INT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "E": "3", "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}
DICT_INT_TO_CHAR = {"0": "O", "1": "I", "2": "Z", "3": "E", "4": "A", "5": "S", "6": "G", "8": "B"}


def detect_plate_yolo(image: np.ndarray, model_path: str):
    """Detect license plate bounding box using a trained YOLOv8 model."""
    model = YOLO(model_path)
    results = model(image, verbose=False)[0]
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        if conf > 0.35:
            return (x1, y1, x2 - x1, y2 - y1)
    return None


def detect_plate_opencv(image: np.ndarray):
    """Fallback plate detector using edge detection and rectangular contour filtering."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    filtered = cv2.bilateralFilter(gray, 11, 17, 17)
    edged = cv2.Canny(filtered, 30, 200)

    contours, _ = cv2.findContours(edged, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:20]

    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.018 * peri, True)
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = w / float(h)
            if 2.0 <= aspect_ratio <= 5.5 and w > 55 and h > 15:
                return (x, y, w, h)
    return None


def enhance_and_segment_plate(plate_img: np.ndarray):
    """Upscale, sharpen, enhance contrast, and segment characters."""
    # Trim 4% border to remove black frame edges that confuse OCR
    h, w = plate_img.shape[:2]
    pad_y, pad_x = max(1, int(h * 0.04)), max(1, int(w * 0.04))
    if h > 2 * pad_y + 10 and w > 2 * pad_x + 20:
        plate_img = plate_img[pad_y : h - pad_y, pad_x : w - pad_x]

    # Upscale small plates to at least 120px height for crisp OCR
    target_h = 120
    scale = max(2.0, target_h / max(plate_img.shape[0], 1))
    plate_resized = cv2.resize(plate_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(plate_resized, cv2.COLOR_BGR2GRAY)

    # Mild sharpening (unsharp mask) to counter blur on small traffic crops
    blur = cv2.GaussianBlur(gray, (0, 0), 2.0)
    sharpened = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)

    # CLAHE local contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(sharpened)

    # Otsu binarization + light morphological cleanup
    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    segmented = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    return sharpened, enhanced, segmented


def clean_indian_plate(raw_text: str) -> str:
    """Clean OCR output and apply Indian plate format correction (e.g., DL3CCA1750)."""
    cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    if cleaned.startswith("IND") and len(cleaned) > 7:
        cleaned = cleaned[3:]

    # Direct regex match first
    match = INDIAN_PLATE_REGEX.search(cleaned)
    if match:
        return match.group(0)

    # Position-based correction for 9 or 10 character Indian plates
    if len(cleaned) in (9, 10):
        chars = list(cleaned)
        # First 2 characters: State code (always letters)
        for i in (0, 1):
            chars[i] = DICT_INT_TO_CHAR.get(chars[i], chars[i])
        # Last 4 characters: Registration number (always digits)
        for i in range(len(chars) - 4, len(chars)):
            chars[i] = DICT_CHAR_TO_INT.get(chars[i], chars[i])
        # 3rd character (RTO district code): always a digit
        chars[2] = DICT_CHAR_TO_INT.get(chars[2], chars[2])
        corrected = "".join(chars)
        match = INDIAN_PLATE_REGEX.search(corrected)
        if match:
            return match.group(0)
        return corrected

    return cleaned


def run_best_ocr(candidates: list[np.ndarray]):
    """Run EasyOCR across multiple preprocessed views and pick the strongest result."""
    best = ("", "", 0.0, False)  # (raw_text, plate_number, confidence, is_valid_pattern)

    for img in candidates:
        results = reader.readtext(
            img,
            allowlist=ALPHANUMERIC_ALLOWLIST,
            paragraph=False,
        )
        if not results:
            continue

        raw_text = "".join([res[1] for res in results])
        conf = float(np.mean([res[2] for res in results]))
        plate_num = clean_indian_plate(raw_text)
        is_valid = bool(INDIAN_PLATE_REGEX.fullmatch(plate_num))

        # Prefer valid Indian plate pattern first, then higher OCR confidence
        if (is_valid and not best[3]) or (is_valid == best[3] and conf > best[2]):
            best = (raw_text, plate_num, conf, is_valid)

    return best[0], best[1], best[2]


def run_anpr(image: np.ndarray, yolo_weights: str | None = None):
    """Full ANPR pipeline returning annotated image, intermediate stages, and extracted text."""
    bbox = detect_plate_yolo(image, yolo_weights) if yolo_weights else None
    if bbox is None:
        bbox = detect_plate_opencv(image)

    annotated = image.copy()

    if bbox is not None:
        x, y, w, h = bbox
        plate_crop = image[y : y + h, x : x + w]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 3)
    else:
        plate_crop = image.copy()

    sharpened, enhanced, segmented = enhance_and_segment_plate(plate_crop)

    # Test all 3 views and pick the highest-confidence valid reading
    raw_text, plate_number, confidence = run_best_ocr([sharpened, enhanced, segmented])

    if bbox is not None and plate_number:
        x, y, w, h = bbox
        cv2.putText(
            annotated,
            plate_number,
            (x, max(y - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )

    return {
        "annotated": annotated,
        "plate_crop": plate_crop,
        "enhanced": enhanced,
        "segmented": segmented,
        "raw_text": raw_text,
        "plate_number": plate_number,
        "confidence": round(confidence * 100, 2),
    }