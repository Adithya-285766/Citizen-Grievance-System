"""Image decoding, quality check and preprocessing (design doc Section 23.4).

Shared by training (training/train_image_model.py) and inference (image_model.py)
so the CNN sees identically processed pixels in both.
"""
import cv2
import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = 224
QUALITY_OK, QUALITY_LOW, QUALITY_INVALID = "OK", "LOW", "INVALID"

# defaults; overwritten by models/image_model/quality.json (set from validation photos)
DEFAULT_THRESHOLDS = {"blur_min": 15.0, "brightness_min": 35.0}


def load_bgr(path):
    """Decode with Pillow (applies EXIF rotation from phone cameras) -> BGR uint8.
    Returns None when the file is not a decodable image."""
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            rgb = np.asarray(im)
    except Exception:
        img = cv2.imread(str(path))  # second chance with OpenCV
        return img
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def quality_metrics(bgr):
    small = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 2].mean())
    return {"blur_var": round(blur, 2), "brightness": round(brightness, 2)}


def quality_check(bgr, thresholds=None):
    """OK / LOW / INVALID + measured values.  LOW photos are kept as evidence but
    not used for classification."""
    th = thresholds or DEFAULT_THRESHOLDS
    if bgr is None or bgr.ndim != 3 or min(bgr.shape[:2]) < 64:
        return QUALITY_INVALID, {}
    m = quality_metrics(bgr)
    reasons = []
    if m["blur_var"] < th["blur_min"]:
        reasons.append("too blurred")
    if m["brightness"] < th["brightness_min"]:
        reasons.append("too dark")
    m["reasons"] = reasons
    return (QUALITY_LOW if reasons else QUALITY_OK), m


def preprocess(bgr):
    """BGR -> RGB, resize 224x224 (area), 3x3 median filter (noise reduction).
    Returns float32 RGB in [0, 255]; the model itself rescales to [-1, 1]
    (MobileNetV2 preprocess_input is built into the saved model)."""
    img = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.medianBlur(img, 3)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32)
