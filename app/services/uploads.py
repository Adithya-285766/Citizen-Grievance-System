"""Secure photo upload handling: extension + MIME + magic bytes + size + decode
check, random file name, stored outside /static (Table 7)."""
import uuid

import cv2
import numpy as np


class UploadError(ValueError):
    pass


SIGNATURES = {b"\xff\xd8\xff": "jpg", b"\x89PNG\r\n\x1a\n": "png"}


def save_image(file_storage, cfg):
    """Validate and save an uploaded photo; returns the stored random file name."""
    name = (file_storage.filename or "").lower()
    ext = name.rsplit(".", 1)[-1] if "." in name else ""
    if ext not in cfg["ALLOWED_IMAGE_EXT"]:
        raise UploadError("Only JPG or PNG photos are accepted.")
    if (file_storage.mimetype or "") not in cfg["ALLOWED_IMAGE_MIME"]:
        raise UploadError("The file type is not an accepted image type.")
    data = file_storage.read(cfg["MAX_IMAGE_BYTES"] + 1)
    if len(data) > cfg["MAX_IMAGE_BYTES"]:
        raise UploadError("The photo is larger than 5 MB.")
    if len(data) == 0:
        raise UploadError("The photo file is empty.")
    kind = next((k for sig, k in SIGNATURES.items() if data.startswith(sig)), None)
    if kind is None:
        raise UploadError("The file content is not a JPG/PNG image.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise UploadError("The photo could not be decoded (corrupted file).")
    fname = f"{uuid.uuid4().hex}.{kind}"
    folder = cfg["UPLOAD_FOLDER"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / fname).write_bytes(data)
    return fname
