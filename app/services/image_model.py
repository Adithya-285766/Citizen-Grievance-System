"""M2 image branch: validation, quality check, preprocessing and MobileNetV2 inference."""
import json
from pathlib import Path

import numpy as np

from .image_preprocessing import (DEFAULT_THRESHOLDS, QUALITY_INVALID, QUALITY_OK, load_bgr, preprocess,
                                  quality_check)


class ImageModel:
    def __init__(self, model_path, labels_path, quality_path=None):
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf  # imported lazily: heavy

        self.model = tf.keras.models.load_model(str(model_path))
        meta = json.loads(Path(labels_path).read_text())
        self.labels = meta["labels"]          # image classes S
        self.version = meta.get("version", Path(model_path).stem)
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        if quality_path and Path(quality_path).exists():
            q = json.loads(Path(quality_path).read_text())
            self.thresholds.update({k: q[k] for k in ("blur_min", "brightness_min") if k in q})
        self.model.predict(np.zeros((1, 224, 224, 3), np.float32), verbose=0)  # warm-up

    def predict(self, path):
        """-> dict(category, confidence, probs over S, quality, quality_info).
        category/probs are None when the photo is INVALID or LOW quality."""
        bgr = load_bgr(path)
        quality, info = quality_check(bgr, self.thresholds)
        result = {"category": None, "confidence": None, "probs": None, "quality": quality, "quality_info": info}
        if quality != QUALITY_OK:
            return result
        x = preprocess(bgr)[None]
        p = self.model.predict(x, verbose=0)[0]
        probs = {lab: float(v) for lab, v in zip(self.labels, p)}
        cat = max(probs, key=probs.get)
        result.update(category=cat, confidence=probs[cat], probs=probs)
        return result

    def predict_array_batch(self, bgr_list):
        """Batch prediction for evaluation scripts (no quality gate)."""
        x = np.stack([preprocess(b) for b in bgr_list])
        return self.model.predict(x, batch_size=32, verbose=0)


__all__ = ["ImageModel", "QUALITY_INVALID", "QUALITY_OK"]
