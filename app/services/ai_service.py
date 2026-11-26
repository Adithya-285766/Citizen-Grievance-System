"""Loads the trained models ONCE at server start-up and exposes text / image /
multimodal prediction (HLD 19.1).  Any model failure is caught by the caller and
turns into manual review (MODEL_ERROR) - a complaint is never lost."""
import logging
import time

from .fusion import fuse, load_config
from .text_model import TextModel

log = logging.getLogger(__name__)


class AIService:
    def __init__(self, app_config):
        self.cfg = app_config
        self.text = TextModel(app_config["TEXT_MODEL_PATH"])
        self.image = None
        self.image_error = None
        if app_config.get("LOAD_IMAGE_MODEL", True):
            try:
                from .image_model import ImageModel
                self.image = ImageModel(app_config["IMAGE_MODEL_PATH"], app_config["IMAGE_LABELS_PATH"],
                                        app_config["IMAGE_QUALITY_PATH"])
            except Exception as exc:  # app still works text-only
                self.image_error = str(exc)
                log.warning("Image model not loaded (%s); complaints will be classified from text only.", exc)
        self.fusion_cfg = load_config(app_config["FUSION_CONFIG_PATH"])

    @property
    def image_classes(self):
        return list(self.image.labels) if self.image else []

    @property
    def version(self):
        v = self.text.version
        if self.image:
            v += "+" + self.image.version
        return v

    def predict_text(self, text):
        cat, conf, probs = self.text.predict(text)
        return {"category": cat, "confidence": round(conf, 4), "probs": {k: round(v, 4) for k, v in probs.items()}}

    def predict_image(self, path):
        if not self.image:
            raise RuntimeError("image model not available")
        return self.image.predict(path)

    def classify(self, text, image_path=None, in_area=True):
        """Full multimodal classification used by the complaint pipeline."""
        t0 = time.perf_counter()
        t = self.predict_text(text)
        img, image_error = None, False
        if image_path:
            try:
                img = self.predict_image(image_path)
            except Exception as exc:
                log.warning("image inference failed: %s", exc)
                image_error = True
        fr = fuse(t["probs"], img["probs"] if img else None, img["quality"] if img else None,
                  in_area=in_area, cfg=self.fusion_cfg, image_error=image_error)
        return {"text": t, "image": img, "image_error": image_error, "fusion": fr,
                "ms": round((time.perf_counter() - t0) * 1000, 1)}
