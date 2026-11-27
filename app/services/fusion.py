"""M3 multimodal late fusion and review decision (design doc 23.5-23.6, Algorithm 2).

    pF(c) = wT * pT(c) + wI * pI(c),   wT + wI = 1

pI covers only the image classes S; it is zero-padded to the 9 categories.
Fusion happens when the text's top class cT is in S.  If cT is NOT in S but
the text model is confident, the image cannot judge that category, so the text
decides (mode TEXT_ONLY_IMAGE_NA).  If the text model is UNCERTAIN (max pT < tau),
a good photo is always used, with its own tuned weight w_image_uncertain
(v2 change: e.g. "footpath broken" + a clear pothole photo).
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .text_preprocessing import CATEGORIES

TEXT_ONLY = "TEXT_ONLY"
TEXT_ONLY_LOW_QUALITY = "TEXT_ONLY_LOW_QUALITY"
TEXT_ONLY_IMAGE_NA = "TEXT_ONLY_IMAGE_NA"
TEXT_ONLY_IMAGE_ERROR = "TEXT_ONLY_IMAGE_ERROR"
FUSED = "FUSED"

R_OUT_OF_AREA = "OUT_OF_AREA"
R_CONFLICT = "MODALITY_CONFLICT"
R_LOW_CONF = "LOW_CONFIDENCE"
R_OTHER = "OTHER_CATEGORY"
R_MODEL_ERROR = "MODEL_ERROR"
R_MISROUTED = "MISROUTED"
R_IMAGE_DECIDED = "IMAGE_DECIDED"

REVIEW_REASON_TEXT = {
    R_OUT_OF_AREA: "Location is outside the service area",
    R_CONFLICT: "Text and image models confidently disagree",
    R_LOW_CONF: "Fused confidence is below the review threshold",
    R_OTHER: "Classified as 'Other' - no department mapping",
    R_MODEL_ERROR: "AI processing failed - classified by hand",
    R_MISROUTED: "Returned by an officer as wrongly routed",
    R_IMAGE_DECIDED: "Description was unclear - category suggested by the photo",
}

DEFAULT_CONFIG = {"w_text": 0.6, "w_image": 0.4, "tau": 0.60, "tau_m": 0.70, "w_image_uncertain": 0.4}


def load_config(path):
    cfg = dict(DEFAULT_CONFIG)
    if path and Path(path).exists():
        cfg.update(json.loads(Path(path).read_text()))
    s = cfg["w_text"] + cfg["w_image"]
    cfg["w_text"], cfg["w_image"] = cfg["w_text"] / s, cfg["w_image"] / s  # enforce wT + wI = 1
    cfg["w_image_uncertain"] = min(max(float(cfg.get("w_image_uncertain", cfg["w_image"])), 0.0), 1.0)
    return cfg


@dataclass
class FusionResult:
    category: str
    confidence: float
    mode: str
    needs_review: bool
    reason: str | None
    probs: dict = field(default_factory=dict)
    conflict: bool = False

    def to_dict(self):
        return asdict(self)


def fuse(p_text, p_image=None, image_quality=None, in_area=True, cfg=None, image_error=False):
    """Algorithm 2 - LateFusionDecision.

    p_text  : {category: prob} over all 9 categories
    p_image : {category: prob} over the image classes S, or None
    image_quality : "OK" / "LOW" / "INVALID" / None (no photo)
    """
    cfg = cfg or DEFAULT_CONFIG
    wT, wI, tau, tau_m = cfg["w_text"], cfg["w_image"], cfg["tau"], cfg["tau_m"]
    pT = {c: float(p_text.get(c, 0.0)) for c in CATEGORIES}
    cT = max(pT, key=pT.get)
    image_usable = p_image is not None and image_quality == "OK"
    text_uncertain = pT[cT] < tau

    if image_error:
        pF, mode = pT, TEXT_ONLY_IMAGE_ERROR
    elif image_quality is None and p_image is None:
        pF, mode = pT, TEXT_ONLY
    elif not image_usable:
        pF, mode = pT, TEXT_ONLY_LOW_QUALITY
    elif cT not in p_image and not text_uncertain:
        pF, mode = pT, TEXT_ONLY_IMAGE_NA
    else:
        if text_uncertain:
            wI = cfg.get("w_image_uncertain", wI)
            wT = 1 - wI
        pI = {c: float(p_image.get(c, 0.0)) for c in CATEGORIES}  # zero-pad to 9 classes
        pF = {c: wT * pT[c] + wI * pI[c] for c in CATEGORIES}
        mode = FUSED

    cF = max(pF, key=pF.get)
    conf = pF[cF]
    conflict = False
    if image_usable:
        cI = max(p_image, key=p_image.get)
        conflict = cI != cT and pT[cT] >= tau_m and p_image[cI] >= tau_m

    if not in_area:
        reason = R_OUT_OF_AREA
    elif conflict:
        reason = R_CONFLICT
    elif conf < tau:
        reason = R_LOW_CONF
    elif cF == "Other":
        reason = R_OTHER
    elif mode == FUSED and text_uncertain and cF != cT:
        # safeguard: the photo overruled an unsure text model -> a human confirms
        reason = R_IMAGE_DECIDED
    else:
        reason = None
    return FusionResult(category=cF, confidence=round(conf, 4), mode=mode, needs_review=reason is not None,
                        reason=reason, probs={c: round(v, 4) for c, v in pF.items()}, conflict=conflict)
