"""6-9: multimodal fusion, missing/low-quality image fallback, low-confidence and
conflict review, Other, out-of-area (pure unit tests of Algorithm 2)."""
import pytest

from app.services import fusion as F
from app.services.text_preprocessing import CATEGORIES

CFG = {"w_text": 0.6, "w_image": 0.4, "tau": 0.6, "tau_m": 0.7}


NAMES = {"Road_Pothole": "Road/Pothole", "Water_Leakage": "Water Leakage/Supply"}


def dist(**kw):
    """Probability vector over the 9 categories; the remainder goes to Other."""
    d = {c: 0.0 for c in CATEGORIES}
    for k, v in kw.items():
        d[NAMES.get(k, k.replace("_", " "))] = v
    d["Other"] += 1 - sum(kw.values())
    return d


def test_text_only_when_no_image():
    pT = dist(Garbage=0.9)
    r = F.fuse(pT, None, None, True, CFG)
    assert r.mode == F.TEXT_ONLY and r.category == "Garbage" and not r.needs_review
    assert r.probs["Garbage"] == pytest.approx(0.9, abs=1e-4)


def test_low_quality_image_falls_back_to_text():
    pT = dist(Garbage=0.9)
    r = F.fuse(pT, None, "LOW", True, CFG)
    assert r.mode == F.TEXT_ONLY_LOW_QUALITY and r.category == "Garbage"


def test_image_model_error_falls_back_to_text():
    r = F.fuse(dist(Garbage=0.9), None, None, True, CFG, image_error=True)
    assert r.mode == F.TEXT_ONLY_IMAGE_ERROR and r.category == "Garbage"


def test_unsupported_category_is_not_forced_into_fusion():
    pT = dist(Streetlight=0.8)
    pI = {"Garbage": 0.5, "Road/Pothole": 0.3, "Traffic Signal": 0.2}   # image model does not know Streetlight
    r = F.fuse(pT, pI, "OK", True, CFG)
    assert r.mode == F.TEXT_ONLY_IMAGE_NA
    assert r.category == "Streetlight" and r.confidence == pytest.approx(0.8, abs=1e-4)  # not diluted to 0.48


def test_weighted_late_fusion_math_matches_design_example():
    # design doc worked example: text Drainage .55, image Drainage .80 -> 0.65
    pT = dist(Drainage=0.55, Water_Leakage=0.0)
    pT["Water Leakage/Supply"], pT["Other"] = 0.30, 0.15
    pI = {"Drainage": 0.80, "Garbage": 0.15, "Road/Pothole": 0.05}
    r = F.fuse(pT, pI, "OK", True, CFG)
    assert r.mode == F.FUSED and r.category == "Drainage"
    assert r.confidence == pytest.approx(0.65, abs=1e-4)
    assert sum(r.probs.values()) == pytest.approx(1.0, abs=1e-3)
    assert not r.needs_review


def test_fusion_can_rescue_low_text_confidence():
    pT = dist(Garbage=0.50, Road_Pothole=0.30)
    assert F.fuse(pT, None, None, True, CFG).reason == F.R_LOW_CONF
    pI = {"Garbage": 0.95, "Road/Pothole": 0.03, "Traffic Signal": 0.02}
    r = F.fuse(pT, pI, "OK", True, CFG)
    assert r.mode == F.FUSED and r.category == "Garbage" and not r.needs_review   # 0.6*.5+0.4*.95 = .68


def test_low_confidence_goes_to_review():
    r = F.fuse(dist(Garbage=0.45, Drainage=0.35), None, None, True, CFG)
    assert r.needs_review and r.reason == F.R_LOW_CONF


def test_conflicting_predictions_go_to_review():
    pT = dist(Garbage=0.85)
    pI = {"Road/Pothole": 0.90, "Garbage": 0.05, "Traffic Signal": 0.05}
    r = F.fuse(pT, pI, "OK", True, CFG)
    assert r.conflict and r.needs_review and r.reason == F.R_CONFLICT


def test_other_category_goes_to_review():
    pT = {c: 0.0 for c in CATEGORIES}
    pT["Other"] = 0.95
    pT["Garbage"] = 0.05
    r = F.fuse(pT, None, None, True, CFG)
    assert r.category == "Other" and r.reason == F.R_OTHER


def test_out_of_area_goes_to_review():
    r = F.fuse(dist(Garbage=0.95), None, None, False, CFG)
    assert r.reason == F.R_OUT_OF_AREA


def test_weights_normalised(tmp_path):
    p = tmp_path / "f.json"
    p.write_text('{"w_text": 3, "w_image": 1, "tau": 0.5, "tau_m": 0.7}')
    cfg = F.load_config(p)
    assert cfg["w_text"] + cfg["w_image"] == pytest.approx(1.0)
    assert cfg["w_text"] == pytest.approx(0.75)


def test_uncertain_text_uses_photo_but_needs_confirmation():
    cfg = {**CFG, "w_image_uncertain": 0.9}
    pT = {c: 0.1 for c in CATEGORIES}   # unsure text: top class 'Other' at only 0.2
    pT["Other"] = 0.2
    pI = {"Road/Pothole": 0.87, "Garbage": 0.1, "Traffic Signal": 0.03}
    r = F.fuse(pT, pI, "OK", True, cfg)
    assert r.mode == F.FUSED and r.category == "Road/Pothole"
    assert r.needs_review and r.reason == F.R_IMAGE_DECIDED


def test_confident_text_outside_image_classes_ignores_photo():
    pT = dist(Streetlight=0.9)
    pI = {"Road/Pothole": 0.95, "Garbage": 0.03, "Traffic Signal": 0.02}
    r = F.fuse(pT, pI, "OK", True, {**CFG, "w_image_uncertain": 0.9})
    assert r.mode == F.TEXT_ONLY_IMAGE_NA and r.category == "Streetlight"
