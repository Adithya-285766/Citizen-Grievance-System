"""4-5: real text-model and image-model predictions (no hard-coded outputs)."""
import cv2
import numpy as np
import pytest

from app.services.text_preprocessing import CATEGORIES, clean_text
from conftest import first_test_image, pick_test_image


def test_text_preprocessing_keeps_negations():
    t = clean_text("The street-light ISN'T working!!! Call 98450 12345 or see http://x.y")
    assert "not" in t and "streetlight" in t and "http" not in t and "98450" not in t


def test_text_prediction_distribution(ai):
    r = ai.predict_text("Garbage has not been collected for a week and the bin is overflowing")
    assert set(r["probs"]) == set(CATEGORIES)
    assert sum(r["probs"].values()) == pytest.approx(1.0, abs=1e-3)
    assert r["category"] == max(r["probs"], key=r["probs"].get)
    assert r["category"] == "Garbage"


@pytest.mark.parametrize("text,expected", [
    ("Huge pothole on the main road, two wheelers are skidding", "Road/Pothole"),
    ("Exposed live wire hanging from the electric pole near the school", "Electrical Hazard"),
    ("The traffic signal at the junction is not working since morning", "Traffic Signal"),
    ("A big tree fell during the storm and is blocking the road", "Fallen Tree"),
    ("Drinking water pipeline burst and water is being wasted", "Water Leakage/Supply"),
])
def test_text_model_clear_examples(ai, text, expected):
    assert ai.predict_text(text)["category"] == expected


def _need_image(ai):
    if not ai.image:
        pytest.skip(f"image model not available: {ai.image_error}")


@pytest.mark.parametrize("folder,label", [("Road_Pothole", "Road/Pothole"), ("Garbage", "Garbage"),
                                          ("Traffic Signal", "Traffic Signal")])
def test_image_prediction_returns_distribution(ai, folder, label):
    _need_image(ai)
    img, r = pick_test_image(ai, folder)
    if img is None:
        pytest.skip("image test split not prepared")
    assert r["quality"] == "OK" and r["category"] == label
    assert set(r["probs"]) == set(ai.image_classes)
    assert sum(r["probs"].values()) == pytest.approx(1.0, abs=1e-3)
    assert 0 <= r["confidence"] <= 1


def test_image_quality_rejects_corrupted_and_dark(ai, tmp_path):
    _need_image(ai)
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image at all")
    assert ai.predict_image(str(bad))["quality"] == "INVALID"
    dark = tmp_path / "dark.jpg"
    cv2.imwrite(str(dark), np.full((300, 300, 3), 5, np.uint8))
    r = ai.predict_image(str(dark))
    assert r["quality"] == "LOW" and r["probs"] is None


def test_multimodal_classify_with_image(ai):
    _need_image(ai)
    img, _ = pick_test_image(ai, "Garbage")
    if img is None:
        pytest.skip("image test split not prepared")
    r = ai.classify("Garbage is piled up near the market and it is stinking badly", str(img))
    assert r["image"]["quality"] == "OK"
    assert r["fusion"].mode == "FUSED"
    assert r["fusion"].category == "Garbage"


def test_real_modality_conflict_goes_to_review(ai):
    """A pothole description with a photo the CNN confidently reads as something
    else -> MODALITY_CONFLICT (real model outputs, not mocked)."""
    _need_image(ai)
    img, r_img = pick_test_image(ai, "Road_Pothole", wrong=True)
    if img is None:
        pytest.skip("the image model made no confident mistake on pothole test images")
    r = ai.classify("Huge pothole on the road in front of the school, a bike rider fell.", str(img))
    assert r["text"]["category"] == "Road/Pothole"
    assert r["fusion"].needs_review and r["fusion"].reason == "MODALITY_CONFLICT"


def test_dark_photo_from_dataset_falls_back_to_text(ai):
    _need_image(ai)
    import glob
    for f in sorted(glob.glob(str(first_test_image("Traffic Signal").parent / "*.jpg"))):
        if ai.predict_image(f)["quality"] == "LOW":
            r = ai.classify("The traffic signal at the junction is not working since morning", f)
            assert r["fusion"].mode == "TEXT_ONLY_LOW_QUALITY" and r["fusion"].category == "Traffic Signal"
            return
    pytest.skip("no low-quality photo in the test split")
