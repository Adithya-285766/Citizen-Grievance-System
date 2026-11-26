"""Re-evaluate the SAVED image model (no retraining) on the held-out image test
split, through the same quality-check + preprocessing used by the web app.
Usage:  python training/evaluate_image.py"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from common import MODELS, ROOT, metrics, report_text  # noqa: E402
from app.services.image_model import ImageModel  # noqa: E402


def main():
    im = ImageModel(MODELS / "image_model" / "cnn_mobilenetv2_v1.keras", MODELS / "image_model" / "labels.json",
                    MODELS / "image_model" / "quality.json")
    test = ROOT / "dataset" / "images" / "processed" / "test"
    y, pred, low = [], [], 0
    t0 = time.perf_counter()
    for folder in sorted(p.name for p in test.iterdir() if p.is_dir()):
        cat = "Road/Pothole" if folder == "Road_Pothole" else folder.replace("_", " ")
        for f in sorted((test / folder).glob("*.jpg")):
            r = im.predict(str(f))           # single-image path, exactly as in the app
            if r["quality"] != "OK":
                low += 1
                continue
            y.append(cat)
            pred.append(r["category"])
    ms = (time.perf_counter() - t0) / max(1, len(y) + low) * 1000
    m = metrics(y, pred, im.labels)
    print(f"classes={im.labels}  n={m['n']}  skipped by quality gate={low}  ({ms:.1f} ms/image incl. I/O)")
    print(f"acc={m['accuracy']:.3f} macroP={m['precision_macro']:.3f} macroR={m['recall_macro']:.3f} macroF1={m['f1_macro']:.3f}")
    print(report_text(y, pred, im.labels))


if __name__ == "__main__":
    main()
