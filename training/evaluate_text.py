"""Re-evaluate the SAVED text model (no retraining) on the untouched test split
and on the hand-written set.   Usage:  python training/evaluate_text.py"""
import time

import pandas as pd

from common import MODELS, ROOT, metrics, report_text
from app.services.text_model import TextModel
from app.services.text_preprocessing import CATEGORIES


def main():
    tm = TextModel(MODELS / "text_model" / "text_model_v1.joblib")
    df = pd.read_csv(ROOT / "dataset" / "text" / "processed_text_splits.csv")
    hw = pd.read_csv(ROOT / "dataset" / "text" / "handwritten_complaints_v2.csv")
    for name, d in (("TEST (phrase/template-disjoint)", df[df.split == "test"]), ("HAND-WRITTEN v2", hw)):
        t0 = time.perf_counter()
        pred = tm.pipeline.predict(d.complaint_text)
        ms = (time.perf_counter() - t0) / len(d) * 1000
        m = metrics(d.category, pred, CATEGORIES)
        print(f"\n== {name}: n={m['n']} acc={m['accuracy']:.3f} macroP={m['precision_macro']:.3f} "
              f"macroR={m['recall_macro']:.3f} macroF1={m['f1_macro']:.3f} ({ms:.3f} ms/complaint)")
        print(report_text(d.category, pred, CATEGORIES))


if __name__ == "__main__":
    main()
