"""Phase 3 - train and compare text classifiers (Objective O4, design doc 23.3).

  TF-IDF (word 1-2 grams) + Logistic Regression
  TF-IDF (word 1-2 grams) + Naive Bayes (Multinomial / Complement, calibrated)

* Split 70/15/15 made by the generator: templates AND phrases are disjoint across splits.
* Hyper-parameters: 5-fold GroupKFold CV on the training split, scoring macro-F1.
* Model selection: higher VALIDATION macro-F1.
* The chosen model is refit on train+val and evaluated ONCE on the test split and
  on the hand-written out-of-template set.
Outputs: models/text_model/text_model_v1.joblib, labels.json, reports/text_*.{json,txt,png}

Usage:  python training/train_text_model.py
"""
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

from common import (FIGS, MODELS, REPORTS, ROOT, SEED, metrics, plot_confusion,
                    report_text, save_json)
from app.services.text_preprocessing import CATEGORIES, clean_batch

DATA = ROOT / "dataset" / "text"
OUT_DIR = MODELS / "text_model"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_pipeline(clf):
    """clean -> TF-IDF features -> classifier.  Word 1-2 grams by default; the grid
    may switch to word + character 3-5 grams (helps with misspellings, Table 8)."""
    return Pipeline([
        ("clean", FunctionTransformer(clean_batch)),
        ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.9,
                                  sublinear_tf=True, max_features=20000)),
        ("clf", clf),
    ])


WORD = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=20000)
CHAR = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_df=0.9, sublinear_tf=True, max_features=30000)
# word + character n-grams together: words carry meaning, characters survive typos / unseen word forms
UNION = FeatureUnion([
    ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,
                             max_features=20000)),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_df=0.9, sublinear_tf=True,
                             max_features=40000)),
])


def load():
    df = pd.read_csv(DATA / "complaints_synthetic.csv")
    df = df.dropna(subset=["complaint_text", "category"])
    df["complaint_text"] = df["complaint_text"].astype(str).str.strip()
    df = df[df["complaint_text"].str.len() > 0]
    df = df.drop_duplicates(subset=["complaint_text"])
    # split column is produced by generate_text_dataset.py (phrase/template-disjoint)
    # external test: hand-written set v2 (set v1 is now part of the training data)
    hw = pd.read_csv(DATA / "handwritten_complaints_v2.csv")
    return df, hw


def main():
    df, hw = load()
    df.to_csv(DATA / "processed_text_splits.csv", index=False)
    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))
    print(f"train={len(tr)} val={len(va)} test={len(te)} handwritten={len(hw)}")

    gkf = GroupKFold(n_splits=5)
    candidates = {
        "logreg": (LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED),
                   {"clf__C": [1, 10, 30], "tfidf": [WORD, CHAR, UNION]}),
        "naive_bayes": (MultinomialNB(),
                        {"clf": [MultinomialNB(), ComplementNB()], "clf__alpha": [0.1, 0.5, 1.0],
                         "tfidf": [WORD, CHAR, UNION]}),
    }
    results, fitted = {}, {}
    for name, (clf, grid) in candidates.items():
        gs = GridSearchCV(make_pipeline(clf), grid, scoring="f1_macro", cv=gkf, n_jobs=-1)
        t0 = time.perf_counter()
        gs.fit(tr.complaint_text, tr.category, groups=tr.template_group)
        tune_time = time.perf_counter() - t0
        best = gs.best_estimator_
        if name == "naive_bayes":
            # NB probabilities are over-confident -> calibrate (design doc Table 8)
            best = make_pipeline(CalibratedClassifierCV(gs.best_estimator_.named_steps["clf"], cv=5, method="sigmoid"))
            best.set_params(tfidf=gs.best_params_["tfidf"])
            best.fit(tr.complaint_text, tr.category)
        val_pred = best.predict(va.complaint_text)
        m = metrics(va.category, val_pred, CATEGORIES)
        results[name] = {"best_params": {k: str(v) for k, v in gs.best_params_.items()},
                         "cv_f1_macro": round(float(gs.best_score_), 4),
                         "tuning_time_s": round(tune_time, 2), "val": m}
        fitted[name] = best
        print(f"[{name}] best={gs.best_params_} cv_f1={gs.best_score_:.4f} val_f1={m['f1_macro']:.4f}")

    winner = max(results, key=lambda k: results[k]["val"]["f1_macro"])
    print("selected:", winner)

    # final comparison on the untouched TEST set (each model refit on train+val)
    trval = pd.concat([tr, va])
    comparison = {}
    final_models = {}
    for name in results:
        model = fitted[name]
        t0 = time.perf_counter()
        model.fit(trval.complaint_text, trval.category)
        train_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = model.predict(te.complaint_text)
        pred_time_ms = (time.perf_counter() - t0) / len(te) * 1000
        hw_pred = model.predict(hw.complaint_text)
        comparison[name] = {
            "train_time_s": round(train_time, 3),
            "predict_time_ms_per_complaint": round(pred_time_ms, 4),
            "test": metrics(te.category, pred, CATEGORIES),
            "handwritten": metrics(hw.category, hw_pred, CATEGORIES),
        }
        final_models[name] = model
        tag = "LR" if name == "logreg" else "NB"
        plot_confusion(te.category, pred, CATEGORIES, f"Text {tag} - template test set", FIGS / f"text_cm_{name}_test.png")
        plot_confusion(hw.category, hw_pred, CATEGORIES, f"Text {tag} - hand-written set", FIGS / f"text_cm_{name}_handwritten.png")
        (REPORTS / f"text_report_{name}.txt").write_text(
            f"== {name} | TEST (template split) ==\n{report_text(te.category, pred, CATEGORIES)}\n"
            f"== {name} | HAND-WRITTEN (out-of-template) ==\n{report_text(hw.category, hw_pred, CATEGORIES)}",
            encoding="utf-8")

    best_model = final_models[winner]
    joblib.dump(best_model, OUT_DIR / "text_model_v1.joblib")
    save_json({"labels": list(best_model.classes_), "model": winner, "version": "text_model_v1"},
              OUT_DIR / "labels.json")
    summary = {"dataset": {"train": len(tr), "val": len(va), "test": len(te), "handwritten": len(hw),
                           "source_types": df.source_type.value_counts().to_dict()},
               "selection": results, "selected_model": winner, "comparison": comparison}
    save_json(summary, REPORTS / "text_results.json")

    print("\n=== Text model comparison (TEST = untouched phrase/template-disjoint split) ===")
    print(f"{'model':12s} {'acc':>6s} {'P':>6s} {'R':>6s} {'F1':>6s} | {'HW acc':>6s} {'HW F1':>6s} | train_s  pred_ms")
    for k, c in comparison.items():
        t, h = c["test"], c["handwritten"]
        print(f"{k:12s} {t['accuracy']:6.3f} {t['precision_macro']:6.3f} {t['recall_macro']:6.3f} {t['f1_macro']:6.3f} | "
              f"{h['accuracy']:6.3f} {h['f1_macro']:6.3f} | {c['train_time_s']:7.2f} {c['predict_time_ms_per_complaint']:.3f}")
    print(f"saved {winner} -> {OUT_DIR / 'text_model_v1.joblib'}")


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
