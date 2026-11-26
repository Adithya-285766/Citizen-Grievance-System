"""M2 text branch: cleaned text -> TF-IDF -> Logistic Regression / Naive Bayes.

The whole preprocessing + classifier pipeline is one joblib file trained by
training/train_text_model.py.
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .text_preprocessing import CATEGORIES


class TextModel:
    def __init__(self, path):
        path = Path(path)
        self.pipeline = joblib.load(path)
        self.labels = list(self.pipeline.classes_)
        meta = path.parent / "labels.json"
        self.version = json.loads(meta.read_text())["version"] if meta.exists() else path.stem
        missing = set(CATEGORIES) - set(self.labels)
        if missing:
            raise ValueError(f"text model is missing categories: {missing}")

    def predict(self, text):
        """-> (category, confidence, {category: probability} over all 9 categories)"""
        proba = self.pipeline.predict_proba([text])[0]
        dist = {lab: float(p) for lab, p in zip(self.labels, proba)}
        dist = {c: dist[c] for c in CATEGORIES}
        cat = max(dist, key=dist.get)
        return cat, dist[cat], dist

    # the fitted TF-IDF space is reused by the duplicate detector (Section 23.3)
    def vectorize(self, texts):
        return self.pipeline[:-1].transform(list(texts))

    def similarity(self, text, others):
        if not others:
            return np.array([])
        v = self.vectorize([text] + list(others))
        return cosine_similarity(v[0], v[1:])[0]
