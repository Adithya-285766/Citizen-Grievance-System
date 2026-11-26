"""Text normalisation shared by training and inference (design doc Section 23.3).

The same function is stored inside the saved scikit-learn Pipeline, so the model
always sees identically processed text.
"""
import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CATEGORIES = [
    "Road/Pothole", "Garbage", "Drainage", "Water Leakage/Supply", "Streetlight",
    "Fallen Tree", "Electrical Hazard", "Traffic Signal", "Other",
]

NEGATIONS = {"no", "not", "never", "nor", "none", "nothing", "cannot"}
STOP_WORDS = frozenset(w for w in ENGLISH_STOP_WORDS if w not in NEGATIONS)

CONTRACTIONS = {
    "isn't": "is not", "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "don't": "do not", "doesn't": "does not", "didn't": "did not", "can't": "cannot",
    "won't": "will not", "hasn't": "has not", "haven't": "have not", "couldn't": "could not",
    "it's": "it is", "there's": "there is", "i'm": "i am",
}

# small hand-made spelling map for frequent variants (Section 23.3)
SPELLING = {
    r"\bpot\s+holes?\b": "pothole", r"\bpotholes\b": "pothole", r"\bstreet\s*lites?\b": "streetlight",
    r"\bstreet\s+lights?\b": "streetlight", r"\bstreetlights\b": "streetlight", r"\bgarbadge\b": "garbage",
    r"\bgarbge\b": "garbage", r"\bwatr\b": "water", r"\belectic\b": "electric", r"\bsignl\b": "signal",
    r"\bwrking\b": "working", r"\brd\b": "road", r"\btre\b": "tree", r"\bpls\b": "please", r"\bplz\b": "please",
    r"\btraffic\s+lights?\b": "trafficlight", r"\blive\s+wire\b": "livewire",
}

_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_PHONE = re.compile(r"\+?\d[\d\s-]{7,}\d")
_NON_ALPHA = re.compile(r"[^a-z\s]")


def clean_text(text) -> str:
    """Lower-case, strip URLs/emails/phones, expand contractions, fix spellings,
    drop digits/punctuation and stop words (negations are kept)."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = _URL.sub(" ", t)
    t = _EMAIL.sub(" ", t)
    t = _PHONE.sub(" ", t)
    t = t.replace("’", "'").replace("-", " ").replace("_", " ")
    for k, v in CONTRACTIONS.items():
        t = t.replace(k, v)
    t = t.replace("n't", " not")
    for pat, rep in SPELLING.items():
        t = re.sub(pat, rep, t)
    t = _NON_ALPHA.sub(" ", t)
    tokens = [w for w in t.split() if len(w) > 1 and w not in STOP_WORDS]
    return " ".join(tokens)


def clean_batch(texts):
    """Vectorised wrapper used inside the Pipeline (FunctionTransformer)."""
    return [clean_text(t) for t in texts]
