"""Text normalisation shared by training and inference (design doc Section 23.3).

The same function is stored inside the saved scikit-learn Pipeline, so the model
always sees identically processed text.
"""
import re
import unicodedata
from difflib import get_close_matches
from functools import lru_cache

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

# Domain lexicon for fuzzy spelling correction ("pothnole" -> "pothole").
# Only words of >= 5 letters that are close (similarity >= 0.84) to a lexicon word
# are changed, so ordinary English words are left alone.
DOMAIN_LEXICON = sorted(set("""
pothole potholes crater craters footpath pavement asphalt tarmac damaged broken repair resurfacing divider
garbage rubbish trash waste dustbin litter plastic dumped dumping collection overflowing stinking smell
drain drainage sewage sewer gutter manhole chamber clogged choked blocked overflow stagnant flooding nala
water leakage leaking pipeline burst supply pressure valve tanker drinking contaminated muddy cauvery
streetlight street light lights lamp lamps bulb flickering darkness fused glowing
tree trees branch branches fallen uprooted collapsed trunk leaning storm
electric electrical electricity wire wires cable cables transformer sparking sparks shock current
voltage pole poles hanging exposed dangling bescom
traffic signal signals junction blinking pedestrian crossing countdown timer
stray parking noise mosquito encroachment toilet certificate
""".split()))
_LEX_SET = set(DOMAIN_LEXICON)


@lru_cache(maxsize=20000)
def _correct(word):
    if len(word) < 5 or word in _LEX_SET:
        return word
    m = get_close_matches(word, DOMAIN_LEXICON, n=1, cutoff=0.84)
    return m[0] if m else word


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
    tokens = [_correct(w) for w in t.split() if len(w) > 1 and w not in STOP_WORDS]
    return " ".join(tokens)


def clean_batch(texts):
    """Vectorised wrapper used inside the Pipeline (FunctionTransformer)."""
    return [clean_text(t) for t in texts]
