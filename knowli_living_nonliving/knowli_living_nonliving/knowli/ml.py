"""Machine-learning core: name -> numbers -> Living / Non-living."""
from __future__ import annotations

import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_union

from . import config

LABELS = {1: "Living", 0: "Non-living"}


def normalize_name(name: str) -> str:
    """'  Mango   TREE ' -> 'mango tree'"""
    return " ".join(str(name).strip().lower().split())


# ----------------------------------------------------------------------------
# Name encoders
# ----------------------------------------------------------------------------
def embeddings_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def load_sentence_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


def featurize(keys, backend: str, st_model=None):
    """Turn a list of normalised names into model input."""
    if backend == "embeddings":
        return st_model.encode(list(keys), batch_size=64, normalize_embeddings=True,
                               show_progress_bar=False)
    return np.array(list(keys), dtype=object)       # tf-idf works on raw text


def build_estimator(backend: str):
    if backend == "embeddings":
        return LogisticRegression(C=10, max_iter=3000)
    features = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        TfidfVectorizer(analyzer="word", sublinear_tf=True),
    )
    return Pipeline([("features", features), ("clf", LogisticRegression(C=10, max_iter=3000))])


# ----------------------------------------------------------------------------
# Service used by the API and the app
# ----------------------------------------------------------------------------
class KnowliService:
    def __init__(self, artifact: dict):
        self.backend = artifact["backend"]
        self.estimator = artifact["estimator"]
        self.known = artifact["known"]            # name -> 1/0 (words seen in the dataset)
        self.clues = artifact["clues"]            # name -> [grows, food, water, breathes]
        self.info = artifact.get("info", {})
        self._st = None
        if self.backend == "embeddings":
            if not embeddings_available():
                raise RuntimeError(
                    "This model was trained with sentence embeddings but the package "
                    "'sentence-transformers' is not installed. Run: pip install sentence-transformers "
                    "(or retrain with: python train.py --backend tfidf)")
            self._st = load_sentence_model()

    @classmethod
    def load(cls, path=None) -> "KnowliService":
        path = path or config.MODEL_PATH
        if not path.exists():
            raise FileNotFoundError(
                "Model file not found: %s\nRun  python train.py  first." % path)
        return cls(joblib.load(path))

    def prob_living(self, names) -> np.ndarray:
        keys = [normalize_name(n) for n in names]
        X = featurize(keys, self.backend, self._st)
        return self.estimator.predict_proba(X)[:, 1]

    def predict(self, name: str) -> dict:
        key = normalize_name(name)
        if not key:
            raise ValueError("name must not be empty")
        p = float(self.prob_living([key])[0])
        known = key in self.known
        is_living = bool(self.known[key]) if known else p >= 0.5
        confidence = 1.0 if known else (p if is_living else 1.0 - p)
        uncertain = (not known) and confidence < config.CONFIDENCE_THRESHOLD
        values = self.clues.get(key, [1, 1, 1, 1] if is_living else [0, 0, 0, 0])
        clues = {f: bool(v) for f, v in zip(config.FEATURES, values)}
        shown = name.strip()
        if uncertain:
            message = "I am not very sure about %s. Please ask your teacher." % shown
        elif is_living:
            message = "%s is a living thing. Living things grow, eat, drink and breathe." % shown
        else:
            message = "%s is a non-living thing. It does not grow, eat, drink or breathe." % shown
        return {
            "name": shown,
            "label": LABELS[int(is_living)],
            "is_living": is_living,
            "confidence": round(confidence, 4),
            "probability_living": round(p, 4),
            "source": "dataset" if known else "model",
            "uncertain": uncertain,
            "clues": clues,
            "message": message,
        }
