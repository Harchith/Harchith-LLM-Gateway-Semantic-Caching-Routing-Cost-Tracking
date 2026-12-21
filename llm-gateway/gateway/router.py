"""Complexity router: TF-IDF (word + char n-grams) + logistic regression, with a light heuristic as a safety net.
P(complex) >= threshold -> strong model, otherwise cheap model."""
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

_HARD = re.compile(r"\b(percent|discount|total|how many (minutes|rupees|km)|per minute|km/h|leak|then|followed by|each)\b|%", re.I)


class ComplexityRouter:
    def __init__(self, threshold=0.5):
        self.threshold = threshold
        self.model = make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                                              TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                                   LogisticRegression(max_iter=2000, C=5.0))

    def fit(self, X, y):
        self.model.fit(X, y); return self

    def p_complex(self, q):
        p = float(self.model.predict_proba([q])[0, 1])
        if len(_HARD.findall(q)) >= 3: p = max(p, 0.9)          # heuristic safety net for clearly multi-step text
        return p

    def route(self, q):
        return "strong" if self.p_complex(q) >= self.threshold else "cheap"
