"""Pair features for the logistic-regression baseline.

Shared by training AND serving, so the model sees identical inputs in both
(this prevents training/serving skew). Every feature looks at WHICH words the two
sentences share, not their ORDER: that's the 'skimmer' view of a sentence pair.
"""
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

NEGATIONS = {"not", "no", "never", "nor", "none", "nobody", "nothing", "neither", "without", "cannot"}
FEATURE_NAMES = [
    "word_tfidf_cosine",   # 1-2 word n-grams
    "char_tfidf_cosine",   # 3-5 character n-grams
    "token_jaccard",       # |A n B| / |A u B|
    "len_diff_abs",        # |len(A) - len(B)| in tokens
    "len_ratio",           # min/max length
    "negation_mismatch",   # 1 if one sentence has a negation the other lacks
    "number_mismatch",     # 1 if the sets of numbers differ
]


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower())


def _neg_count(toks):
    return sum(t in NEGATIONS or t.endswith("n't") for t in toks)


def _numbers(s):
    return set(re.findall(r"\d+(?:[.,]\d+)*", s))


def _rowwise_cosine(a, b):
    # TfidfVectorizer rows are already L2-normalised, so cosine = dot product
    return np.asarray(a.multiply(b).sum(axis=1)).ravel()


class PairFeaturizer:
    """fit() learns vocabularies and IDF weights from TRAINING sentences only."""

    def fit(self, s1, s2):
        corpus = list(s1) + list(s2)
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, lowercase=True).fit(corpus)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, lowercase=True).fit(corpus)
        return self

    def transform(self, s1, s2) -> np.ndarray:
        s1, s2 = list(s1), list(s2)
        word = _rowwise_cosine(self.word.transform(s1), self.word.transform(s2))
        char = _rowwise_cosine(self.char.transform(s1), self.char.transform(s2))
        rows = []
        for a, b in zip(s1, s2):
            ta, tb = tokens(a), tokens(b)
            sa, sb = set(ta), set(tb)
            la, lb = len(ta), len(tb)
            rows.append([
                len(sa & sb) / max(1, len(sa | sb)),
                abs(la - lb),
                min(la, lb) / max(1, max(la, lb)),
                float((_neg_count(ta) > 0) != (_neg_count(tb) > 0)),
                float(_numbers(a) != _numbers(b)),
            ])
        return np.column_stack([word, char, np.array(rows)])
