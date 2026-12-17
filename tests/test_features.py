import numpy as np
from heq.features import FEATURE_NAMES, PairFeaturizer, tokens

A = ["The mayor approved the plan", "Company cuts 300 jobs", "Editor interviews mayor"]
B = ["The mayor did not approve the plan", "Company cuts 3000 jobs", "Mayor interviews editor"]


def test_shape_and_names():
    f = PairFeaturizer().fit(A + B, B + A)
    X = f.transform(A, B)
    assert X.shape == (3, len(FEATURE_NAMES))
    assert np.isfinite(X).all()


def test_flags():
    X = PairFeaturizer().fit(A + B, B + A).transform(A, B)
    neg, num, jac = FEATURE_NAMES.index("negation_mismatch"), FEATURE_NAMES.index("number_mismatch"), FEATURE_NAMES.index("token_jaccard")
    assert X[0, neg] == 1 and X[1, num] == 1
    assert X[2, jac] == 1.0  # same words, different order: the skimmer can't tell


def test_tokens_keep_contractions():
    assert "didn't" in tokens("He didn't go")
