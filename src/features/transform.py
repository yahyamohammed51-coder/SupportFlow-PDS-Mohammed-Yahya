"""Build reusable text vectorizer; vocabulary is fit only on training folds."""

from sklearn.feature_extraction.text import TfidfVectorizer


def vectorizer(max_features=18000):
    """Return sparse unigram/bigram TF-IDF transformer with no leakage."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=max_features)
