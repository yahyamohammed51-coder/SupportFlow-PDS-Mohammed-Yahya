"""Train reproducible intent classification models and expose explainable inference."""

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from src.features.transform import vectorizer


def candidates(seed, max_features):
    """Return model pipelines and parameter grids for identical CV comparison."""
    models = [
        ("Naive Bayes", MultinomialNB(), {"model__alpha": [0.1, 0.5, 1]}),
        (
            "Logistic Regression",
            OneVsRestClassifier(LogisticRegression(solver="liblinear", random_state=seed, max_iter=300)),
            {"model__estimator__C": [1, 4]},
        ),
        ("Linear SVM", LinearSVC(random_state=seed), {"model__C": [0.5, 1, 2]}),
    ]
    return [
        (name, Pipeline([("tfidf", vectorizer(max_features)), ("model", model)]), grid) for name, model, grid in models
    ]


def evaluate(y, p):
    """Return multiclass aggregate metrics."""
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y, p, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, p, average="macro", zero_division=0)),
    }


def train_models(x, y, xv, yv, seed, max_features):
    """Tune each model with 3-fold CV on train only, compare validation F1."""
    rows = []
    fitted = {}
    for name, pipe, grid in candidates(seed, max_features):
        search = GridSearchCV(
            pipe, grid, cv=StratifiedKFold(3, shuffle=True, random_state=seed), scoring="f1_macro", n_jobs=1
        )
        search.fit(x, y)
        scores = evaluate(yv, search.predict(xv))
        scores.update(
            name=name,
            cv_mean=float(search.best_score_),
            cv_sd=float(search.cv_results_["std_test_score"][search.best_index_]),
            parameters=search.best_params_,
            train_f1=evaluate(y, search.predict(x))["macro_f1"],
        )
        rows.append(scores)
        fitted[name] = search.best_estimator_
    return rows, fitted


def fit_final(pipe, x, y, seed):
    """Fit selected estimator on development data; calibrate SVM probabilities."""
    if isinstance(pipe.named_steps["model"], LinearSVC):
        pipe.set_params(model=CalibratedClassifierCV(pipe.named_steps["model"], cv=3, method="sigmoid"))
    return pipe.fit(x, y)


def score_text(pipe, text, threshold=0.6):
    """Provide class probabilities and supporting tokens; tokens are evidence not causal proof."""
    probs = pipe.predict_proba([text])[0]
    idx = int(np.argmax(probs))
    label = str(pipe.classes_[idx])
    trans = pipe.named_steps["tfidf"]
    v = trans.transform([text])
    model = pipe.named_steps["model"]
    weights = None
    if hasattr(model, "feature_log_prob_"):
        weights = model.feature_log_prob_[idx] - model.feature_log_prob_.mean(axis=0)
    elif hasattr(model, "coef_"):
        weights = model.coef_[idx]
    elif hasattr(model, "estimators_"):
        weights = model.estimators_[idx].coef_[0]
    elif hasattr(model, "calibrated_classifiers_"):
        weights = np.mean([c.estimator.coef_[idx] for c in model.calibrated_classifiers_], axis=0)
    names = trans.get_feature_names_out()
    terms = sorted(
        zip(v.indices, v.data), key=lambda i: i[1] * (weights[i[0]] if weights is not None else 1), reverse=True
    )
    evidence = [str(names[i]) for i, val in terms[:6] if weights is None or weights[i] > 0]
    return {
        "category": label,
        "confidence": float(probs[idx]),
        "review": bool(probs[idx] < threshold or v.nnz == 0),
        "evidence": evidence,
        "top3": [
            {"category": str(pipe.classes_[j]), "confidence": float(probs[j])} for j in np.argsort(probs)[-3:][::-1]
        ],
    }
