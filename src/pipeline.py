"""Rebuild the complete dataset, compare models, save model and actual evaluation evidence."""

import argparse
import json
import logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from src.utils.config import ROOT, settings
from src.data.ingestion import load
from src.models.training import train_models, fit_final, evaluate


def run(out=None):
    """Run using the saved official split; write all reproducible outputs."""
    cfg = settings()
    seed = cfg["seed"]
    np.random.seed(seed)
    dest = Path(out or ROOT / "models")
    dest.mkdir(parents=True, exist_ok=True)
    charts = dest / "charts"
    charts.mkdir(exist_ok=True)
    train, test, quality = load()
    a, b = train_test_split(train, test_size=cfg["validation_fraction"], random_state=seed, stratify=train.category)
    proc = ROOT / "data/processed"
    proc.mkdir(exist_ok=True)
    for name, df in [("train", a), ("validation", b), ("test", test)]:
        df.to_csv(proc / (name + ".csv"), index=False)
    baseline = DummyClassifier(strategy="most_frequent").fit(a[["text"]], a.category)
    baseline_metrics = evaluate(b.category, baseline.predict(b[["text"]]))
    rows, pipes = train_models(a.text, a.category, b.text, b.category, seed, cfg["max_features"])
    winner = max(rows, key=lambda r: r["macro_f1"])["name"]
    pipe = fit_final(pipes[winner], train.text, train.category, seed)
    preds = pipe.predict(test.text)
    metrics = evaluate(test.category, preds)
    report = classification_report(test.category, preds, output_dict=True, zero_division=0)
    lengths = train.text.str.split().str.len()
    cross = pd.crosstab(train.category, pd.cut(lengths, [0, 5, 10, 20, 10000]))
    chi, pval, dof, _ = chi2_contingency(cross)
    quality.update(
        {
            "length_words": {k: float(v) for k, v in lengths.describe().items()},
            "class_count": int(train.category.nunique()),
            "validation_rows": len(b),
            "training_rows": len(a),
            "chi_square": float(chi),
            "chi_p": float(pval),
            "chi_dof": int(dof),
        }
    )
    joblib.dump(pipe, dest / "model.joblib", compress=3)
    result = {
        "data": quality,
        "baseline": baseline_metrics,
        "comparison": rows,
        "selected": winner,
        "test": metrics,
        "target_met": metrics["macro_f1"] >= cfg["minimum_macro_f1"],
        "threshold": cfg["confidence_threshold"],
        "class_report": report,
        "errors": int((preds != test.category).sum()),
    }
    (dest / "metrics.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame({"actual": test.category, "predicted": preds}).to_csv(dest / "heldout_predictions.csv", index=False)
    plt.style.use("seaborn-v0_8-whitegrid")

    def save(name):
        plt.tight_layout()
        plt.savefig(charts / name, dpi=140, bbox_inches="tight")
        plt.close()

    train.category.value_counts().head(15).sort_values().plot.barh(figsize=(9, 5), color="#277cba")
    plt.xlabel("Development queries")
    plt.title("15 most frequent intent labels")
    save("class_counts.png")
    raw = pd.read_csv(ROOT / "data/raw/train.csv").text.dropna().str.split().str.len()
    plt.figure(figsize=(8, 4))
    plt.boxplot([raw, lengths], tick_labels=["Raw train", "Clean development"], vert=False)
    plt.xlabel("Words per query")
    plt.title("Query length before and after cleaning")
    save("lengths.png")
    plt.figure(figsize=(8, 4))
    plt.hist(lengths, bins=30, color="#277cba")
    plt.xlabel("Words")
    plt.ylabel("Count")
    plt.title("Development query lengths")
    save("histogram.png")
    plt.figure(figsize=(8, 4))
    plt.bar([r["name"] for r in rows], [r["macro_f1"] for r in rows], color=["#64748b", "#0284c7", "#059669"])
    plt.ylim(0, 1)
    plt.ylabel("Validation macro F1")
    plt.title("Model comparison (validation only)")
    save("comparison.png")
    lab = list(pipe.classes_)
    cm = confusion_matrix(test.category, preds, labels=lab)
    pd.DataFrame(cm, index=lab, columns=lab).to_csv(dest / "confusion_matrix.csv")
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.xlabel("Predicted class index")
    plt.ylabel("Actual class index")
    plt.title("Held-out confusion matrix: 77 intents")
    save("confusion.png")
    # Global importance: discriminative term strengths from selected classifier.
    m = pipe.named_steps["model"]
    if hasattr(m, "feature_log_prob_"):
        w = np.std(m.feature_log_prob_, axis=0)
    elif hasattr(m, "estimators_"):
        w = np.max(np.abs(np.vstack([e.coef_[0] for e in m.estimators_])), axis=0)
    elif hasattr(m, "calibrated_classifiers_"):
        w = np.max(np.abs(np.mean([c.estimator.coef_ for c in m.calibrated_classifiers_], axis=0)), axis=0)
    else:
        w = np.max(np.abs(m.coef_), axis=0)
    features = pipe.named_steps["tfidf"].get_feature_names_out()
    top = np.argsort(w)[-15:]
    plt.figure(figsize=(8, 5))
    plt.barh(features[top], w[top], color="#277cba")
    plt.xlabel("Discriminative coefficient strength")
    plt.title("Global feature importance")
    save("importance.png")
    (dest / "model_card.md").write_text(
        f"# Model card\nSelected: {winner}\nValidation-based selection; official held-out evaluation: {metrics}.\nDevelopment benchmark BANKING77, CC BY 4.0; English banking intents only. Human review below {cfg['confidence_threshold']}; no automatic financial action. Do not load untrusted joblib files.\n"
    )
    logging.info("Selected %s; held-out metrics %s", winner, metrics)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.config != "config/config.yaml":
        parser.error("Use config/config.yaml; edit parameters in that file.")
    logging.basicConfig(level=logging.INFO)
    run(args.out)
