"""
Train + test the Living / Non-living AI and save the model.

    python train.py                      # best available backend
    python train.py --backend tfidf      # lighter, lower accuracy (no sentence-transformers)
    python train.py --backend embeddings # force sentence embeddings

Outputs (folder reports/):
    metrics_report.txt, metrics.json, test_predictions.csv,
    metrics_name_model.png, metrics_clue_model.png
Model (folder models/):
    knowli_model.joblib
"""
import argparse
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")                     # save pictures, no pop-up windows
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from knowli import config
from knowli.ml import (build_estimator, embeddings_available, featurize, load_sentence_model,
                       normalize_name)

CLASS_NAMES = ["Non-living", "Living"]
REPORT = []


def log(text=""):
    print(text)
    REPORT.append(str(text))


def load_dataset():
    df = pd.read_csv(config.DATA_CSV)
    df.columns = [c.strip() for c in df.columns]
    needed = ["object_name"] + config.FEATURES + ["label"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit("CSV is missing columns: %s" % missing)
    df["object_name"] = df["object_name"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df["key"] = df["object_name"].map(normalize_name)
    df = df[df["key"] != ""].drop_duplicates(subset="key").reset_index(drop=True)
    labels = df["label"].str.lower()
    bad = df[~labels.isin(["living", "non-living"])]
    if len(bad):
        raise SystemExit("Unknown labels (use Living / Non-living):\n%s" % bad.head())
    df["target"] = (labels == "living").astype(int)
    return df


def evaluate(title, estimator, X, y, idx_train, idx_test, df, short, seed):
    X_train, X_test = X[idx_train], X[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]
    model = clone(estimator).fit(X_train, y_train)
    pred_tr, pred = model.predict(X_train), model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()

    log("\n" + "=" * 70)
    log(title)
    log("=" * 70)
    log("Training rows: %d   |   Testing rows: %d" % (len(y_train), len(y_test)))
    m = {
        "train_accuracy": accuracy_score(y_train, pred_tr),
        "test_accuracy": accuracy_score(y_test, pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, pred),
        "precision_living": precision_score(y_test, pred, zero_division=0),
        "recall_living": recall_score(y_test, pred, zero_division=0),
        "specificity_nonliving": tn / (tn + fp) if (tn + fp) else float("nan"),
        "f1_living": f1_score(y_test, pred, zero_division=0),
        "f1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_test, pred, average="weighted", zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "mcc": matthews_corrcoef(y_test, pred),
    }
    for k, v in m.items():
        log("%-26s : %.4f  (%.1f%%)" % (k, v, v * 100))
    log("\nConfusion matrix counts -> TN=%d  FP=%d  FN=%d  TP=%d" % (tn, fp, fn, tp))
    log("\nClassification report:\n" + classification_report(
        y_test, pred, target_names=CLASS_NAMES, digits=4, zero_division=0))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    sc = cross_validate(clone(estimator), X, y, cv=cv,
                        scoring=["accuracy", "precision", "recall", "f1"])
    log("5-fold cross-validation on all %d rows:" % len(y))
    cvm = {}
    for name in ["accuracy", "precision", "recall", "f1"]:
        s = sc["test_" + name]
        cvm["cv_" + name] = float(s.mean())
        cvm["cv_%s_std" % name] = float(s.std())
        log("   %-10s : %.4f +/- %.4f  folds=%s" % (name, s.mean(), s.std(), np.round(s, 3)))
    m.update(cvm)

    wrong = np.where(pred != y_test)[0]
    log("\nWrongly predicted test items: %d" % len(wrong))
    for i in wrong[:60]:
        log("   %-28s real=%-11s AI said=%-11s P(living)=%.2f" % (
            df.loc[idx_test[i], "object_name"], CLASS_NAMES[y_test[i]], CLASS_NAMES[pred[i]], proba[i]))

    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for a, mat, ttl, fmt in [(ax[0], cm, "Confusion matrix (counts)", "d"),
                             (ax[1], cmn, "Confusion matrix (row %)", ".0%")]:
        a.imshow(mat, cmap="Oranges", vmin=0, vmax=max(mat.max() * 1.6, 1e-9))
        a.set_xticks([0, 1]); a.set_yticks([0, 1])
        a.set_xticklabels(CLASS_NAMES); a.set_yticklabels(CLASS_NAMES)
        a.set_xlabel("AI said"); a.set_ylabel("Real answer"); a.set_title(ttl)
        for i in range(2):
            for j in range(2):
                a.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=18)
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax[2].plot(fpr, tpr, color="#E65100", lw=3, label="AUC = %.3f" % m["roc_auc"])
    ax[2].plot([0, 1], [0, 1], "--", color="grey")
    ax[2].set_xlabel("False positive rate"); ax[2].set_ylabel("True positive rate")
    ax[2].set_title("ROC curve"); ax[2].legend(loc="lower right")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = config.REPORT_DIR / ("metrics_%s.png" % short)
    plt.savefig(out, dpi=150)
    plt.close(fig)
    log("Picture saved: %s" % out)
    return m, pred, proba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["auto", "embeddings", "tfidf"], default="auto")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    config.REPORT_DIR.mkdir(exist_ok=True)
    config.MODEL_PATH.parent.mkdir(exist_ok=True)

    df = load_dataset()
    log("================ DATASET ================")
    log("File: %s" % config.DATA_CSV)
    log("Rows: %d" % len(df))
    log(df["label"].value_counts().to_string())

    backend = args.backend
    if backend == "auto":
        backend = "embeddings" if embeddings_available() else "tfidf"
    if backend == "embeddings" and not embeddings_available():
        raise SystemExit("sentence-transformers is not installed. Run: pip install sentence-transformers")
    st = None
    if backend == "embeddings":
        print("\nLoading sentence-embedding model (first time downloads ~90 MB)...")
        st = load_sentence_model()
    else:
        log("\nNOTE: using letter-pattern (TF-IDF) backend - accuracy on NEW words will be lower.")
    log("Name encoder backend: %s" % backend)

    y = df["target"].values
    X_names = featurize(df["key"].tolist(), backend, st)
    X_clues = df[config.FEATURES].values
    idx = np.arange(len(df))
    idx_train, idx_test = train_test_split(idx, test_size=args.test_size,
                                           random_state=args.seed, stratify=y)

    m_name, pred, proba = evaluate(
        "MODEL A - NAME AI (used by the app and the API)\n"
        "Learns from the object NAME only; tested on names it has never seen",
        build_estimator(backend), X_names, y, idx_train, idx_test, df, "name_model", args.seed)
    m_clue, _, _ = evaluate(
        "MODEL B - CLUE AI (grows / needs_food / needs_water / breathes)",
        LogisticRegression(max_iter=1000), X_clues, y, idx_train, idx_test, df, "clue_model", args.seed)

    log("\nNOTE: every living row has all four clues = 1 and every non-living row all four = 0,\n"
        "so Model B is very easy (~100%). Model A is the realistic one.")

    pd.DataFrame({
        "object_name": df.loc[idx_test, "object_name"].values,
        "real": [CLASS_NAMES[v] for v in y[idx_test]],
        "ai_said": [CLASS_NAMES[v] for v in pred],
        "probability_living": np.round(proba, 4),
        "correct": pred == y[idx_test],
    }).to_csv(config.REPORT_DIR / "test_predictions.csv", index=False)

    # ---- final model: refit on ALL rows after testing ----
    final = clone(build_estimator(backend)).fit(X_names, y)
    clues = {r.key: [int(getattr(r, f)) for f in config.FEATURES] for r in df.itertuples()}
    artifact = {
        "backend": backend,
        "estimator": final,
        "known": dict(zip(df["key"], df["target"].astype(int))),
        "clues": clues,
        "info": {
            "version": 1,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "rows": int(len(df)),
            "backend": backend,
            "test_accuracy": round(m_name["test_accuracy"], 4),
            "test_f1_living": round(m_name["f1_living"], 4),
            "cv_accuracy": round(m_name["cv_accuracy"], 4),
        },
    }
    joblib.dump(artifact, config.MODEL_PATH)
    log("\nModel saved: %s" % config.MODEL_PATH)

    (config.REPORT_DIR / "metrics_report.txt").write_text("\n".join(REPORT), encoding="utf-8")
    (config.REPORT_DIR / "metrics.json").write_text(json.dumps(
        {"backend": backend, "name_model": m_name, "clue_model": m_clue}, indent=2), encoding="utf-8")
    print("\nAll reports are in: %s" % config.REPORT_DIR)


if __name__ == "__main__":
    main()
