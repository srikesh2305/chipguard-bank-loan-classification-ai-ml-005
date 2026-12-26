"""
CHIPGUARD - Intelligent Bank Personal Loan Classification System
AI-ML-005 | Lasso (L1) vs Ridge (L2) logistic classification with
leak-free SMOTE inside cross-validation folds.

Run from the Source_Code folder:  python src/train.py

Note on model form: plain Lasso()/Ridge() are regressors - they return no
class probability and cross_val_score(..., scoring="roc_auc") yields NaN.
The classification form of the same L1/L2 penalties is logistic regression:
    Lasso (L1): LogisticRegression(alpha=0.01, l1_ratio=1.0, solver="saga")
    Ridge (L2): LogisticRegression(alpha=1.0,  l1_ratio=0.0)
On older scikit-learn (<1.8) the equivalent spelling is
penalty="l1"/"l2" with C = 1/alpha.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import FEATURE_COLUMNS, TARGET, add_ratio_features, normalise_columns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Bank_Personal_Loan_Modelling.csv"
FIG = ROOT / "reports" / "figures"
MODELS = ROOT / "models"
FIG.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("chart:", name)


def make_pipeline(model):
    """StandardScaler -> SMOTE -> classifier. SMOTE only ever sees
    training folds, never validation/test data (leak-free)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(k_neighbors=5, random_state=42)),
        ("model", model),
    ])


def metrics(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_binary": f1_score(y_true, y_pred, average="binary"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def main():
    # ---- 1. Load -------------------------------------------------------
    df = normalise_columns(pd.read_csv(DATA))
    original_shape = list(df.shape)
    print("Shape:", df.shape)
    print("Missing values total:", int(df.isnull().sum().sum()))
    print(df[TARGET].value_counts())
    df = add_ratio_features(df)
    df[TARGET] = df[TARGET].astype(int)

    # ---- 2. EDA charts -------------------------------------------------
    counts = df[TARGET].value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].pie(counts, labels=[f"No\n{counts[0]} (90.4%)", f"Yes\n{counts[1]} (9.6%)"],
                autopct="", colors=["#0f2040", "#f5a623"], startangle=90)
    axes[0].set_title("Personal Loan Acceptance (pie)")
    sns.barplot(x=["No (0)", "Yes (1)"], y=counts.values, ax=axes[1],
                palette=["#0f2040", "#f5a623"])
    axes[1].set_ylabel("Customers")
    axes[1].set_title("Severe class imbalance: 9.6% acceptance")
    save(fig, "01_target_distribution.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col in zip(axes.ravel(), ["Income", "Age", "Education", "CCAvg"]):
        sns.histplot(data=df, x=col, hue=TARGET, kde=True, ax=ax,
                     palette=["#0f2040", "#f5a623"], bins=30)
        ax.set_title(f"{col} by loan status")
    save(fig, "02_feature_distributions.png")

    corr = df[FEATURE_COLUMNS + [TARGET]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlBu_r", ax=ax,
                annot_kws={"size": 7})
    ax.set_title("Correlation Heatmap")
    save(fig, "03_correlation_heatmap.png")

    target_corr = corr[TARGET].drop(TARGET).sort_values()
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#f5a623" if v > 0 else "#0f2040" for v in target_corr]
    ax.barh(target_corr.index, target_corr.values, color=colors)
    ax.set_xlabel("Pearson correlation with Personal_Loan")
    ax.set_title("Feature-vs-Target Correlation")
    save(fig, "04_feature_target_correlation.png")

    # ---- 3. Split (SMOTE is NOT applied here) --------------------------
    X = df[FEATURE_COLUMNS]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train {X_train.shape}, Test {X_test.shape}, "
          f"test acceptance {y_test.mean():.3f}")

    models = {
        "Lasso (L1)": LogisticRegression(alpha=0.01, l1_ratio=1.0,
                                         solver="saga", max_iter=10000),
        "Ridge (L2)": LogisticRegression(alpha=1.0, l1_ratio=0.0,
                                         max_iter=10000),
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    results, fitted = {}, {}

    for name, model in models.items():
        # 3-fold CV: pipeline refit per fold, SMOTE inside training fold only
        cv_roc, train_losses, val_losses = [], [], []
        for tr_idx, va_idx in cv.split(X_train, y_train):
            pipe = make_pipeline(type(model)(**model.get_params()))
            pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            va_prob = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
            tr_prob = pipe.predict_proba(X_train.iloc[tr_idx])[:, 1]
            cv_roc.append(roc_auc_score(y_train.iloc[va_idx], va_prob))
            train_losses.append(log_loss(y_train.iloc[tr_idx], tr_prob))
            val_losses.append(log_loss(y_train.iloc[va_idx], va_prob))

        pipe = make_pipeline(model).fit(X_train, y_train)
        fitted[name] = pipe
        test_prob = pipe.predict_proba(X_test)[:, 1]
        train_prob = pipe.predict_proba(X_train)[:, 1]
        results[name] = {
            "cv_roc_auc_scores": [float(s) for s in cv_roc],
            "cv_roc_auc_mean": float(np.mean(cv_roc)),
            "cv_roc_auc_std": float(np.std(cv_roc)),
            "cv_train_log_loss": [float(v) for v in train_losses],
            "cv_val_log_loss": [float(v) for v in val_losses],
            "train": metrics(y_train, pipe.predict(X_train), train_prob),
            "test": metrics(y_test, pipe.predict(X_test), test_prob),
            "coefficients": {c: float(v) for c, v in
                             zip(FEATURE_COLUMNS, pipe.named_steps["model"].coef_[0])},
        }
        print(f"\n{name}: CV ROC-AUC {np.mean(cv_roc):.4f} +/- {np.std(cv_roc):.4f}")
        print(classification_report(y_test, pipe.predict(X_test),
                                    target_names=["No", "Yes"]))

    # ---- 4. Evaluation charts ------------------------------------------
    names = list(models)
    fig, ax = plt.subplots(figsize=(7, 5))
    accs = [results[n]["test"]["accuracy"] * 100 for n in names]
    bars = ax.bar(names, accs, color=["#7aa2d6", "#0f2040"])
    ax.axhline(90, color="#c0392b", linestyle="--", label="90% minimum")
    ax.set_ylim(0, 100); ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy Comparison (test set)")
    for b, v in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}%", ha="center")
    ax.legend(); save(fig, "05_accuracy_comparison.png")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(names)); w = 0.2
    for i, key in enumerate(["precision", "recall", "f1_binary", "f1_weighted"]):
        vals = [results[n]["test"][key] for n in names]
        ax.bar(x + (i - 1.5) * w, vals, w, label=key.replace("_", " ").title())
    ax.axhline(0.88, color="#c0392b", linestyle="--", label="0.88 F1 reference")
    ax.set_xticks(x, names); ax.set_ylim(0, 1.05); ax.legend(ncol=3, fontsize=9)
    ax.set_title("Precision / Recall / F1 (binary and weighted) - test set")
    save(fig, "06_precision_recall_f1.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, name in zip(axes, names):
        cm = np.array(results[name]["test"]["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Pred No", "Pred Yes"],
                    yticklabels=["Actual No", "Actual Yes"])
        ax.set_title(f"{name} confusion matrix")
    save(fig, "07_confusion_matrices.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, name in zip(axes, names):
        folds = [1, 2, 3]
        ax.plot(folds, results[name]["cv_train_log_loss"], "o-", label="Training log-loss")
        ax.plot(folds, results[name]["cv_val_log_loss"], "s-", label="Validation log-loss")
        ax.set_xticks(folds); ax.set_xlabel("CV fold"); ax.set_title(name); ax.legend()
    axes[0].set_ylabel("Log-loss")
    fig.suptitle("Training vs Validation Loss (log-loss per CV fold)")
    save(fig, "08_loss_curve.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    for name in names:
        prob = fitted[name].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        ax.plot(fpr, tpr, lw=2,
                label=f"{name} (AUC = {results[name]['test']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves - Lasso vs Ridge (test set)"); ax.legend()
    save(fig, "09_roc_curves.png")

    ridge_coef = pd.Series(results["Ridge (L2)"]["coefficients"])
    top10 = ridge_coef.reindex(ridge_coef.abs().sort_values(ascending=False).index).head(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top10.index[::-1], top10.values[::-1],
            color=["#f5a623" if v > 0 else "#0f2040" for v in top10.values[::-1]])
    ax.set_xlabel("Standardised coefficient (Ridge L2)")
    ax.set_title("Feature Importance - Top 10 by |coefficient| (Ridge)")
    save(fig, "10_feature_importance.png")

    # ---- 5. Save models + metrics --------------------------------------
    joblib.dump(fitted["Lasso (L1)"], MODELS / "lasso_pipeline.joblib")
    joblib.dump(fitted["Ridge (L2)"], MODELS / "ridge_pipeline.joblib")
    (MODELS / "feature_columns.json").write_text(json.dumps(FEATURE_COLUMNS, indent=2))
    summary = {
        "dataset": {"shape": original_shape,
                    "missing_values": int(df.isnull().sum().sum()),
                    "acceptance_rate": float(y.mean()),
                    "train_size": len(X_train), "test_size": len(X_test)},
        "models": results,
    }
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved models to", MODELS)
    print("Metrics written to reports/metrics.json")


if __name__ == "__main__":
    main()
