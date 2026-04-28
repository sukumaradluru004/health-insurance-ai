"""
src/models/claim_approval.py
Supervised learning pipeline for claim approval prediction and risk scoring.
Models: Logistic Regression, Random Forest, Gradient Boosting, XGBoost
"""

import pandas as pd
import numpy as np
from sklearn.linear_model      import LogisticRegression
from sklearn.ensemble          import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection   import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing     import StandardScaler, LabelEncoder
from sklearn.pipeline          import Pipeline
from sklearn.metrics           import (
    classification_report, roc_auc_score,
    confusion_matrix, RocCurveDisplay,
)
from sklearn.calibration        import CalibratedClassifierCV
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
import joblib, logging, os

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = "models/saved"
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURES = [
    "age", "bmi", "smoker", "chronic_conditions",
    "prior_rejections", "member_since_years", "risk_score",
]
TARGET = "high_risk_flag"


def load_and_prepare(path: str = "data/synthetic/members.csv") -> tuple:
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X = df[FEATURES].fillna(df[FEATURES].median())
    y = df[TARGET]
    logger.info("Dataset: %d rows | class balance: %s", len(df), y.value_counts().to_dict())
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def build_models() -> dict:
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    CalibratedClassifierCV(
                LogisticRegression(max_iter=500, class_weight="balanced"), cv=5
            )),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced",
            random_state=42, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            subsample=0.8, random_state=42,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=9,          # adjust for class imbalance
            eval_metric="auc", random_state=42, n_jobs=-1,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1,
        ),
    }


def train_and_evaluate(X_train, X_test, y_train, y_test) -> dict:
    models  = build_models()
    results = {}

    for name, model in models.items():
        logger.info("Training: %s", name)
        model.fit(X_train, y_train)
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        auc     = roc_auc_score(y_test, y_proba)
        report  = classification_report(y_test, y_pred, output_dict=True)

        results[name] = {
            "model"    : model,
            "auc_roc"  : auc,
            "precision": report["1"]["precision"],
            "recall"   : report["1"]["recall"],
            "f1"       : report["1"]["f1-score"],
            "y_proba"  : y_proba,
        }
        logger.info(
            "  AUC=%.4f | Precision=%.4f | Recall=%.4f | F1=%.4f",
            auc, results[name]["precision"], results[name]["recall"], results[name]["f1"],
        )

    return results


def plot_roc_curves(results: dict, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, res in results.items():
        RocCurveDisplay.from_predictions(
            y_test, res["y_proba"], name=f"{name} (AUC={res['auc_roc']:.3f})", ax=ax
        )
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_title("ROC Curves — Claim Approval Models")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig("models/saved/roc_curves.png", dpi=150)
    plt.show()
    logger.info("ROC curves saved.")


def plot_feature_importance(model, feature_names: list, model_name: str = "XGBoost") -> None:
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "named_steps"):
        importances = model.named_steps["clf"].base_estimator.coef_[0]
    else:
        logger.warning("Cannot extract feature importances for %s", model_name)
        return

    idx = np.argsort(importances)[::-1]
    plt.figure(figsize=(8, 5))
    plt.bar(range(len(feature_names)), importances[idx], color="steelblue", edgecolor="white")
    plt.xticks(range(len(feature_names)), [feature_names[i] for i in idx], rotation=35, ha="right")
    plt.title(f"Feature Importances — {model_name}")
    plt.tight_layout()
    plt.savefig(f"models/saved/feature_importance_{model_name.replace(' ', '_')}.png", dpi=150)
    plt.show()


def save_best_model(results: dict) -> None:
    best_name  = max(results, key=lambda k: results[k]["auc_roc"])
    best_model = results[best_name]["model"]
    path       = f"{MODEL_DIR}/claim_approval_best.pkl"
    joblib.dump({"model": best_model, "name": best_name, "features": FEATURES}, path)
    logger.info("Best model (%s, AUC=%.4f) saved to %s",
                best_name, results[best_name]["auc_roc"], path)
    return best_name


def print_summary(results: dict) -> None:
    print("\n" + "="*60)
    print(f"{'Model':<25} {'AUC':>7} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-"*60)
    for name, res in sorted(results.items(), key=lambda x: -x[1]["auc_roc"]):
        print(f"{name:<25} {res['auc_roc']:>7.4f} {res['precision']:>10.4f} "
              f"{res['recall']:>8.4f} {res['f1']:>8.4f}")
    print("="*60)


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_prepare()
    results = train_and_evaluate(X_train, X_test, y_train, y_test)
    print_summary(results)
    plot_roc_curves(results, X_test, y_test)
    xgb_model = results["XGBoost"]["model"]
    plot_feature_importance(xgb_model, FEATURES, "XGBoost")
    best = save_best_model(results)
    print(f"\nBest model: {best}")
