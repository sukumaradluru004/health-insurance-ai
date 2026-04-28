"""
src/models/fraud_detection.py
Unsupervised fraud detection using Isolation Forest, K-Means clustering,
and association rule mining on health insurance claims data.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import logging
import os

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = "models/saved"
os.makedirs(MODEL_DIR, exist_ok=True)


FRAUD_FEATURES = [
    "claim_amount",
    "approved_amount",
    "claim_frequency_30d",
]


class FraudDetectionPipeline:
    """
    End-to-end fraud detection using:
      - Isolation Forest  : anomaly score per claim
      - K-Means           : cluster-based outlier flagging
      - Association Rules : unusual treatment combinations
    """

    def __init__(self, contamination: float = 0.07, n_clusters: int = 5, random_state: int = 42):
        self.contamination  = contamination
        self.n_clusters     = n_clusters
        self.random_state   = random_state
        self.scaler         = StandardScaler()
        self.iso_forest     = IsolationForest(
            contamination=contamination,
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        )
        self.kmeans         = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        self.fitted         = False

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------
    def _preprocess(self, df: pd.DataFrame) -> np.ndarray:
        missing = [c for c in FRAUD_FEATURES if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        X = df[FRAUD_FEATURES].fillna(df[FRAUD_FEATURES].median())
        return self.scaler.fit_transform(X) if not self.fitted else self.scaler.transform(X)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "FraudDetectionPipeline":
        logger.info("Training fraud detection pipeline on %d claims…", len(df))
        X_scaled = self._preprocess(df)

        logger.info("  Fitting Isolation Forest (contamination=%.2f)…", self.contamination)
        self.iso_forest.fit(X_scaled)

        logger.info("  Fitting K-Means (k=%d)…", self.n_clusters)
        self.kmeans.fit(X_scaled)

        # Compute cluster anomaly threshold (mean + 2σ distance to centroid)
        distances          = self._cluster_distances(X_scaled)
        self.cluster_threshold = distances.mean() + 2 * distances.std()
        logger.info("  Cluster anomaly threshold: %.4f", self.cluster_threshold)

        self.fitted = True
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Call .fit() before .predict()")
        X_scaled = self._preprocess(df)

        result = df.copy()
        result["iso_score"]      = self.iso_forest.decision_function(X_scaled)
        result["iso_anomaly"]    = (self.iso_forest.predict(X_scaled) == -1).astype(int)
        result["cluster_label"]  = self.kmeans.predict(X_scaled)
        result["cluster_dist"]   = self._cluster_distances(X_scaled)
        result["cluster_anomaly"]= (result["cluster_dist"] > self.cluster_threshold).astype(int)
        result["fraud_flag"]     = ((result["iso_anomaly"] == 1) | (result["cluster_anomaly"] == 1)).astype(int)
        return result

    def _cluster_distances(self, X_scaled: np.ndarray) -> np.ndarray:
        labels    = self.kmeans.predict(X_scaled)
        centroids = self.kmeans.cluster_centers_
        return np.linalg.norm(X_scaled - centroids[labels], axis=1)

    # ------------------------------------------------------------------
    # Association Rule Mining
    # ------------------------------------------------------------------
    @staticmethod
    def mine_association_rules(
        df: pd.DataFrame,
        item_cols: list,
        min_support: float = 0.02,
        min_confidence: float = 0.5,
    ) -> pd.DataFrame:
        """Discover unusual treatment/procedure combinations."""
        transactions = df[item_cols].astype(str).values.tolist()
        te = TransactionEncoder()
        te_array   = te.fit_transform(transactions)
        basket_df  = pd.DataFrame(te_array, columns=te.columns_)
        frequent   = apriori(basket_df, min_support=min_support, use_colnames=True)
        rules      = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
        rules_sorted = rules.sort_values("lift", ascending=False)
        logger.info("Found %d association rules (min_support=%.2f, min_confidence=%.2f)",
                    len(rules_sorted), min_support, min_confidence)
        return rules_sorted

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def evaluate(self, df_pred: pd.DataFrame, y_true_col: str = "is_fraud") -> dict:
        if y_true_col not in df_pred.columns:
            raise ValueError(f"Column '{y_true_col}' not found in dataframe.")
        y_true = df_pred[y_true_col]
        y_pred = df_pred["fraud_flag"]
        scores = df_pred["iso_score"]

        report = classification_report(y_true, y_pred, output_dict=True)
        auc    = roc_auc_score(y_true, -scores)   # iso_forest score is inverted

        logger.info("Fraud Detection Evaluation:")
        logger.info("  AUC-ROC  : %.4f", auc)
        logger.info("  Precision: %.4f", report["1"]["precision"])
        logger.info("  Recall   : %.4f", report["1"]["recall"])
        logger.info("  F1       : %.4f", report["1"]["f1-score"])
        return {"auc_roc": auc, "report": report}

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------
    def plot_anomalies(self, df_pred: pd.DataFrame, save_path: str = None) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Anomaly score distribution
        axes[0].hist(df_pred["iso_score"], bins=50, color="steelblue", edgecolor="white", alpha=0.8)
        axes[0].axvline(0, color="red", linestyle="--", label="Decision boundary")
        axes[0].set_title("Isolation Forest Anomaly Scores")
        axes[0].set_xlabel("Anomaly Score (lower = more anomalous)")
        axes[0].set_ylabel("Count")
        axes[0].legend()

        # Claim amount vs frequency coloured by fraud flag
        colours = df_pred["fraud_flag"].map({0: "steelblue", 1: "crimson"})
        axes[1].scatter(
            df_pred["claim_frequency_30d"],
            df_pred["claim_amount"],
            c=colours, alpha=0.5, edgecolors="none", s=20,
        )
        axes[1].set_title("Claim Amount vs Frequency (red = flagged)")
        axes[1].set_xlabel("Claim Frequency (30d)")
        axes[1].set_ylabel("Claim Amount ($)")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150)
            logger.info("Plot saved to %s", save_path)
        plt.show()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save(self, path: str = f"{MODEL_DIR}/fraud_model.pkl") -> None:
        joblib.dump(self, path)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str = f"{MODEL_DIR}/fraud_model.pkl") -> "FraudDetectionPipeline":
        model = joblib.load(path)
        logger.info("Model loaded from %s", path)
        return model


# ------------------------------------------------------------------
# Quick demo
# ------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")

    DATA_PATH = "data/synthetic/claims.csv"
    if not os.path.exists(DATA_PATH):
        print("Synthetic data not found. Run: python src/ingestion/generate_synthetic_data.py")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} claims. Fraud rate: {df['is_fraud'].mean():.1%}")

    pipeline = FraudDetectionPipeline(contamination=0.07)
    pipeline.fit(df)

    df_results = pipeline.predict(df)
    metrics    = pipeline.evaluate(df_results)

    print(f"\nFraud flagged: {df_results['fraud_flag'].sum():,} / {len(df_results):,}")
    print(f"AUC-ROC: {metrics['auc_roc']:.4f}")

    pipeline.save()
    print("\nFraud detection pipeline complete.")
