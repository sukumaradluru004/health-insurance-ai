"""
src/models/recommendation_engine.py
Personalised insurance plan recommendation engine using:
  - Collaborative Filtering (user-item matrix)
  - KNN-based similarity
  - Real-time scoring API integration
"""

import pandas as pd
import numpy as np
from sklearn.neighbors          import NearestNeighbors
from sklearn.preprocessing      import LabelEncoder, MinMaxScaler
from sklearn.metrics.pairwise   import cosine_similarity
from scipy.sparse               import csr_matrix
import joblib, logging, os

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = "models/saved"
os.makedirs(MODEL_DIR, exist_ok=True)

PLANS = ["Bronze", "Silver", "Gold", "Platinum"]

MEMBER_FEATURES = ["age_group", "income_band", "chronic_conditions_bucket"]


class CollaborativeFilteringEngine:
    """
    User-based collaborative filtering using a member × plan interaction matrix.
    Recommends plans similar members have rated highly.
    """

    def __init__(self, n_neighbors: int = 10, metric: str = "cosine"):
        self.n_neighbors = n_neighbors
        self.metric      = metric
        self.knn         = NearestNeighbors(n_neighbors=n_neighbors + 1, metric=metric, algorithm="brute")
        self.user_matrix = None
        self.user_ids    = None
        self.plan_cols   = None

    def _build_matrix(self, df: pd.DataFrame) -> csr_matrix:
        """Pivot member × plan → rating matrix."""
        pivot = df.pivot_table(
            index="member_id", columns="plan_purchased", values="rating",
            aggfunc="mean", fill_value=0,
        )
        self.user_ids  = pivot.index.tolist()
        self.plan_cols = pivot.columns.tolist()
        logger.info("User-item matrix: %d members × %d plans", *pivot.shape)
        return csr_matrix(pivot.values)

    def fit(self, df: pd.DataFrame) -> "CollaborativeFilteringEngine":
        logger.info("Building collaborative filtering model…")
        self.user_matrix = self._build_matrix(df)
        self.knn.fit(self.user_matrix)
        logger.info("KNN fitted (k=%d, metric=%s).", self.n_neighbors, self.metric)
        return self

    def recommend(self, member_id: str, top_n: int = 3) -> list[dict]:
        """Return top_n plan recommendations for a given member."""
        if member_id not in self.user_ids:
            logger.warning("Member %s not found. Returning popular plans.", member_id)
            return [{"plan": p, "score": 1.0 / (i + 1)} for i, p in enumerate(PLANS[:top_n])]

        idx     = self.user_ids.index(member_id)
        vector  = self.user_matrix[idx]
        dists, indices = self.knn.kneighbors(vector, return_distance=True)

        # Exclude the member themselves (first result)
        neighbor_indices = indices.flatten()[1:]
        neighbor_weights = 1 / (dists.flatten()[1:] + 1e-9)

        # Weighted plan scores from neighbours
        plan_scores = {}
        for ni, w in zip(neighbor_indices, neighbor_weights):
            neighbor_vec = self.user_matrix[ni].toarray().flatten()
            for j, plan in enumerate(self.plan_cols):
                plan_scores[plan] = plan_scores.get(plan, 0) + neighbor_vec[j] * w

        sorted_plans = sorted(plan_scores.items(), key=lambda x: -x[1])
        return [{"plan": p, "score": round(s, 4)} for p, s in sorted_plans[:top_n]]


class ContentBasedEngine:
    """
    Content-based filtering using member demographic features
    and plan attribute similarity.
    """

    PLAN_ATTRIBUTES = {
        "Bronze"  : {"premium": 0.2, "coverage": 0.4, "deductible": 0.9, "max_benefit": 0.3},
        "Silver"  : {"premium": 0.4, "coverage": 0.6, "deductible": 0.6, "max_benefit": 0.5},
        "Gold"    : {"premium": 0.7, "coverage": 0.8, "deductible": 0.3, "max_benefit": 0.8},
        "Platinum": {"premium": 1.0, "coverage": 1.0, "deductible": 0.1, "max_benefit": 1.0},
    }

    def __init__(self):
        self.scaler    = MinMaxScaler()
        self.fitted    = False

    def _member_vector(self, member: dict) -> np.ndarray:
        """Convert member profile to a normalised feature vector."""
        age_map  = {"18-30": 0.2, "31-45": 0.5, "46-60": 0.75, "60+": 1.0}
        inc_map  = {"Low": 0.2, "Medium": 0.5, "High": 1.0}
        return np.array([
            age_map.get(member.get("age_group", "31-45"), 0.5),
            inc_map.get(member.get("income_band", "Medium"), 0.5),
            min(member.get("chronic_conditions", 0) / 5.0, 1.0),
            member.get("smoker", 0),
        ])

    def _plan_vector(self, plan_name: str) -> np.ndarray:
        attrs = self.PLAN_ATTRIBUTES[plan_name]
        return np.array(list(attrs.values()))

    def recommend(self, member: dict, top_n: int = 3) -> list[dict]:
        mv     = self._member_vector(member)
        scores = {}
        for plan in PLANS:
            pv = self._plan_vector(plan)
            # Higher income + age → premium plans; higher risk → comprehensive coverage
            score = (
                mv[1] * pv[1]          # income × coverage
                + mv[0] * pv[2]        # age × deductible affinity (older = lower deductible)
                + mv[2] * pv[1]        # chronic conditions → prefer high coverage
            )
            scores[plan] = round(float(score), 4)

        sorted_plans = sorted(scores.items(), key=lambda x: -x[1])
        return [{"plan": p, "score": s} for p, s in sorted_plans[:top_n]]


class HybridRecommendationEngine:
    """
    Combines collaborative filtering (CF) and content-based (CB) scores
    with configurable weighting.
    """

    def __init__(self, cf_weight: float = 0.6, cb_weight: float = 0.4):
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
        self.cf_engine = CollaborativeFilteringEngine()
        self.cb_engine = ContentBasedEngine()

    def fit(self, interactions_df: pd.DataFrame) -> "HybridRecommendationEngine":
        self.cf_engine.fit(interactions_df)
        return self

    def recommend(self, member_id: str, member_profile: dict, top_n: int = 3) -> list[dict]:
        cf_recs = {r["plan"]: r["score"] for r in self.cf_engine.recommend(member_id, top_n=4)}
        cb_recs = {r["plan"]: r["score"] for r in self.cb_engine.recommend(member_profile, top_n=4)}

        # Normalise each set
        def normalise(d):
            total = sum(d.values()) or 1
            return {k: v / total for k, v in d.items()}

        cf_norm = normalise(cf_recs)
        cb_norm = normalise(cb_recs)

        all_plans = set(cf_norm) | set(cb_norm)
        hybrid = {
            plan: self.cf_weight * cf_norm.get(plan, 0) + self.cb_weight * cb_norm.get(plan, 0)
            for plan in all_plans
        }

        sorted_recs = sorted(hybrid.items(), key=lambda x: -x[1])
        return [{"plan": p, "score": round(s, 4)} for p, s in sorted_recs[:top_n]]

    def save(self, path: str = f"{MODEL_DIR}/recommendation_engine.pkl") -> None:
        joblib.dump(self, path)
        logger.info("Recommendation engine saved to %s", path)

    @classmethod
    def load(cls, path: str = f"{MODEL_DIR}/recommendation_engine.pkl") -> "HybridRecommendationEngine":
        return joblib.load(path)


# ------------------------------------------------------------------
# Quick demo
# ------------------------------------------------------------------
if __name__ == "__main__":
    DATA_PATH = "data/synthetic/recommendations.csv"
    if not os.path.exists(DATA_PATH):
        print("Run: python src/ingestion/generate_synthetic_data.py")
        exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} interaction records.")

    engine = HybridRecommendationEngine(cf_weight=0.6, cb_weight=0.4)
    engine.fit(df)

    sample_member = {
        "age_group"          : "46-60",
        "income_band"        : "Medium",
        "chronic_conditions" : 2,
        "smoker"             : 0,
    }
    sample_id = df["member_id"].iloc[0]

    recs = engine.recommend(sample_id, sample_member, top_n=3)
    print(f"\nTop recommendations for member {sample_id}:")
    for i, r in enumerate(recs, 1):
        print(f"  {i}. {r['plan']:10s}  (score: {r['score']:.4f})")

    engine.save()
    print("\nRecommendation engine saved.")
