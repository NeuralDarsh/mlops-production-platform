# MLOps LLM & Vector Search Observability: Centroid cosine drift, diagonal Fréchet distance, and norm collapse checks

import json
import math
from typing import Any, Dict, List, Optional

class EmbeddingBaselineStats:
    """Stores reference centroid, per-dimension standard deviation, and mean L2 norm."""
    def __init__(self, model_name: str, dim: int, centroid: List[float], std_dev: List[float], mean_norm: float):
        self.model_name = model_name
        self.dim = dim
        self.centroid = centroid
        self.std_dev = std_dev
        self.mean_norm = mean_norm
class EmbeddingDriftAuditor:
    """
    Monitors high-dimensional embedding populations (RAG queries, user/item embeddings)
    for semantic centroid shift, dispersion drift (Fréchet distance), and norm collapse.
    """
    def __init__(
        self,
        max_cosine_drift: float = 0.05,
        max_frechet_distance: float = 0.25,
        max_norm_shift_ratio: float = 0.15
    ):
        self.max_cosine_drift = max_cosine_drift
        self.max_frechet_distance = max_frechet_distance
        self.max_norm_shift_ratio = max_norm_shift_ratio
        self.baselines: Dict[str, EmbeddingBaselineStats] = {}

    @staticmethod
    def _vector_norm(vec: List[float]) -> float:
        return math.sqrt(sum(x * x for x in vec))

    @staticmethod
    def _cosine_distance(v1: List[float], v2: List[float]) -> float:
        dot = sum(a * b for a, b in zip(v1, v2))
        norm1 = math.sqrt(sum(a * a for a in v1))
        norm2 = math.sqrt(sum(b * b for b in v2))
        if norm1 == 0.0 or norm2 == 0.0:
            return 1.0
        cos_sim = max(-1.0, min(1.0, dot / (norm1 * norm2)))
        return 1.0 - cos_sim

    def _compute_population_stats(self, vectors: List[List[float]]) -> Tuple[int, List[float], List[float], float]:
        if not vectors:
            raise ValueError("Embedding vector batch must not be empty.")
        dim = len(vectors[0])
        if dim == 0:
            raise ValueError("Embedding dimension must be greater than 0.")
        for idx, vec in enumerate(vectors):
            if len(vec) != dim:
                raise ValueError(f"Dimension mismatch at vector {idx}: expected {dim}, got {len(vec)}.")

        n = len(vectors)
        centroid = [0.0] * dim
        norms_sum = 0.0

        for vec in vectors:
            norms_sum += self._vector_norm(vec)
            for j in range(dim):
                centroid[j] += vec[j]

        centroid = [c / n for c in centroid]
        mean_norm = norms_sum / n
        variance = [0.0] * dim
        for vec in vectors:
            for j in range(dim):
                diff = vec[j] - centroid[j]
                variance[j] += diff * diff

        std_dev = [math.sqrt(v / n) for v in variance]
        return dim, centroid, std_dev, mean_norm

    def fit_reference(self, space_name: str, reference_vectors: List[List[float]]):
        """Profiles baseline centroid, variance dispersion, and L2 norm from reference embeddings."""
        dim, centroid, std_dev, mean_norm = self._compute_population_stats(reference_vectors)
        self.baselines[space_name] = EmbeddingBaselineStats(
            model_name=space_name,
            dim=dim,
            centroid=centroid,
            std_dev=std_dev,
            mean_norm=mean_norm
        )
        print(
            f"[EMBEDDING BASELINE FITTED] '{space_name}' (dim={dim}, samples={len(reference_vectors)}, "
            f"mean_norm={mean_norm:.4f})."
        )

    def audit_live_embeddings(self, space_name: str, live_vectors: List[List[float]]) -> Dict[str, Any]:
        """Evaluates cosine centroid shift, diagonal Fréchet distance, and norm stability."""
        if space_name not in self.baselines:
            raise KeyError(f"Embedding space '{space_name}' has no fitted baseline.")

        ref = self.baselines[space_name]
        dim, live_centroid, live_std, live_mean_norm = self._compute_population_stats(live_vectors)

        if dim != ref.dim:
            raise ValueError(f"Live embedding dim ({dim}) does not match baseline dim ({ref.dim}).")

        cosine_drift = self._cosine_distance(ref.centroid, live_centroid)
        mean_sq_diff = sum((m1 - m2) ** 2 for m1, m2 in zip(ref.centroid, live_centroid))
        std_sq_diff = sum((s1 - s2) ** 2 for s1, s2 in zip(ref.std_dev, live_std))
        frechet_dist = mean_sq_diff + std_sq_diff

        norm_shift_ratio = (
            abs(live_mean_norm - ref.mean_norm) / ref.mean_norm if ref.mean_norm > 0 else 0.0
        )

        breaches = []
        if cosine_drift > self.max_cosine_drift:
            breaches.append(f"Cosine centroid drift {cosine_drift:.4f} > {self.max_cosine_drift}")
        if frechet_dist > self.max_frechet_distance:
            breaches.append(f"Fréchet distance {frechet_dist:.4f} > {self.max_frechet_distance}")
        if norm_shift_ratio > self.max_norm_shift_ratio:
            breaches.append(f"L2 norm shift {norm_shift_ratio * 100:.1f}% > {self.max_norm_shift_ratio * 100:.1f}%")

        return {
            "space_name": space_name,
            "live_sample_count": len(live_vectors),
            "embedding_dim": dim,
            "cosine_centroid_drift": round(cosine_drift, 5),
            "frechet_embedding_distance": round(frechet_dist, 5),
            "reference_mean_norm": round(ref.mean_norm, 4),
            "live_mean_norm": round(live_mean_norm, 4),
            "norm_shift_pct": round(norm_shift_ratio * 100.0, 2),
            "drift_detected": len(breaches) > 0,
            "alerts": breaches
        }
from typing import Tuple
if __name__ == "__main__":
    print("--- MLOps Vector Observability: Embedding Space Drift Auditor ---\n")

    auditor = EmbeddingDriftAuditor(
        max_cosine_drift=0.04,
        max_frechet_distance=0.15,
        max_norm_shift_ratio=0.12
    )
    print("Step 1: Fitting baseline reference embedding cluster:")
    ref_embeddings = [
        [
            0.80 + ((i % 5) - 2) * 0.02,
            0.70 + ((i % 3) - 1) * 0.02,
            0.20 + ((i % 4) - 1.5) * 0.01,
            0.15,
            0.60 + ((i % 5) - 2) * 0.015,
            0.10,
            0.45,
            0.30
        ]
        for i in range(100)
    ]
    auditor.fit_reference("rag_query_encoder_v3", ref_embeddings)
    print("\nStep 2: Auditing healthy live query embeddings:")
    healthy_live = [
        [
            0.79 + ((i % 5) - 2) * 0.02,
            0.71 + ((i % 3) - 1) * 0.02,
            0.21 + ((i % 4) - 1.5) * 0.01,
            0.14,
            0.61 + ((i % 5) - 2) * 0.015,
            0.11,
            0.44,
            0.31
        ]
        for i in range(60)
    ]
    print(json.dumps(auditor.audit_live_embeddings("rag_query_encoder_v3", healthy_live), indent=2))
    print("\nStep 3: Auditing drifted & norm-degraded live query embeddings:")
    drifted_live = [
        [
            0.10 + ((i % 5) - 2) * 0.03,
            0.15 + ((i % 3) - 1) * 0.03,
            0.85 + ((i % 4) - 1.5) * 0.02,
            0.70,
            0.05,
            0.65,
            0.10,
            0.05
        ]
        for i in range(60)
    ]
    print(json.dumps(auditor.audit_live_embeddings("rag_query_encoder_v3", drifted_live), indent=2))