"""
estimator.py
------------
بياخد بيانات المشوار (title, description, category, exemplars)
ويرجع تقدير للـ budget والـ duration.

الـ approach:
  - لو عنده exemplars كافية → KNN (K-Nearest Neighbors) على embeddings
  - لو مفيش exemplars → heuristic بسيط
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from models import EstimateRequest, EstimateResponse, BudgetResult, DurationResult

_model: SentenceTransformer | None = None

MIN_EXEMPLARS_FOR_KNN = 3   


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        from classifier import get_model as _get
        _model = _get()     
    return _model


# ─────────────────────────────────────────────
#  KNN Estimation
# ─────────────────────────────────────────────

def _knn_estimate(req: EstimateRequest) -> EstimateResponse:
    model = get_model()

    query_text = f"{req.title}. {req.description}".strip()
    query_vec = model.encode(query_text)

    exemplar_texts = [
        f"{e.title}. {e.description}".strip()
        for e in req.exemplars
    ]
    exemplar_vecs = model.encode(exemplar_texts)

    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-9)
    ex_norms = exemplar_vecs / (np.linalg.norm(exemplar_vecs, axis=1, keepdims=True) + 1e-9)
    sims = ex_norms @ query_norm  # shape: (n_exemplars,)

    k = min(req.top_k, len(req.exemplars))
    top_idx = np.argsort(sims)[::-1][:k]
    top_sims = sims[top_idx]
    top_exemplars = [req.exemplars[i] for i in top_idx]

    weights = np.maximum(top_sims, 0)  
    w_sum = weights.sum()

    if w_sum < 1e-9:
        weights = np.ones(k) / k        
    else:
        weights = weights / w_sum

    budgets = np.array([e.budget for e in top_exemplars])
    durations = np.array([e.duration_minutes for e in top_exemplars])

    taskers = max(1, req.number_of_taskers_needed)
    expected_budget = float(np.dot(weights, budgets)) * taskers
    expected_duration = float(np.dot(weights, durations))

    confidence = float(np.mean(top_sims.clip(0, 1)))

    return EstimateResponse(
        category_id=req.category_id,
        category_name=req.category_name,
        budget=BudgetResult(
            min=_round5(expected_budget * 0.6),
            expected=_round5(expected_budget),
            max=_round5(expected_budget * 1.8),
            currency=req.currency,
        ),
        duration=DurationResult(
            min_minutes=int(expected_duration * 0.5),
            expected_minutes=int(expected_duration),
            max_minutes=int(expected_duration * 2.0),
        ),
        method="knn",
        sample_size=len(req.exemplars),
        confidence=round(confidence, 3),
        neighbors_used=k,
    )


# ─────────────────────────────────────────────
#  Heuristic Fallback (لو مفيش exemplars)
# ─────────────────────────────────────────────

def _heuristic_estimate(req: EstimateRequest) -> EstimateResponse:
    BASE_BUDGET = 250.0       
    BASE_DURATION = 120      

    taskers = max(1, req.number_of_taskers_needed)
    factor = _complexity_factor(req.description)
    expected_budget = BASE_BUDGET * factor * taskers
    expected_duration = BASE_DURATION * factor

    return EstimateResponse(
        category_id=req.category_id,
        category_name=req.category_name,
        budget=BudgetResult(
            min=_round5(expected_budget * 0.6),
            expected=_round5(expected_budget),
            max=_round5(expected_budget * 1.8),
            currency=req.currency,
        ),
        duration=DurationResult(
            min_minutes=int(expected_duration * 0.5),
            expected_minutes=int(expected_duration),
            max_minutes=int(expected_duration * 2.0),
        ),
        method="heuristic",
        sample_size=0,
        confidence=0.2,
        neighbors_used=0,
    )


# ─────────────────────────────────────────────
#  Main Entry Point
# ─────────────────────────────────────────────

def estimate(req: EstimateRequest) -> EstimateResponse:
    if len(req.exemplars) >= MIN_EXEMPLARS_FOR_KNN:
        return _knn_estimate(req)
    return _heuristic_estimate(req)


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def _complexity_factor(description: str) -> float:
    if not description:
        return 1.0
    words = len(description.split())
    if words < 20:  return 1.0
    if words < 60:  return 1.15
    if words < 120: return 1.30
    return 1.50


def _round5(value: float) -> float:
    return round(round(value / 5) * 5, 2)