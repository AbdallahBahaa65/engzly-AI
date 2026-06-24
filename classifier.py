"""
classifier.py
-------------
بياخد title + description + قائمة الكاتيجوريز من الباك
ويرجع أقرب top_k كاتيجوريز باستخدام sentence embeddings.

الـ model: paraphrase-multilingual-MiniLM-L12-v2
  - بتفهم عربي وإنجليزي
  - خفيفة على CPU (~120MB)
  - دقيقة كفاية للـ use case ده
"""

from sentence_transformers import SentenceTransformer, util
from models import ClassifyRequest, ClassifyResponse, CategoryResult
import torch

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    return _model


def classify(req: ClassifyRequest) -> ClassifyResponse:
    
    model = get_model()

    query_text = f"{req.title}. {req.description}".strip()
    query_vec = model.encode(query_text, convert_to_tensor=True)

    candidate_texts = [
        f"{c.name}. {c.description}".strip()
        for c in req.candidates
    ]
    candidate_vecs = model.encode(candidate_texts, convert_to_tensor=True)

    scores = util.cos_sim(query_vec, candidate_vecs)[0]  

    top_k = min(req.top_k, len(req.candidates))
    top_indices = torch.topk(scores, k=top_k).indices.tolist()

    results = [
        CategoryResult(
            categoryId=req.candidates[i].id,
            score=round(float(scores[i]), 4)
        )
        for i in top_indices
    ]

    return ClassifyResponse(results=results)