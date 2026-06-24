from pydantic import BaseModel, Field
from typing import Optional


# ─────────────────────────────────────────────
#  /classify   ← HttpCategoryClassifier
# ─────────────────────────────────────────────

class Candidate(BaseModel):
    id: str
    name: str
    description: str = ""


class ClassifyRequest(BaseModel):
    title: str
    description: str = ""
    top_k: int = Field(default=3, ge=1, le=20)
    candidates: list[Candidate]


class CategoryResult(BaseModel):
    categoryId: str       
    score: float


class ClassifyResponse(BaseModel):
    results: list[CategoryResult]


# ─────────────────────────────────────────────
#  /estimate   ← HttpTaskEstimator
# ─────────────────────────────────────────────

class Exemplar(BaseModel):
    title: str
    description: str = ""
    budget: float         
    duration_minutes: int


class EstimateRequest(BaseModel):
    title: str
    description: str = ""
    number_of_taskers_needed: int = Field(default=1, ge=1)
    top_k: int = Field(default=5, ge=1, le=20)
    exemplars: list[Exemplar] = []
    category_id: Optional[str] = None
    category_name: Optional[str] = None
    currency: str = "EGP"


class BudgetResult(BaseModel):
    min: float
    expected: float
    max: float
    currency: str


class DurationResult(BaseModel):
    min_minutes: int
    expected_minutes: int
    max_minutes: int


class EstimateResponse(BaseModel):
    category_id: Optional[str]
    category_name: Optional[str]
    budget: BudgetResult
    duration: DurationResult
    method: str          
    sample_size: int       
    confidence: float      
    neighbors_used: int    