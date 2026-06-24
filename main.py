from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models import ClassifyRequest, ClassifyResponse, EstimateRequest, EstimateResponse
import classifier as clf_module
import estimator as est_module

# ─────────────────────────────────────────────
#  Startup
# ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("⏳ Loading AI model...")
    clf_module.get_model()  
    print("✅ Model loaded and ready.")
    yield
    print("👋 Shutting down.")


# ─────────────────────────────────────────────
#  App
# ─────────────────────────────────────────────

app = FastAPI(
    title="Engzly AI Service",
    description="Category Classification + Task Estimation",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
#  Endpoints
# ─────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
   
    if not req.candidates:
        raise HTTPException(status_code=400, detail="candidates list is empty")
    try:
        return clf_module.classify(req)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/estimate", response_model=EstimateResponse)
def estimate(req: EstimateRequest):
   
    try:
        return est_module.estimate(req)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))