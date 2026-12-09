"""
Knowli server = web app (for students) + REST API (for the backend developer).

    python server.py                       -> http://127.0.0.1:8000
    uvicorn server:app --host 0.0.0.0 --port 8000

  /            -> redirects to the app
  /app         -> colourful Class 3 app (Gradio)
  /docs        -> interactive API documentation (Swagger)
  /api/...     -> REST API (see README.md)

Environment variables (all optional):
  KNOWLI_API_KEY       if set, /api/predict* needs header  X-API-Key: <value>
  KNOWLI_CORS_ORIGINS  comma separated list, default "*"
  PORT / HOST          default 8000 / 0.0.0.0
"""
import os
from typing import List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, field_validator

from knowli.ml import KnowliService

service = KnowliService.load()
API_KEY = os.getenv("KNOWLI_API_KEY", "").strip()

app = FastAPI(
    title="Knowli Living vs Non-Living AI API",
    version="1.0.0",
    description="Send the name of an object. The AI answers Living or Non-living "
                "with a confidence score and the four clues (grows, needs food, needs water, breathes).",
)

origins = [o.strip() for o in os.getenv("KNOWLI_CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


# ------------------------------- schemas -------------------------------------
class PredictRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100, examples=["Elephant"])

    @field_validator("name")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("name must not be empty")
        return v


class BatchRequest(BaseModel):
    names: List[str] = Field(..., min_length=1, max_length=100, examples=[["Elephant", "Stone"]])


class Clues(BaseModel):
    grows: bool
    needs_food: bool
    needs_water: bool
    breathes: bool


class PredictResponse(BaseModel):
    name: str
    label: str = Field(..., description="'Living' or 'Non-living'")
    is_living: bool
    confidence: float = Field(..., description="0..1 confidence in the label (1.0 for words from the dataset)")
    probability_living: float = Field(..., description="Raw model probability of 'Living'")
    source: str = Field(..., description="'dataset' = word was in the training data, 'model' = AI guess")
    uncertain: bool = Field(..., description="true when the AI is not sure (confidence below 0.65)")
    clues: Clues
    message: str


class BatchResponse(BaseModel):
    count: int
    results: List[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    backend: str
    rows: int
    test_accuracy: Optional[float] = None
    test_f1_living: Optional[float] = None
    cv_accuracy: Optional[float] = None
    trained_at: Optional[str] = None
    ui_enabled: bool


def check_key(x_api_key: Optional[str] = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


# ------------------------------- routes --------------------------------------
UI_ENABLED = False


@app.get("/api/health", response_model=HealthResponse, tags=["system"])
def health():
    info = service.info
    return HealthResponse(
        status="ok", backend=service.backend, rows=int(info.get("rows", len(service.known))),
        test_accuracy=info.get("test_accuracy"), test_f1_living=info.get("test_f1_living"),
        cv_accuracy=info.get("cv_accuracy"), trained_at=info.get("trained_at"), ui_enabled=UI_ENABLED)


@app.post("/api/predict", response_model=PredictResponse, tags=["predict"],
          dependencies=[Depends(check_key)])
def predict(req: PredictRequest):
    return service.predict(req.name)


@app.get("/api/predict", response_model=PredictResponse, tags=["predict"],
         dependencies=[Depends(check_key)])
def predict_get(name: str = Query(..., min_length=1, max_length=100, examples=["Elephant"])):
    name = name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="name must not be empty")
    return service.predict(name)


@app.post("/api/predict/batch", response_model=BatchResponse, tags=["predict"],
          dependencies=[Depends(check_key)])
def predict_batch(req: BatchRequest):
    names = [n.strip() for n in req.names]
    if any(not n or len(n) > 100 for n in names):
        raise HTTPException(status_code=400, detail="every name must be 1-100 characters")
    results = [service.predict(n) for n in names]
    return BatchResponse(count=len(results), results=results)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/app" if UI_ENABLED else "/docs")


# ------------------------------- web app -------------------------------------
try:
    import gradio as gr
    from knowli.ui import build_demo

    app = gr.mount_gradio_app(app, build_demo(service), path="/app")
    UI_ENABLED = True
except ImportError:
    print("Gradio is not installed - serving the API only.")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))
