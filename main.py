import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
from lens import explain
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

LOGGER = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).with_name("fake_news_model.joblib")
MODEL_NAME = "LinearSVC"
MAX_LENGTH = 50_000


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    try:
        model = joblib.load(MODEL_PATH)
        if set(model.classes_) != {"FAKE", "REAL"}:
            raise ValueError("Unexpected model classes")
        app.state.model = model
    except Exception:
        LOGGER.exception("Model startup failed")
    yield


app = FastAPI(title="TruthLens", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "TRUTHLENS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin.strip()
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class NewsInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(max_length=MAX_LENGTH)

    @field_validator("text")
    @classmethod
    def reject_blank(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("Enter a headline or article.")
        return text


class Factor(BaseModel):
    term: str
    contribution: float


class Prediction(BaseModel):
    score: float
    coverage: float
    factors: list[Factor]
    warnings: list[str]
    prediction: Literal["FAKE", "REAL"]
    confidence: None = None
    model: str = MODEL_NAME


@app.exception_handler(RequestValidationError)
async def invalid_input(_request: Request, _error: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"detail": "Provide a non-empty text field of up to 50,000 characters."},
    )


@app.get("/api/health")
def health(request: Request):
    return {"status": "ok", "model_ready": request.app.state.model is not None}


@app.post("/api/predict", response_model=Prediction)
def predict(body: NewsInput, request: Request):
    model = request.app.state.model
    if model is None:
        raise HTTPException(503, "The model is currently unavailable.")
    try:
        features = model.named_steps["tfidfvectorizer"].transform([body.text])
        if features.nnz == 0:
            raise HTTPException(
                422,
                "The model did not recognize any terms in this text. Try pasting the full article.",
            )
        label = model.named_steps["linearsvc"].predict(features)[0]
        return Prediction(prediction=str(label), **explain(model, body.text, features))
    except HTTPException:
        raise
    except Exception:
        LOGGER.exception("Prediction failed")
        raise HTTPException(500, "The model could not analyze this text.") from None
