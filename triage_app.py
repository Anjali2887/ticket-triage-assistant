"""Day 2: POST /triage.  Run:  uvicorn triage_app:app --reload   then open /docs"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from similar import find_similar
from triage import triage as run_triage
from llm_client import LLMError
from triage_models import Category, Component, Priority

app = FastAPI(title="Ticket triage", description="Learning project on fictional tickets.")


class TriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=2000)


class Similar(BaseModel):
    ticket_id: str
    title: str
    score: float


class TriageResponse(BaseModel):
    category: Category | None
    priority: Priority | None
    priority_reason: str | None
    component: Component | None
    similar: list[Similar]
    needs_human: bool


@app.post("/triage", response_model=TriageResponse)
def post_triage(request: TriageRequest) -> dict:
    try:
        result = run_triage(request.title, request.body)
        result["similar"] = find_similar(request.title, request.body)   # from embeddings, not from the model
        return result
    except LLMError:
        raise HTTPException(status_code=503, detail="The model is busy. Please try again shortly.")
