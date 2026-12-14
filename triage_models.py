"""Day 2: the shape of a valid triage answer. The model must fit this, or the answer is rejected."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Category = Literal["bug", "access_request", "data_fix", "question"]
Priority = Literal["P1", "P2", "P3", "P4"]
Component = Literal["auth", "payments", "reports", "notifications",
                    "mobile_app", "data_pipeline", "admin_portal"]


class TriageResult(BaseModel):
    model_config = ConfigDict(extra="forbid")      # an unknown field is an error, not ignored
    category: Category
    priority: Priority
    priority_reason: str = Field(min_length=5, max_length=150)
    component: Component
