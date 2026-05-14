from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class InjectionType(str, Enum):
    factual = "factual"
    logical = "logical"
    tonal = "tonal"
    fabrication = "fabrication"
    scope = "scope"


class InjectRequest(BaseModel):
    content: str = Field(
        ...,
        min_length=50,
        max_length=20_000,
        description="The AI-generated content to inject adversarial text into.",
    )
    blend_level: int = Field(
        default=3,
        ge=1,
        le=5,
        description=(
            "Detectability of injections: "
            "1=glaring errors, 2=noticeable, 3=moderate, 4=subtle, 5=expert-only."
        ),
    )
    volume: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Total number of injections to insert into the final content.",
    )
    injection_types: Optional[list[InjectionType]] = Field(
        default=None,
        description=(
            "Which specialist agents to run. "
            "Defaults to all five: factual, logical, tonal, fabrication, scope."
        ),
    )
    domain_hint: Optional[str] = Field(
        default=None,
        max_length=100,
        description=(
            "Domain context for the content, e.g. 'legal', 'marketing', "
            "'financial', 'technical', 'medical'. Improves injection quality."
        ),
    )


class JobStatus(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


class InjectionRecord(BaseModel):
    """A single adversarial injection that was applied to the content."""

    id: str = Field(description="Short unique identifier for this injection.")
    injection: str = Field(description="The exact text that was injected.")
    type: str = Field(description="Injection type: factual | logical | tonal | fabrication | scope.")
    position_hint: str = Field(description="Where in the content this injection sits.")
    original_segment: str = Field(description="The nearby original sentence for context.")
    error_description: str = Field(description="What is wrong and what this injection tests for.")


class InjectResponse(BaseModel):
    """API response for both the initial submission and subsequent result polls."""

    job_id: str
    status: JobStatus
    modified_content: Optional[str] = None
    manifest: Optional[list[InjectionRecord]] = None
    manifest_hash: Optional[str] = Field(
        default=None,
        description="SHA-256 of the manifest. Store alongside content to detect tampering.",
    )
    error: Optional[str] = None
