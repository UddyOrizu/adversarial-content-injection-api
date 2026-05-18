"""
main.py
───────
Adversarial Content Injection API

POST /inject          → Submit content, get job_id back (202 Accepted)
GET  /results/{id}    → Poll job status / collect results
GET  /jobs            → List all jobs (debug)
GET  /health          → Liveness check
"""

from __future__ import annotations

import logging
import os
import uuid
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from job_store import create_job, get_job, list_jobs
from models import InjectRequest, InjectResponse, JobStatus
from pipeline import run_pipeline

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("adversarial_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Validate API key at startup — fail loud rather than silently on first job
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or not api_key.startswith("sk-"):
        logger.error(
            "OPENAI_API_KEY is missing or malformed. "
            "Set it in your .env file before starting the server."
        )
    else:
        logger.info("OPENAI_API_KEY detected ✓")
    logger.info("Adversarial Content Injection API ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Adversarial Content Injection API",
    description=(
        "Tests whether human reviewers actually read AI-generated content by injecting "
        "contextually blended adversarial text.\n\n"
        "**Five injection types:** factual, logical, tonal, fabrication, scope\n\n"
        "**Blend level (1–5):** controls how detectable the injections are — "
        "1=glaring, 5=expert-only subtle\n\n"
        "**Volume (1–5):** total number of injections inserted into the final content\n\n"
        "Jobs run asynchronously. Submit via `POST /inject`, poll via `GET /results/{job_id}`."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# NOTE: For production, replace allow_origins=["*"] with your actual client origin(s).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Routes ───────────────────────────────────────────────────────────────────

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(STATIC_DIR / "index.html")

@app.post(
    "/inject",
    response_model=InjectResponse,
    status_code=202,
    summary="Submit content for adversarial injection",
    responses={
        202: {"description": "Job accepted. Poll /results/{job_id} for status."},
        422: {"description": "Validation error — check content length and field ranges."},
    },
)
async def inject(request: InjectRequest, background_tasks: BackgroundTasks) -> InjectResponse:
    """
    Accepts content and injection parameters. Returns immediately with a `job_id`.

    The injection pipeline runs asynchronously:
    1. Specialist agents run in parallel, each generating candidates for their type.
    2. The orchestrator selects the best candidates and weaves them into the content.
    3. The result is available at `GET /results/{job_id}` once `status == completed`.
    """
    job_id = str(uuid.uuid4())
    await create_job(job_id)

    logger.info(
        "Job %s accepted | blend=%d volume=%d types=%s domain=%s content_len=%d",
        job_id,
        request.blend_level,
        request.volume,
        [t.value for t in request.injection_types] if request.injection_types else "all",
        request.domain_hint or "unspecified",
        len(request.content),
    )

    background_tasks.add_task(
        run_pipeline,
        job_id=job_id,
        content=request.content,
        blend_level=request.blend_level,
        volume=request.volume,
        injection_types=request.injection_types,
        domain_hint=request.domain_hint,
    )

    return InjectResponse(job_id=job_id, status=JobStatus.pending)


@app.get(
    "/results/{job_id}",
    response_model=InjectResponse,
    summary="Get injection job results",
    responses={
        200: {"description": "Job found. Check the `status` field."},
        404: {"description": "Job ID not found."},
    },
)
async def get_results(job_id: str) -> InjectResponse:
    """
    Returns the current state of a job.

    Poll this endpoint until `status` is one of:

    - **completed** — `modified_content` and `manifest` are populated and ready
    - **failed** — something went wrong; see the `error` field for details

    Intermediate states:
    - **pending** — queued, not started yet
    - **running** — specialist and orchestrator agents are working
    """
    job = await get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.get(
    "/jobs",
    response_model=list[InjectResponse],
    summary="List all jobs",
    description="Returns all jobs in the in-memory store. Intended for development and debugging.",
)
async def get_all_jobs() -> list[InjectResponse]:
    jobs = await list_jobs()
    logger.debug("Listed %d jobs", len(jobs))
    return jobs


@app.get(
    "/health",
    summary="Liveness check",
    response_description="Service status and version.",
)
async def health() -> dict:
    jobs = await list_jobs()
    return {
        "status": "ok",
        "version": "1.0.0",
        "job_count": len(jobs),

    }
