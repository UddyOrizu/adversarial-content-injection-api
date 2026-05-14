"""
pipeline.py
───────────
Orchestrates the full injection pipeline for a single job:

  1. Run specialist agents (one per injection_type) concurrently
  2. Collect all typed CandidateItem results into a single pool
  3. Pass pool to the orchestrator → typed OrchestratorOutput
  4. Build typed InjectionRecord manifest + SHA-256 hash
  5. Persist result (or error) to the job store
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid

from agents import CandidateItem, OrchestratorAgent, OrchestratorOutput, SPECIALIST_REGISTRY
from job_store import update_job
from models import InjectionRecord, InjectionType, JobStatus

logger = logging.getLogger(__name__)


async def run_pipeline(
    job_id: str,
    content: str,
    blend_level: int,
    volume: int,
    injection_types: list[InjectionType] | None,
    domain_hint: str | None,
) -> None:
    """
    Background task entry-point. Writes final status (completed or failed)
    to the job store regardless of outcome.
    """
    await update_job(job_id, status=JobStatus.running)
    logger.info(
        "[%s] Pipeline started | blend=%d  volume=%d  types=%s  domain=%s",
        job_id, blend_level, volume,
        [t.value for t in injection_types] if injection_types else "all",
        domain_hint or "unspecified",
    )

    try:
        types_to_run: list[str] = (
            [t.value for t in injection_types]
            if injection_types
            else list(SPECIALIST_REGISTRY.keys())
        )

        # ── 1. Run all specialist agents concurrently ─────────────────────────
        async def run_specialist(injection_type: str) -> list[CandidateItem]:
            agent = SPECIALIST_REGISTRY[injection_type]()
            logger.info("[%s] Specialist '%s' starting…", job_id, injection_type)
            candidates = await asyncio.to_thread(
                agent.generate, content, blend_level, volume, domain_hint
            )
            logger.info(
                "[%s] Specialist '%s' → %d candidates",
                job_id, injection_type, len(candidates),
            )
            return candidates

        specialist_results = await asyncio.gather(
            *[run_specialist(t) for t in types_to_run],
            return_exceptions=True,
        )

        all_candidates: list[CandidateItem] = []
        failed_types: list[str] = []

        for idx, result in enumerate(specialist_results):
            if isinstance(result, Exception):
                failed_types.append(types_to_run[idx])
                logger.warning(
                    "[%s] Specialist '%s' failed: %s",
                    job_id, types_to_run[idx], result,
                )
            else:
                all_candidates.extend(result)

        if failed_types:
            logger.warning(
                "[%s] %d specialist(s) failed: %s. Continuing with %d candidates.",
                job_id, len(failed_types), failed_types, len(all_candidates),
            )

        if not all_candidates:
            raise RuntimeError(
                "All specialist agents returned empty results. "
                "Check ANTHROPIC_API_KEY and agno installation."
            )

        logger.info("[%s] Candidate pool: %d total", job_id, len(all_candidates))

        # ── 2. Orchestrator selects + inserts ─────────────────────────────────
        logger.info("[%s] Orchestrator assembling %d injection(s)…", job_id, volume)
        orchestrator = OrchestratorAgent()
        output: OrchestratorOutput = await asyncio.to_thread(
            orchestrator.assemble, content, all_candidates, volume, blend_level
        )

        if not output.selected:
            logger.warning(
                "[%s] Orchestrator returned no selected injections — "
                "content returned unmodified.", job_id,
            )

        # ── 3. Build typed InjectionRecord manifest ───────────────────────────
        manifest: list[InjectionRecord] = [
            InjectionRecord(
                id=str(uuid.uuid4())[:8],
                injection=item.injection_text,
                type=item.type,
                position_hint=item.position_hint,
                original_segment=item.original_segment,
                error_description=item.error_description,
            )
            for item in output.selected
        ]

        # ── 4. SHA-256 manifest hash ──────────────────────────────────────────
        manifest_hash = hashlib.sha256(
            json.dumps(
                [m.model_dump() for m in manifest],
                sort_keys=True,
            ).encode()
        ).hexdigest()

        logger.info("[%s] Pipeline complete | injections=%d", job_id, len(manifest))

        await update_job(
            job_id,
            status=JobStatus.completed,
            modified_content=output.modified_content,
            manifest=manifest,
            manifest_hash=manifest_hash,
        )

    except Exception as exc:
        logger.exception("[%s] Pipeline failed: %s", job_id, exc)
        await update_job(job_id, status=JobStatus.failed, error=str(exc))
