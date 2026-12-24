"""Workflow Scheduler (v1.0.0) for NEXORA-AI-STUDIO.

Schedules recurring, delayed, or one-shot workflows against WorkflowEngine,
supporting cron-like interval triggers, enable/disable toggles, run history,
and optional background daemon execution.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from core.workflow_engine import WorkflowEngine, WorkflowRunRecord, workflow_engine
from utils.exceptions import NotFoundError, ValidationError
from utils.helpers import generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)


def _parse_iso_to_epoch(value: str) -> float:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _epoch_to_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


@dataclass
class ScheduledJob:
    """Represents a scheduled workflow job."""

    job_id: str
    name: str
    workflow_name: str
    goal: str
    project_id: str = "the_abyssent"
    interval_seconds: Optional[int] = None  # None = one-shot
    enabled: bool = True
    constraints: List[str] = field(default_factory=list)
    character_age_mode: Optional[str] = None
    budget_usd: Optional[float] = None
    next_run_at: str = field(default_factory=utc_now_iso)
    last_run_at: Optional[str] = None
    last_run_id: Optional[str] = None
    last_status: Optional[str] = None
    run_count: int = 0
    failure_count: int = 0
    max_runs: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "name": self.name,
            "workflow_name": self.workflow_name,
            "goal": self.goal,
            "project_id": self.project_id,
            "interval_seconds": self.interval_seconds,
            "enabled": self.enabled,
            "constraints": list(self.constraints),
            "character_age_mode": self.character_age_mode,
            "budget_usd": self.budget_usd,
            "next_run_at": self.next_run_at,
            "last_run_at": self.last_run_at,
            "last_run_id": self.last_run_id,
            "last_status": self.last_status,
            "run_count": self.run_count,
            "failure_count": self.failure_count,
            "max_runs": self.max_runs,
            "metadata": dict(self.metadata),
        }


class WorkflowScheduler:
    """Thread-safe scheduler for WorkflowEngine jobs with optional daemon loop."""

    VERSION = "1.0.0"

    def __init__(
        self,
        engine: WorkflowEngine = workflow_engine,
        on_job_complete: Optional[Callable[[ScheduledJob, WorkflowRunRecord], None]] = None,
    ) -> None:
        self.engine = engine
        self._on_job_complete = on_job_complete
        self._lock = threading.RLock()
        self._jobs: Dict[str, ScheduledJob] = {}
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def register_job(
        self,
        name: str,
        workflow_name: str,
        goal: str,
        project_id: str = "the_abyssent",
        interval_seconds: Optional[int] = None,
        delay_seconds: int = 0,
        constraints: Optional[List[str]] = None,
        character_age_mode: Optional[str] = None,
        budget_usd: Optional[float] = None,
        max_runs: Optional[int] = None,
        enabled: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ScheduledJob:
        """Register a one-shot or recurring workflow job."""
        if not name or not name.strip():
            raise ValidationError("Job name cannot be empty.")
        if not goal or not goal.strip():
            raise ValidationError("Job goal cannot be empty.")
        if interval_seconds is not None and int(interval_seconds) <= 0:
            raise ValidationError("interval_seconds must be > 0 when provided.")

        # Validate workflow exists upfront
        self.engine.get_workflow(workflow_name)

        now_epoch = time.time() + max(0, int(delay_seconds))
        job = ScheduledJob(
            job_id=generate_id("sched"),
            name=name.strip(),
            workflow_name=workflow_name,
            goal=goal.strip(),
            project_id=project_id,
            interval_seconds=int(interval_seconds) if interval_seconds is not None else None,
            enabled=bool(enabled),
            constraints=list(constraints or []),
            character_age_mode=character_age_mode,
            budget_usd=budget_usd,
            next_run_at=_epoch_to_iso(now_epoch),
            max_runs=max_runs,
            metadata=dict(metadata or {}),
        )
        with self._lock:
            self._jobs[job.job_id] = job
        logger.info(
            f"WorkflowScheduler registered job_id={job.job_id} name={job.name} "
            f"workflow={workflow_name} interval={interval_seconds}"
        )
        return job

    def get_job(self, job_id: str) -> ScheduledJob:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise NotFoundError(f"Scheduled job '{job_id}' not found.")
            return job

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [j.to_dict() for j in self._jobs.values()]

    def set_enabled(self, job_id: str, enabled: bool) -> ScheduledJob:
        with self._lock:
            job = self.get_job(job_id)
            job.enabled = bool(enabled)
            return job

    def remove_job(self, job_id: str) -> bool:
        with self._lock:
            return self._jobs.pop(job_id, None) is not None

    def due_jobs(self, now_epoch: Optional[float] = None) -> List[ScheduledJob]:
        """Return enabled jobs whose next_run_at has arrived."""
        ref = time.time() if now_epoch is None else float(now_epoch)
        with self._lock:
            due: List[ScheduledJob] = []
            for job in self._jobs.values():
                if not job.enabled:
                    continue
                if job.max_runs is not None and job.run_count >= job.max_runs:
                    continue
                if _parse_iso_to_epoch(job.next_run_at) <= ref:
                    due.append(job)
            return due

    def run_job_now(self, job_id: str) -> WorkflowRunRecord:
        """Execute a scheduled job immediately and update its schedule state."""
        job = self.get_job(job_id)
        now_epoch = time.time()
        job.last_run_at = _epoch_to_iso(now_epoch)
        job.run_count += 1

        try:
            record = self.engine.run_workflow(
                workflow_name=job.workflow_name,
                goal=job.goal,
                project_id=job.project_id,
                constraints=job.constraints,
                character_age_mode=job.character_age_mode,
                budget_usd=job.budget_usd,
            )
            job.last_run_id = record.run_id
            job.last_status = record.status
            if record.status == "failed":
                job.failure_count += 1

            if self._on_job_complete is not None:
                try:
                    self._on_job_complete(job, record)
                except Exception as cb_exc:
                    logger.warning(f"Scheduler callback failed for job={job.job_id}: {cb_exc}")
            return record
        except Exception as exc:
            job.failure_count += 1
            job.last_status = "failed"
            logger.error(f"Scheduled job failed job_id={job.job_id}: {exc}")
            raise
        finally:
            with self._lock:
                if job.interval_seconds is not None:
                    job.next_run_at = _epoch_to_iso(time.time() + job.interval_seconds)
                else:
                    job.enabled = False
                if job.max_runs is not None and job.run_count >= job.max_runs:
                    job.enabled = False

    def tick(self, now_epoch: Optional[float] = None) -> List[WorkflowRunRecord]:
        """Run all currently due jobs once and return their run records."""
        records: List[WorkflowRunRecord] = []
        for job in self.due_jobs(now_epoch=now_epoch):
            try:
                records.append(self.run_job_now(job.job_id))
            except Exception:
                continue
        return records

    def start_background(self, poll_interval_seconds: float = 5.0) -> None:
        """Start a non-blocking daemon thread that periodically calls tick()."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        interval = max(0.5, float(poll_interval_seconds))

        def _loop() -> None:
            logger.info(f"WorkflowScheduler background loop started (poll={interval}s).")
            while not self._stop_event.is_set():
                try:
                    self.tick()
                except Exception as exc:
                    logger.error(f"WorkflowScheduler tick error: {exc}")
                self._stop_event.wait(interval)
            logger.info("WorkflowScheduler background loop stopped.")

        self._thread = threading.Thread(target=_loop, name="nexora-scheduler", daemon=True)
        self._thread.start()

    def stop_background(self, timeout_seconds: float = 5.0) -> None:
        """Stop the background scheduler thread gracefully."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=max(0.1, float(timeout_seconds)))
        self._thread = None


# Default shared WorkflowScheduler instance
workflow_scheduler = WorkflowScheduler()
