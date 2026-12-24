"""CLI & Service Entrypoint (main.py) for NEXORA-AI-STUDIO.

Provides command-line workflows for health checks, prompt execution,
execution planning, workflow runs, self-correction audits, and optional
Streamlit launcher integration with graceful shutdown handling.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from typing import Any, List, Optional

from core.context_manager import context_manager
from core.omni_engine import DEFAULT_FORBIDDEN_CANON_TERMS, OmniRequest, omni_engine
from core.self_correction import CorrectionRequest, self_correction_engine
from core.system_controller import system_controller
from utils.logger import get_logger

logger = get_logger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nexora-main",
        description="NEXORA-AI-STUDIO CLI & lifecycle entrypoint.",
    )
    subparsers = parser.add_subparsers(dest="command", required=False)

    # health
    subparsers.add_parser("health", help="Print system health and telemetry JSON.")

    # run
    run_p = subparsers.add_parser("run", help="Execute a prompt via OmniEngine.")
    run_p.add_argument("prompt", help="Prompt text to execute.")
    run_p.add_argument("--task-type", default="story", help="Task route (story, script, panel, visual, quality).")
    run_p.add_argument("--project-id", default="the_abyssent", help="Project identifier.")
    run_p.add_argument("--age-mode", default="kael_45", choices=["kael_45", "kael_20"], help="Kael age mode.")
    run_p.add_argument("--provider", default=None, help="Optional provider override.")
    run_p.add_argument("--budget-usd", type=float, default=0.01, help="Budget cap in USD.")
    run_p.add_argument("--no-canon", action="store_true", help="Disable canon enforcement.")
    run_p.add_argument("--extra-forbidden", default="", help="Comma-separated extra forbidden terms.")

    # plan
    plan_p = subparsers.add_parser("plan", help="Create an execution plan.")
    plan_p.add_argument("goal", help="Goal to decompose into steps.")
    plan_p.add_argument("--template", default="manhwa_chapter", help="Plan template name.")
    plan_p.add_argument("--project-id", default="the_abyssent", help="Project identifier.")
    plan_p.add_argument("--age-mode", default="kael_45", help="Kael age mode.")
    plan_p.add_argument("--budget-usd", type=float, default=None, help="Optional budget cap in USD.")

    # workflow
    wf_p = subparsers.add_parser("workflow", help="Run a registered WorkflowEngine pipeline.")
    wf_p.add_argument("workflow_name", help="Workflow name (e.g., abyssent_chapter, shorts_reel_pipeline).")
    wf_p.add_argument("goal", help="Workflow goal.")
    wf_p.add_argument("--project-id", default="the_abyssent", help="Project identifier.")
    wf_p.add_argument("--age-mode", default="kael_45", help="Kael age mode.")
    wf_p.add_argument("--budget-usd", type=float, default=None, help="Optional budget cap in USD.")

    # audit
    aud_p = subparsers.add_parser("audit", help="Run SelfCorrectionEngine on text.")
    aud_p.add_argument("text", help="Text to audit and repair.")
    aud_p.add_argument("--task-type", default="story", help="Task type.")
    aud_p.add_argument("--project-id", default="the_abyssent", help="Project identifier.")
    aud_p.add_argument("--max-passes", type=int, default=2, help="Maximum repair passes.")

    # ui
    ui_p = subparsers.add_parser("ui", help="Launch the Streamlit workbench (app.py).")
    ui_p.add_argument("--port", type=int, default=8501, help="Streamlit server port.")
    ui_p.add_argument("--host", default="0.0.0.0", help="Streamlit bind address.")

    return parser


def dispatch_command(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute a parsed CLI command and return a JSON-serializable payload."""
    cmd = args.command or "health"

    if cmd == "health":
        return system_controller.health_check()

    if cmd == "run":
        enforce_canon = not bool(args.no_canon)
        extra_terms = [t.strip() for t in (args.extra_forbidden or "").split(",") if t.strip()]
        context: dict[str, Any] = {}
        if extra_terms:
            context["forbidden_terms"] = extra_terms

        with context_manager.context_scope(
            name=f"cli_{args.task_type}",
            scope_key=args.project_id,
            project_id=args.project_id,
            character_age_mode=args.age_mode,
            enforce_canon=enforce_canon,
        ):
            assembled = context_manager.assemble_prompt(args.prompt, scope_key=args.project_id)
            res = omni_engine.run(
                OmniRequest(
                    prompt=assembled,
                    task_type=args.task_type,
                    project_id=args.project_id,
                    provider=args.provider,
                    budget_usd=args.budget_usd,
                    enforce_canon=enforce_canon,
                    character_age_mode=args.age_mode,
                    context=context,
                )
            )
            return res.to_dict()

    if cmd == "plan":
        plan = system_controller.create_plan(
            goal=args.goal,
            template=args.template,
            project_id=args.project_id,
            character_age_mode=args.age_mode,
            budget_usd=args.budget_usd,
        )
        return plan.to_dict()

    if cmd == "workflow":
        rec = system_controller.run_workflow(
            workflow_name=args.workflow_name,
            goal=args.goal,
            project_id=args.project_id,
            character_age_mode=args.age_mode,
            budget_usd=args.budget_usd,
        )
        return rec.to_dict()

    if cmd == "audit":
        corr = self_correction_engine.audit_and_fix(
            CorrectionRequest(
                text=args.text,
                task_type=args.task_type,
                project_id=args.project_id,
                max_passes=args.max_passes,
            )
        )
        return corr.to_dict()

    if cmd == "ui":
        return {"status": "ui_requested", "port": args.port, "host": args.host}

    return {"status": "unknown_command", "command": cmd}


def _install_signal_handlers() -> None:
    def _handle_exit(signum: int, _frame: Any) -> None:
        logger.info(f"Received signal {signum}; shutting down NEXORA-AI-STUDIO.")
        system_controller.shutdown()
        sys.exit(0)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handle_exit)
        except Exception:
            pass


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint returning process exit code."""
    _install_signal_handlers()
    parser = _build_parser()
    args = parser.parse_args(argv)

    system_controller.startup(start_scheduler=False)
    try:
        if args.command == "ui":
            import subprocess

            cmd = [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "app.py",
                "--server.port",
                str(args.port),
                "--server.address",
                str(args.host),
            ]
            logger.info(f"Launching Streamlit UI: {' '.join(cmd)}")
            return subprocess.call(cmd)

        payload = dispatch_command(args)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    finally:
        system_controller.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
