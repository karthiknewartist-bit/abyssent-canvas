"""Streamlit Entrypoint (app.py) for NEXORA-AI-STUDIO (ZEN MANHWA STUDIO v5.0).

Provides the Midnight Cyan UI shell, nine-pillar Omni-Engine workbench,
THE ABYSSENT canon guard (kael_45 / kael_20 age modes, forbidden term checks),
live routing/telemetry inspection, and graceful fallback when Streamlit is not
installed in CLI/test environments.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from core.context_manager import context_manager
from core.omni_engine import (
    DEFAULT_FORBIDDEN_CANON_TERMS,
    MIDNIGHT_CYAN_THEME,
    OmniRequest,
    omni_engine,
)
from core.system_controller import system_controller
from utils.logger import get_logger

logger = get_logger(__name__)

NINE_PILLARS: List[tuple[str, str, str]] = [
    ("story", "Story & Lore", "Dark-fantasy regression & political thriller arcs."),
    ("script", "Script AI", "Scene beats, dialogues, and pacing drafts."),
    ("panel", "Panel Layout", "2-3 vertical-scroll manhwa panels per page."),
    ("character", "Character Bible", "Kael (kael_45 / kael_20), factions, and silhouettes."),
    ("bible", "Canon Vault", "Forbidden term guard & continuity invariants."),
    ("visual", "Visual Engine", "Clean line art, cel-shading, and Midnight Cyan lighting."),
    ("quality", "Quality Audit", "Denoising, sharpness, and canon compliance score."),
    ("video", "Motion & Reels", "Shorts/Reels hooks, voiceover, and export specs."),
    ("telemetry", "System Health", "Router circuits, cache hit rate, and cost estimates."),
]


def _inject_midnight_cyan_css(st_module: Any) -> None:
    theme = MIDNIGHT_CYAN_THEME
    st_module.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {theme["bg"]};
            color: {theme["text"]};
        }}
        .nexora-card {{
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(34, 211, 238, 0.25);
            border-radius: 14px;
            padding: 16px;
            margin-bottom: 14px;
        }}
        .nexora-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            background: linear-gradient(90deg, {theme["accent_primary"]}, {theme["accent_secondary"]});
            color: #090B18;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def run_studio_execution(
    prompt: str,
    pillar: str = "story",
    project_id: str = "the_abyssent",
    character_age_mode: str = "kael_45",
    provider: Optional[str] = None,
    budget_usd: Optional[float] = None,
    enforce_canon: bool = True,
    extra_forbidden: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Execute a workbench request through ContextManager + SystemController/OmniEngine."""
    task_type = "quality" if pillar == "telemetry" else pillar
    merged_context: Dict[str, Any] = {}
    if extra_forbidden:
        merged_context["forbidden_terms"] = [t.strip() for t in extra_forbidden if t and t.strip()]

    with context_manager.context_scope(
        name=f"ui_{pillar}",
        scope_key=project_id,
        project_id=project_id,
        character_age_mode=character_age_mode,
        enforce_canon=enforce_canon,
    ):
        assembled_prompt = context_manager.assemble_prompt(
            user_prompt=prompt,
            scope_key=project_id,
            extra_sections={"Workbench Pillar": pillar},
        )
        req = OmniRequest(
            prompt=assembled_prompt,
            task_type=task_type,
            project_id=project_id,
            provider=provider or None,
            budget_usd=budget_usd,
            enforce_canon=enforce_canon,
            character_age_mode=character_age_mode,
            context=merged_context,
        )
        result = omni_engine.run(req)
        return result.to_dict()


def main() -> None:
    """Launch the NEXORA-AI-STUDIO Streamlit application."""
    try:
        import streamlit as st
    except ImportError as exc:
        logger.warning(f"Streamlit not available ({exc}); printing system health summary.")
        print(json.dumps(system_controller.health_check(), indent=2))
        return

    st.set_page_config(
        page_title="NEXORA-AI-STUDIO · ZEN MANHWA STUDIO",
        page_icon="🌌",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_midnight_cyan_css(st)

    if "nexora_booted" not in st.session_state:
        system_controller.startup(start_scheduler=False)
        st.session_state["nexora_booted"] = True
        st.session_state["nexora_history"] = []

    with st.sidebar:
        st.markdown('<span class="nexora-badge">ZEN MANHWA STUDIO v5.0</span>', unsafe_allow_html=True)
        st.title("NEXORA-AI-STUDIO")
        project_id = st.text_input("Project ID", value="the_abyssent")
        age_mode = st.selectbox("Kael Era / Age Mode", options=["kael_45", "kael_20"], index=0)
        provider = st.selectbox("Provider Override", options=["", "gemini", "openai", "local_fallback"], index=0)
        budget_usd = st.number_input("Max Budget (USD)", min_value=0.0, max_value=1.0, value=0.01, step=0.001, format="%.4f")
        enforce_canon = st.toggle("Enforce THE ABYSSENT Canon Guard", value=True)
        extra_terms_raw = st.text_input(
            "Extra Forbidden Terms (comma-separated)",
            value="pavan",
        )
        st.caption("Default guard: " + ", ".join(DEFAULT_FORBIDDEN_CANON_TERMS))

        if st.button("Refresh Health Check", use_container_width=True):
            st.session_state["last_health"] = system_controller.health_check()

    st.markdown(
        '<div class="nexora-card">'
        "<h2>NEXORA-AI-STUDIO · Omni-Engine Workbench</h2>"
        "<p>Vertical-scroll manhwa production, canon-guarded storytelling, and multi-provider AI routing.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    pillar_keys = [p[0] for p in NINE_PILLARS]
    pillar_labels = [f"{p[1]} (`{p[0]}`)" for p in NINE_PILLARS]
    selected_idx = st.selectbox(
        "Nine-Pillar Workbench",
        options=list(range(len(NINE_PILLARS))),
        format_func=lambda i: pillar_labels[i],
    )
    selected_pillar, pillar_title, pillar_desc = NINE_PILLARS[selected_idx]
    st.caption(pillar_desc)

    prompt = st.text_area(
        "Prompt / Chapter Beat",
        height=150,
        placeholder="Draft a tense political confrontation in the Northern House without game systems or dungeons...",
    )

    col_run, col_plan = st.columns([1, 1])
    with col_run:
        run_clicked = st.button("Run Omni-Engine", type="primary", use_container_width=True)
    with col_plan:
        plan_clicked = st.button("Generate Chapter Plan", use_container_width=True)

    if plan_clicked and prompt.strip():
        plan = system_controller.create_plan(
            goal=prompt.strip(),
            template="manhwa_chapter",
            project_id=project_id,
            character_age_mode=age_mode,
            budget_usd=budget_usd,
        )
        st.markdown("### Execution Plan")
        st.json(plan.to_dict())

    if run_clicked:
        if not prompt.strip():
            st.error("Please enter a prompt before running Omni-Engine.")
        else:
            extra_terms = [t.strip() for t in extra_terms_raw.split(",") if t.strip()]
            payload = run_studio_execution(
                prompt=prompt,
                pillar=selected_pillar,
                project_id=project_id,
                character_age_mode=age_mode,
                provider=provider or None,
                budget_usd=budget_usd,
                enforce_canon=enforce_canon,
                extra_forbidden=extra_terms,
            )
            st.session_state["nexora_history"].insert(0, payload)

            st.markdown(f"### Output · {pillar_title}")
            st.write(payload.get("output", ""))

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Status", payload.get("status", "unknown"))
            m2.metric("Quality Score", payload.get("quality_score", 0.0))
            m3.metric("Provider", payload.get("provider_used", "n/a"))
            m4.metric("Est. Cost (USD)", payload.get("estimated_cost_usd", 0.0))

            if payload.get("canon_violations"):
                st.warning("Canon Violations: " + ", ".join(payload["canon_violations"]))
            with st.expander("Execution Plan & Metadata"):
                st.json({"plan": payload.get("plan", []), "metadata": payload.get("metadata", {})})

    tab_health, tab_history = st.tabs(["System Health", "Recent Runs"])
    with tab_health:
        health = st.session_state.get("last_health") or system_controller.health_check()
        st.json(health)
    with tab_history:
        st.json(st.session_state.get("nexora_history", [])[:10])


if __name__ == "__main__":
    main()
