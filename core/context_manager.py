"""Context Manager (v1.0.0) for NEXORA-AI-STUDIO.

Manages scoped execution contexts, project/canon metadata, character age-mode
profiles (e.g., kael_45, kael_20), token/character budgets, stack-based
`context_scope()` push/pop frames, and prompt assembly helpers for
OmniEngine, TaskOrchestrator, and WorkflowEngine.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional

from core.omni_engine import DEFAULT_FORBIDDEN_CANON_TERMS, MIDNIGHT_CYAN_THEME
from utils.exceptions import NotFoundError, ValidationError
from utils.helpers import generate_id, utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ContextFrame:
    """Single scoped context layer (request, task, chapter, or scene)."""

    frame_id: str
    name: str
    project_id: str = "the_abyssent"
    character_age_mode: Optional[str] = None
    max_chars: int = 12000
    enforce_canon: bool = True
    forbidden_terms: List[str] = field(default_factory=list)
    variables: Dict[str, Any] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "name": self.name,
            "project_id": self.project_id,
            "character_age_mode": self.character_age_mode,
            "max_chars": self.max_chars,
            "enforce_canon": self.enforce_canon,
            "forbidden_terms": list(self.forbidden_terms),
            "variables": dict(self.variables),
            "notes": list(self.notes),
            "created_at": self.created_at,
        }


class ContextManager:
    """Thread-safe layered context store with scoped push/pop and prompt assembly."""

    VERSION = "1.0.0"

    def __init__(
        self,
        default_project_id: str = "the_abyssent",
        default_max_chars: int = 12000,
        forbidden_terms: Optional[List[str]] = None,
    ) -> None:
        self.default_project_id = default_project_id
        self.default_max_chars = max(256, int(default_max_chars))
        self.default_forbidden_terms: List[str] = [
            t.lower()
            for t in (
                forbidden_terms
                if forbidden_terms is not None
                else list(DEFAULT_FORBIDDEN_CANON_TERMS)
            )
            if t
        ]
        self._lock = threading.RLock()
        self._stacks: Dict[str, List[ContextFrame]] = {}
        self._project_profiles: Dict[str, Dict[str, Any]] = {
            "the_abyssent": {
                "title": "THE ABYSSENT",
                "genre": "dark-fantasy regression & political thriller",
                "layout": "vertical-scroll 2-3 panels per page, clean line art, cel-shading",
                "theme": dict(MIDNIGHT_CYAN_THEME),
                "age_modes": {
                    "kael_45": "Veteran Kael (45): scarred, restrained, political leverage, zero game-system tropes.",
                    "kael_20": "Younger Kael (20): sharper reflexes, volatile alliances, early regression tension.",
                },
            }
        }

    def register_project_profile(self, project_id: str, profile: Dict[str, Any]) -> None:
        clean_id = (project_id or "").strip()
        if not clean_id:
            raise ValidationError("project_id cannot be empty.")
        with self._lock:
            existing = dict(self._project_profiles.get(clean_id, {}))
            existing.update(profile)
            self._project_profiles[clean_id] = existing

    def get_project_profile(self, project_id: str) -> Dict[str, Any]:
        with self._lock:
            return dict(self._project_profiles.get(project_id, {}))

    def _stack(self, scope_key: str) -> List[ContextFrame]:
        return self._stacks.setdefault(scope_key, [])

    def push_frame(
        self,
        name: str,
        scope_key: str = "default",
        project_id: Optional[str] = None,
        character_age_mode: Optional[str] = None,
        max_chars: Optional[int] = None,
        enforce_canon: bool = True,
        extra_forbidden_terms: Optional[List[str]] = None,
        variables: Optional[Dict[str, Any]] = None,
    ) -> ContextFrame:
        """Push a new context frame onto a scope stack, inheriting parent values."""
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValidationError("Context frame name cannot be empty.")

        with self._lock:
            stack = self._stack(scope_key)
            parent = stack[-1] if stack else None

            resolved_project = (
                project_id
                or (parent.project_id if parent else None)
                or self.default_project_id
            )
            resolved_age = (
                character_age_mode
                if character_age_mode is not None
                else (parent.character_age_mode if parent else None)
            )
            resolved_max = (
                int(max_chars)
                if max_chars is not None
                else (parent.max_chars if parent else self.default_max_chars)
            )

            merged_forbidden = list(self.default_forbidden_terms)
            if parent:
                merged_forbidden.extend(parent.forbidden_terms)
            if extra_forbidden_terms:
                merged_forbidden.extend(t.lower() for t in extra_forbidden_terms if t)
            dedup_forbidden = list(dict.fromkeys(merged_forbidden))

            merged_vars: Dict[str, Any] = {}
            if parent:
                merged_vars.update(parent.variables)
            if variables:
                merged_vars.update(variables)

            frame = ContextFrame(
                frame_id=generate_id("ctx"),
                name=clean_name,
                project_id=resolved_project,
                character_age_mode=resolved_age,
                max_chars=max(256, resolved_max),
                enforce_canon=bool(enforce_canon),
                forbidden_terms=dedup_forbidden,
                variables=merged_vars,
            )
            stack.append(frame)
            return frame

    def pop_frame(self, scope_key: str = "default") -> ContextFrame:
        """Pop and return the top context frame for a scope."""
        with self._lock:
            stack = self._stacks.get(scope_key)
            if not stack:
                raise NotFoundError(f"No active context frame in scope '{scope_key}'.")
            return stack.pop()

    def current_frame(self, scope_key: str = "default") -> Optional[ContextFrame]:
        with self._lock:
            stack = self._stacks.get(scope_key)
            return stack[-1] if stack else None

    def set_variable(self, key: str, value: Any, scope_key: str = "default") -> None:
        if not key or not key.strip():
            raise ValidationError("Context variable key cannot be empty.")
        with self._lock:
            stack = self._stack(scope_key)
            if not stack:
                self.push_frame("root", scope_key=scope_key)
                stack = self._stack(scope_key)
            stack[-1].variables[key.strip()] = value

    def add_note(self, note: str, scope_key: str = "default") -> None:
        clean_note = (note or "").strip()
        if not clean_note:
            return
        with self._lock:
            stack = self._stack(scope_key)
            if not stack:
                self.push_frame("root", scope_key=scope_key)
                stack = self._stack(scope_key)
            stack[-1].notes.append(clean_note)

    @contextmanager
    def context_scope(
        self,
        name: str,
        scope_key: str = "default",
        project_id: Optional[str] = None,
        character_age_mode: Optional[str] = None,
        max_chars: Optional[int] = None,
        enforce_canon: bool = True,
        variables: Optional[Dict[str, Any]] = None,
    ) -> Iterator[ContextFrame]:
        """Context manager that pushes a frame on entry and pops it on exit."""
        frame = self.push_frame(
            name=name,
            scope_key=scope_key,
            project_id=project_id,
            character_age_mode=character_age_mode,
            max_chars=max_chars,
            enforce_canon=enforce_canon,
            variables=variables,
        )
        try:
            yield frame
        finally:
            try:
                self.pop_frame(scope_key=scope_key)
            except Exception as exc:
                logger.warning(f"ContextManager pop warning for scope '{scope_key}': {exc}")

    def snapshot(self, scope_key: str = "default") -> Dict[str, Any]:
        """Return merged effective context for a scope."""
        with self._lock:
            stack = list(self._stacks.get(scope_key, []))
        if not stack:
            profile = self.get_project_profile(self.default_project_id)
            return {
                "scope_key": scope_key,
                "depth": 0,
                "project_id": self.default_project_id,
                "character_age_mode": None,
                "max_chars": self.default_max_chars,
                "enforce_canon": True,
                "forbidden_terms": list(self.default_forbidden_terms),
                "variables": {},
                "notes": [],
                "profile": profile,
            }

        top = stack[-1]
        all_notes: List[str] = []
        for f in stack:
            all_notes.extend(f.notes)

        return {
            "scope_key": scope_key,
            "depth": len(stack),
            "project_id": top.project_id,
            "character_age_mode": top.character_age_mode,
            "max_chars": top.max_chars,
            "enforce_canon": top.enforce_canon,
            "forbidden_terms": list(top.forbidden_terms),
            "variables": dict(top.variables),
            "notes": all_notes,
            "profile": self.get_project_profile(top.project_id),
        }

    def assemble_prompt(
        self,
        user_prompt: str,
        scope_key: str = "default",
        extra_sections: Optional[Dict[str, str]] = None,
    ) -> str:
        """Build a bounded, canon-aware prompt from the active context stack."""
        if not user_prompt or not user_prompt.strip():
            raise ValidationError("user_prompt cannot be empty.")

        snap = self.snapshot(scope_key=scope_key)
        profile = snap.get("profile", {})
        parts: List[str] = [f"[Project: {snap['project_id']}]"]

        if profile.get("genre"):
            parts.append(f"[Genre: {profile['genre']}]")
        if snap.get("character_age_mode"):
            age_modes = profile.get("age_modes", {})
            age_desc = age_modes.get(snap["character_age_mode"], "")
            parts.append(f"[Age Mode: {snap['character_age_mode']}] {age_desc}".strip())
        if snap.get("enforce_canon") and snap.get("forbidden_terms"):
            parts.append(f"[Forbidden Terms: {', '.join(snap['forbidden_terms'])}]")
        if snap.get("notes"):
            parts.append("[Notes]
- " + "
- ".join(snap["notes"]))
        if extra_sections:
            for label, content in extra_sections.items():
                if content and str(content).strip():
                    parts.append(f"[{label}]
{str(content).strip()}")

        parts.append(f"[Task]
{user_prompt.strip()}")
        assembled = "

".join(parts)

        max_chars = int(snap.get("max_chars") or self.default_max_chars)
        if len(assembled) > max_chars:
            assembled = assembled[: max(0, max_chars - 3)].rstrip() + "..."
        return assembled

    def clear_scope(self, scope_key: str = "default") -> None:
        with self._lock:
            self._stacks.pop(scope_key, None)


# Default shared ContextManager instance
context_manager = ContextManager()
