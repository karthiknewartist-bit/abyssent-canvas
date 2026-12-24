"""
Prompt engine for NEXORA-AI-STUDIO.

Responsibilities:
- Hold named prompt templates (system and user prompts).
- Render templates with validated, sanitized variables.
- Build chat-style message lists ready for any provider adapter
  (e.g. openai_provider.py, gemini_provider.py).

Templates use ``{{name}}`` placeholders so that literal braces (JSON
examples, code, etc.) can appear in prompt text without escaping.

User-supplied text is wrapped in explicit delimiters so the model can tell
instructions apart from material it is asked to work on. This reduces, but
does not eliminate, prompt-injection risk; callers must still treat model
output as untrusted.

This module has no third-party dependencies and does not import other
NEXORA modules, so it can be tested in isolation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional

__all__ = [
    "PromptError",
    "PromptTemplate",
    "PromptEngine",
    "Message",
    "build_default_engine",
]

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NAME_RE = re.compile(r"^[a-z][a-z0-9_.-]*$")

DEFAULT_MAX_VALUE_CHARS = 20_000


class PromptError(Exception):
    """Raised for unknown templates, missing variables, or invalid input."""


Message = Dict[str, str]


def sanitize_value(value: Any, max_chars: int = DEFAULT_MAX_VALUE_CHARS) -> str:
    """Convert a value to text, strip control characters and cap its length."""
    text = "" if value is None else str(value)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > max_chars:
        text = text[:max_chars] + "\n[...truncated]"
    return text


def wrap_untrusted(label: str, text: str) -> str:
    """Wrap user or model-supplied material in labelled delimiters."""
    tag = label.upper().replace(" ", "_")
    return f"<{tag}>\n{text}\n</{tag}>"


@dataclass(frozen=True)
class PromptTemplate:
    """A named prompt with declared variables.

    Attributes:
        name: Lowercase identifier, e.g. ``"story.outline.system"``.
        body: Template text containing ``{{variable}}`` placeholders.
        required: Variables that must be supplied at render time.
        defaults: Values used when an optional variable is not supplied.
        untrusted: Variables whose values are wrapped in delimiters.
        version: Free-form version string, recorded for traceability.
    """

    name: str
    body: str
    required: frozenset = field(default_factory=frozenset)
    defaults: Mapping[str, str] = field(default_factory=dict)
    untrusted: frozenset = field(default_factory=frozenset)
    version: str = "1"

    def __post_init__(self) -> None:
        if not _NAME_RE.match(self.name):
            raise PromptError(f"Invalid template name: {self.name!r}")
        found = set(_PLACEHOLDER_RE.findall(self.body))
        declared = set(self.required) | set(self.defaults)
        undeclared = found - declared
        if undeclared:
            raise PromptError(
                f"Template {self.name!r} uses undeclared variables: "
                f"{sorted(undeclared)}"
            )
        overlap = set(self.required) & set(self.defaults)
        if overlap:
            raise PromptError(
                f"Template {self.name!r} lists variables as both required "
                f"and optional: {sorted(overlap)}"
            )

    @property
    def variables(self) -> frozenset:
        return frozenset(self.required) | frozenset(self.defaults)

    def render(self, values: Mapping[str, Any], max_chars: int = DEFAULT_MAX_VALUE_CHARS) -> str:
        missing = [v for v in sorted(self.required) if v not in values]
        if missing:
            raise PromptError(f"Template {self.name!r} missing variables: {missing}")

        unknown = [k for k in values if k not in self.variables]
        if unknown:
            raise PromptError(f"Template {self.name!r} got unknown variables: {sorted(unknown)}")

        resolved: Dict[str, str] = {}
        for key in self.variables:
            raw = values[key] if key in values else self.defaults[key]
            text = sanitize_value(raw, max_chars=max_chars)
            if key in self.untrusted:
                text = wrap_untrusted(key, text)
            resolved[key] = text

        return _PLACEHOLDER_RE.sub(lambda m: resolved[m.group(1)], self.body)


class PromptEngine:
    """Registry of prompt templates with rendering and message assembly."""

    def __init__(self) -> None:
        self._templates: Dict[str, PromptTemplate] = {}

    def register(self, template: PromptTemplate, replace: bool = False) -> None:
        if template.name in self._templates and not replace:
            raise PromptError(f"Template already registered: {template.name!r}")
        self._templates[template.name] = template

    def register_many(self, templates: Iterable[PromptTemplate]) -> None:
        for template in templates:
            self.register(template)

    def get(self, name: str) -> PromptTemplate:
        try:
            return self._templates[name]
        except KeyError:
            raise PromptError(f"Unknown prompt template: {name!r}") from None

    def names(self) -> List[str]:
        return sorted(self._templates)

    def render(self, name: str, **values: Any) -> str:
        return self.get(name).render(values)

    def build_messages(
        self,
        system: Optional[str] = None,
        user: Optional[str] = None,
        system_vars: Optional[Mapping[str, Any]] = None,
        user_vars: Optional[Mapping[str, Any]] = None,
        history: Optional[Iterable[Message]] = None,
    ) -> List[Message]:
        """Assemble a chat message list.

        Args:
            system: Name of a system template, or None.
            user: Name of a user template, or None.
            system_vars: Variables for the system template.
            user_vars: Variables for the user template.
            history: Prior messages, inserted between system and user.
                Each must have ``role`` in {"user", "assistant"} and a
                ``content`` string.
        """
        messages: List[Message] = []
        if system:
            messages.append({"role": "system", "content": self.render(system, **(system_vars or {}))})

        for item in history or []:
            role = item.get("role")
            if role not in ("user", "assistant"):
                raise PromptError(f"Invalid history role: {role!r}")
            messages.append({"role": role, "content": sanitize_value(item.get("content"))})

        if user:
            messages.append({"role": "user", "content": self.render(user, **(user_vars or {}))})

        if not messages:
            raise PromptError("build_messages needs at least a system or user template")
        return messages


# ---------------------------------------------------------------------------
# Default templates
# ---------------------------------------------------------------------------

_DEFAULT_TEMPLATES = [
    PromptTemplate(
        name="story.outline.system",
        body=(
            "You are a story development assistant for a webtoon and anime studio.\n"
            "Produce structured, original outlines. Keep the genre: {{genre}}.\n"
            "Target audience: {{audience}}.\n"
            "Do not reproduce copyrighted text or characters."
        ),
        defaults={"genre": "unspecified", "audience": "general"},
    ),
    PromptTemplate(
        name="story.outline.user",
        body=(
            "Create an outline with {{episode_count}} episodes for the premise below.\n"
            "Each episode needs a title, a one-sentence summary, and a cliffhanger.\n\n"
            "{{premise}}"
        ),
        required=frozenset({"premise"}),
        defaults={"episode_count": "10"},
        untrusted=frozenset({"premise"}),
    ),
    PromptTemplate(
        name="character.profile.user",
        body=(
            "Write a character profile for the character described below.\n"
            "Include: name, role, appearance, personality, motivation, and a "
            "one-line arc summary.\n\n"
            "{{description}}"
        ),
        required=frozenset({"description"}),
        untrusted=frozenset({"description"}),
    ),
    PromptTemplate(
        name="script.scene.user",
        body=(
            "Write a scene script in the format used for {{medium}}.\n"
            "Characters present: {{characters}}.\n"
            "Scene goal: {{goal}}.\n\n"
            "Source notes:\n{{notes}}"
        ),
        required=frozenset({"characters", "goal"}),
        defaults={"medium": "webtoon", "notes": ""},
        untrusted=frozenset({"notes"}),
    ),
]


def build_default_engine() -> PromptEngine:
    """Return an engine preloaded with NEXORA's default templates."""
    engine = PromptEngine()
    engine.register_many(_DEFAULT_TEMPLATES)
    return engine


if __name__ == "__main__":
    eng = build_default_engine()
    msgs = eng.build_messages(
        system="story.outline.system",
        system_vars={"genre": "fantasy", "audience": "teen"},
        user="story.outline.user",
        user_vars={"premise": "A exiled prince returns to reclaim a sunken kingdom."},
    )
    for m in msgs:
        print(f"[{m['role']}]\n{m['content']}\n")
