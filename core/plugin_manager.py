"""Plugin Manager (v1.0.0) for NEXORA-AI-STUDIO.

Discovers, registers, validates, enables/disables, and executes modular
plugins across core, engines, artwork, video, and security pipelines, with
hook/capability registration and safe lifecycle management.
"""

from __future__ import annotations

import importlib
import importlib.util
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from utils.exceptions import ConfigurationError, NotFoundError, ValidationError
from utils.helpers import utc_now_iso
from utils.logger import get_logger

logger = get_logger(__name__)

PluginHook = Callable[..., Any]


@dataclass
class PluginMetadata:
    """Metadata describing a registered plugin."""

    name: str
    version: str = "1.0.0"
    description: str = ""
    author: str = "NEXORA"
    capabilities: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    enabled: bool = True
    loaded_from: Optional[str] = None
    registered_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "capabilities": list(self.capabilities),
            "dependencies": list(self.dependencies),
            "enabled": self.enabled,
            "loaded_from": self.loaded_from,
            "registered_at": self.registered_at,
        }


@dataclass
class PluginInstance:
    """Runtime container holding a plugin object/module and its exported hooks."""

    metadata: PluginMetadata
    target: Any
    hooks: Dict[str, PluginHook] = field(default_factory=dict)
    initialized: bool = False


class PluginManager:
    """Thread-safe registry and lifecycle manager for NEXORA-AI-STUDIO plugins."""

    VERSION = "1.0.0"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plugins: Dict[str, PluginInstance] = {}
        self._hook_index: Dict[str, List[str]] = {}  # hook_name -> [plugin_names]

    def register(
        self,
        name: str,
        target: Any,
        version: str = "1.0.0",
        description: str = "",
        author: str = "NEXORA",
        capabilities: Optional[List[str]] = None,
        dependencies: Optional[List[str]] = None,
        hooks: Optional[Dict[str, PluginHook]] = None,
        enabled: bool = True,
        loaded_from: Optional[str] = None,
        auto_init: bool = True,
    ) -> PluginMetadata:
        """Register a plugin object, callable, or module and index its hooks."""
        clean_name = (name or "").strip()
        if not clean_name:
            raise ValidationError("Plugin name cannot be empty.")

        with self._lock:
            deps = list(dependencies or [])
            missing_deps = [d for d in deps if d not in self._plugins]
            if missing_deps:
                raise ConfigurationError(
                    f"Plugin '{clean_name}' is missing dependencies: {', '.join(missing_deps)}.",
                    details={"plugin": clean_name, "missing_dependencies": missing_deps},
                )

            resolved_hooks: Dict[str, PluginHook] = dict(hooks or {})
            # Auto-discover standard hook methods if target exposes them
            for hook_name in ("execute", "on_event", "transform", "audit", "cleanup"):
                if hook_name not in resolved_hooks and callable(getattr(target, hook_name, None)):
                    resolved_hooks[hook_name] = getattr(target, hook_name)

            meta = PluginMetadata(
                name=clean_name,
                version=version,
                description=description,
                author=author,
                capabilities=list(capabilities or []),
                dependencies=deps,
                enabled=bool(enabled),
                loaded_from=loaded_from,
            )
            instance = PluginInstance(metadata=meta, target=target, hooks=resolved_hooks)

            if auto_init and callable(getattr(target, "initialize", None)):
                target.initialize()
                instance.initialized = True

            self._plugins[clean_name] = instance
            self._rebuild_hook_index()

        logger.info(
            f"PluginManager registered plugin='{clean_name}' v{version} "
            f"hooks={sorted(resolved_hooks.keys())}"
        )
        return meta

    def _rebuild_hook_index(self) -> None:
        index: Dict[str, List[str]] = {}
        for name, inst in self._plugins.items():
            if not inst.metadata.enabled:
                continue
            for hook_name in inst.hooks:
                index.setdefault(hook_name, []).append(name)
        self._hook_index = index

    def unregister(self, name: str) -> bool:
        """Cleanly shut down and remove a registered plugin."""
        with self._lock:
            inst = self._plugins.pop(name, None)
            if inst is None:
                return False
            if callable(getattr(inst.target, "cleanup", None)):
                try:
                    inst.target.cleanup()
                except Exception as exc:
                    logger.warning(f"Plugin '{name}' cleanup error: {exc}")
            self._rebuild_hook_index()
        return True

    def set_enabled(self, name: str, enabled: bool) -> PluginMetadata:
        """Enable or disable a registered plugin."""
        with self._lock:
            inst = self._plugins.get(name)
            if inst is None:
                raise NotFoundError(f"Plugin '{name}' not found.")
            inst.metadata.enabled = bool(enabled)
            self._rebuild_hook_index()
            return inst.metadata

    def get(self, name: str) -> PluginInstance:
        with self._lock:
            inst = self._plugins.get(name)
            if inst is None:
                raise NotFoundError(f"Plugin '{name}' not found.")
            return inst

    def list_plugins(self, capability: Optional[str] = None) -> List[Dict[str, Any]]:
        """List registered plugins, optionally filtered by capability."""
        with self._lock:
            items: List[Dict[str, Any]] = []
            for inst in self._plugins.values():
                if capability and capability not in inst.metadata.capabilities:
                    continue
                payload = inst.metadata.to_dict()
                payload["hooks"] = sorted(inst.hooks.keys())
                payload["initialized"] = inst.initialized
                items.append(payload)
            return items

    def get_hook_providers(self, hook_name: str) -> List[str]:
        """Return enabled plugin names providing a given hook."""
        with self._lock:
            return list(self._hook_index.get(hook_name, []))

    def invoke_hook(
        self,
        hook_name: str,
        *args: Any,
        plugin_name: Optional[str] = None,
        stop_on_error: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Invoke a hook on a specific plugin or all enabled plugins exposing it."""
        results: Dict[str, Any] = {}
        with self._lock:
            if plugin_name:
                inst = self.get(plugin_name)
                if not inst.metadata.enabled:
                    raise ValidationError(f"Plugin '{plugin_name}' is disabled.")
                targets = [(plugin_name, inst)]
            else:
                names = list(self._hook_index.get(hook_name, []))
                targets = [(n, self._plugins[n]) for n in names if n in self._plugins]

        for name, inst in targets:
            hook = inst.hooks.get(hook_name)
            if hook is None:
                continue
            try:
                results[name] = hook(*args, **kwargs)
            except Exception as exc:
                logger.error(f"Plugin '{name}' hook '{hook_name}' failed: {exc}")
                results[name] = {"error": str(exc)}
                if stop_on_error:
                    raise
        return results

    def load_from_file(
        self,
        file_path: str | Path,
        plugin_name: Optional[str] = None,
    ) -> PluginMetadata:
        """Dynamically load a Python plugin file exposing a `register_plugin(manager)` or `PLUGIN`."""
        path = Path(file_path)
        if not path.is_file():
            raise NotFoundError(f"Plugin file not found: {path}")

        module_name = f"nexora_plugin_{path.stem}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ConfigurationError(f"Unable to load plugin spec from: {path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        if callable(getattr(module, "register_plugin", None)):
            meta = module.register_plugin(self)
            if isinstance(meta, PluginMetadata):
                return meta

        target = getattr(module, "PLUGIN", module)
        name = plugin_name or getattr(module, "PLUGIN_NAME", path.stem)
        version = getattr(module, "PLUGIN_VERSION", "1.0.0")
        description = getattr(module, "PLUGIN_DESCRIPTION", "")
        capabilities = getattr(module, "PLUGIN_CAPABILITIES", [])

        return self.register(
            name=name,
            target=target,
            version=version,
            description=description,
            capabilities=capabilities,
            loaded_from=str(path),
        )

    def discover_directory(self, directory: str | Path, pattern: str = "*.py") -> List[PluginMetadata]:
        """Discover and load all plugin modules from a directory (skipping _prefixed files)."""
        base = Path(directory)
        if not base.is_dir():
            return []
        loaded: List[PluginMetadata] = []
        for path in sorted(base.glob(pattern)):
            if not path.is_file() or path.name.startswith("_"):
                continue
            try:
                loaded.append(self.load_from_file(path))
            except Exception as exc:
                logger.warning(f"Skipped plugin file '{path}': {exc}")
        return loaded

    def import_module_plugin(self, module_path: str, name: Optional[str] = None) -> PluginMetadata:
        """Import a Python module by dotted path and register it as a plugin."""
        module = importlib.import_module(module_path)
        plugin_name = name or module_path.split(".")[-1]
        return self.register(name=plugin_name, target=module, loaded_from=module_path)


# Default shared PluginManager instance
plugin_manager = PluginManager()
