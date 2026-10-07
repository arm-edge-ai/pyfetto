# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Plugin auto-discovery for pyfetto.

Scans the plugins/ directory (relative to repo root) for conforming
plugin packages and loads their metadata, functions, and CLI handlers.
"""

import importlib.machinery
import importlib.util
import logging
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

logger = logging.getLogger(__name__)


@dataclass
class LoadedPlugin:
    """Loaded exports, or an error descriptor with empty exports."""

    meta: object | None
    available_functions: dict[str, Callable] = field(default_factory=dict)
    graph_functions: dict[str, Callable] = field(default_factory=dict)
    parser_functions: dict[str, Callable] = field(default_factory=dict)
    typer_app: object | None = None
    error: str | None = None


_cached_plugins: list["LoadedPlugin"] | None = None


def _resolve_plugins_dir(plugins_dir: Path | None = None) -> Path:
    """Resolve the plugins directory path."""
    env_path = os.environ.get("PYFETTO_PLUGINS_PATH")
    if env_path:
        return Path(env_path)
    if plugins_dir:
        return plugins_dir
    # Default: <repo_root>/plugins/
    return Path(__file__).parent.parent / "plugins"


def _ensure_plugins_namespace(directory: Path) -> None:
    """Provide the qualified parent without replacing unrelated packages."""
    selected = str(directory.resolve())
    if "plugins" not in sys.modules:
        spec = importlib.machinery.ModuleSpec("plugins", loader=None, is_package=True)
        spec.submodule_search_locations = [selected]
        sys.modules["plugins"] = importlib.util.module_from_spec(spec)
        return

    parent = sys.modules["plugins"]
    paths = getattr(parent, "__path__", None)
    if not isinstance(parent, ModuleType) or paths is None:
        raise ImportError("Existing 'plugins' module is not a package")
    if selected in {str(Path(path).resolve()) for path in paths}:
        return

    spec = parent.__spec__
    if (
        spec is None
        or spec.origin is not None
        or not (
            spec.loader is None
            or isinstance(spec.loader, importlib.machinery.NamespaceLoader)
        )
    ):
        raise ImportError("Existing 'plugins' package belongs to another directory")

    # Keep explicitly selected paths stable when sys.path changes on later scans.
    parent.__path__ = [*paths, selected]
    spec.submodule_search_locations = parent.__path__


def _load_module_from_path(name: str, path: Path) -> ModuleType | None:
    """Dynamically load a Python module from a file path."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    had_previous = name in sys.modules
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        # Failed rescans must not replace a previously usable module.
        if had_previous:
            sys.modules[name] = previous
        else:
            sys.modules.pop(name, None)
        raise
    parent_name, _, child_name = name.rpartition(".")
    setattr(sys.modules[parent_name], child_name, module)
    return module


def _validate_metadata(meta: object) -> None:
    """Require the attribute-based metadata contract, not a concrete model type."""
    for field_name in ("name", "platform", "version", "description"):
        value = getattr(meta, field_name, None)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"PLUGIN_META.{field_name} must be a non-empty string")


def _function_mapping(module: ModuleType, name: str) -> dict[str, Callable]:
    """Validate exports before consumers iterate or invoke them."""
    value = getattr(module, name, {})
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping of names to callables")
    if any(
        not isinstance(key, str) or not key.strip() or not callable(func)
        for key, func in value.items()
    ):
        raise TypeError(f"{name} must contain non-empty string keys and callables")
    return dict(value)


def discover_plugins(plugins_dir: Path | None = None) -> list[LoadedPlugin]:
    """Discover and load all plugins from the plugins directory.

    Results are cached at the module level so the filesystem scan only
    happens once per process (when using the default plugins_dir).

    Args:
        plugins_dir: Path to plugins directory. Defaults to
                     <repo_root>/plugins/ if not specified.
                     Can be overridden via PYFETTO_PLUGINS_PATH env var.

    Returns:
        List of loaded plugin descriptors.
    """
    global _cached_plugins
    if _cached_plugins is not None and plugins_dir is None:
        return _cached_plugins

    resolved_dir = _resolve_plugins_dir(plugins_dir)

    if not resolved_dir.is_dir():
        return []

    # Enable intra-plugin imports (e.g., "from example_plugin.config import Config")
    if str(resolved_dir) not in sys.path:
        sys.path.insert(0, str(resolved_dir))

    plugins: list[LoadedPlugin] = []

    for entry in sorted(resolved_dir.iterdir()):
        if not entry.is_dir():
            continue
        init_file = entry / "__init__.py"
        if not init_file.exists():
            continue

        plugin_name = entry.name
        try:
            _ensure_plugins_namespace(resolved_dir)
            module = _load_module_from_path(f"plugins.{plugin_name}", init_file)
            if module is None:
                logger.warning(
                    "Failed to load plugin '%s': bad module spec", plugin_name
                )
                continue

            if not hasattr(module, "PLUGIN_META"):
                logger.warning("Plugin '%s' missing PLUGIN_META, skipping", plugin_name)
                continue

            if not hasattr(module, "AVAILABLE_FUNCTIONS"):
                logger.warning(
                    "Plugin '%s' missing AVAILABLE_FUNCTIONS, skipping",
                    plugin_name,
                )
                continue

            _validate_metadata(module.PLUGIN_META)
            loaded = LoadedPlugin(
                meta=module.PLUGIN_META,
                available_functions=_function_mapping(module, "AVAILABLE_FUNCTIONS"),
                graph_functions=_function_mapping(module, "GRAPH_FUNCTIONS"),
                parser_functions=_function_mapping(module, "PARSER_FUNCTIONS"),
            )

            # Optionally load CLI
            cli_file = entry / "cli.py"
            if cli_file.exists():
                try:
                    cli_module = _load_module_from_path(
                        f"plugins.{plugin_name}.cli", cli_file
                    )
                    if cli_module and hasattr(cli_module, "plugin_app"):
                        import typer

                        candidate = cli_module.plugin_app
                        if isinstance(candidate, typer.Typer):
                            loaded.typer_app = candidate
                        else:
                            logger.warning(
                                "Plugin '%s' plugin_app is not a typer.Typer instance",
                                plugin_name,
                            )
                except Exception as e:
                    logger.warning("Plugin '%s' CLI failed to load: %s", plugin_name, e)

            plugins.append(loaded)
            logger.info("Loaded plugin: %s", plugin_name)

        except Exception as e:
            logger.warning("Failed to load plugin '%s': %s", plugin_name, e)
            plugins.append(LoadedPlugin(meta=None, error=str(e)))

    if plugins_dir is None:
        _cached_plugins = plugins
    return plugins
