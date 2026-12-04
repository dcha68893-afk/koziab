"""Permission-checked registry for explicit local application tools."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


class ToolPermissionError(PermissionError):
    """Raised when a local action is not authorised or confirmed."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    handler: Callable[[dict[str, Any]], Any]
    permission: str
    requires_confirmation: bool = False


class LocalToolRegistry:
    """Only explicitly registered tools can execute; no arbitrary code or SQL is exposed."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, name: str, handler: Callable[[dict[str, Any]], Any],
                 permission: str, *, requires_confirmation: bool = False) -> None:
        if not name or name in self._tools:
            raise ValueError("tool name must be non-empty and unique")
        if not permission:
            raise ValueError("tool permission must be non-empty")
        self._tools[name] = ToolSpec(name, handler, permission, requires_confirmation)

    def describe(self) -> list[dict[str, Any]]:
        return [
            {"name": spec.name, "permission": spec.permission,
             "requires_confirmation": spec.requires_confirmation}
            for spec in sorted(self._tools.values(), key=lambda item: item.name)
        ]

    def execute(self, name: str, arguments: dict[str, Any], *,
                granted_permissions: set[str], confirmed: bool = False) -> Any:
        if name not in self._tools:
            raise KeyError(f"unknown local tool: {name}")
        if not isinstance(arguments, dict):
            raise TypeError("tool arguments must be an object")
        spec = self._tools[name]
        if spec.permission not in granted_permissions:
            raise ToolPermissionError(f"permission not granted for {name}")
        if spec.requires_confirmation and not confirmed:
            raise ToolPermissionError(f"user confirmation required for {name}")
        return spec.handler(arguments)
