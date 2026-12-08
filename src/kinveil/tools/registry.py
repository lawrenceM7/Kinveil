from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable


ToolHandler = Callable[..., Any]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    handler: ToolHandler
    input_schema: dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )

    def definition(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(f"unknown tool: {name}") from exc

    def list(self) -> tuple[Tool, ...]:
        return tuple(self._tools.values())

    def definitions(self, names: Iterable[str] | None = None) -> tuple[dict[str, Any], ...]:
        selected = self.list() if names is None else tuple(self.get(name) for name in names)
        return tuple(tool.definition() for tool in selected)

    def execute(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        if arguments is not None and not isinstance(arguments, dict):
            raise TypeError("tool arguments must be an object")
        return self.get(name).handler(**(arguments or {}))
