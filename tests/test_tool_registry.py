import pytest

from kinveil.tools import Tool, ToolRegistry


def test_registry_rejects_duplicate_names() -> None:
    registry = ToolRegistry()
    registry.register(Tool("clock", "Read the time", lambda: "now"))
    with pytest.raises(ValueError, match="already registered"):
        registry.register(Tool("clock", "Another clock", lambda: "later"))


def test_registry_exposes_openai_schema_and_executes_tool() -> None:
    registry = ToolRegistry()
    registry.register(
        Tool(
            "greet",
            "Greet one person",
            lambda name: f"hello {name}",
            {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        )
    )

    definition = registry.definitions()[0]

    assert definition["function"]["name"] == "greet"
    assert registry.execute("greet", {"name": "Alice"}) == "hello Alice"
