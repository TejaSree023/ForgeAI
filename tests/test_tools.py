from tools.registry import ToolRegistry, tool_registry


def test_tool_registry_safe_calculator():
    result = tool_registry.get("calculator").run(expression="12 + 8")
    assert result["result"] == 20


def test_tool_registry_rejects_arbitrary_code():
    result = tool_registry.get("calculator").run(expression="__import__('os')")
    assert result["fallback"] is True


def test_hr_does_not_select_weather():
    selected = ToolRegistry().select("Build an HR leave policy assistant")
    assert "public_weather" not in selected
