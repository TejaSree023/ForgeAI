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


def test_hr_department_word_does_not_select_csv_tool():
    selected = ToolRegistry().select(
        "Build an HR assistant for employees and managers. "
        "If a policy conflicts, refer the employee to the HR department."
    )
    assert "csv_lookup" not in selected
    assert "calculator" not in selected


def test_inventory_terms_select_csv_tool():
    selected = ToolRegistry().select(
        "Answer ship-spares inventory and part availability questions."
    )
    assert "csv_lookup" in selected
