import ast
from pathlib import Path


def test_page_config_is_first_streamlit_call():
    app_path = Path(__file__).parents[1] / "app" / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))
    streamlit_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "st"
    ]
    first_call = min(streamlit_calls, key=lambda node: node.lineno)
    assert first_call.func.attr == "set_page_config"
