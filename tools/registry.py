from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Any, Callable

import httpx

from core.config import get_settings


class Tool:
    def __init__(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        executor: Callable[..., Any],
    ) -> None:
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.executor = executor

    def run(self, **kwargs: Any) -> Any:
        try:
            return self.executor(**kwargs)
        except Exception as exc:
            return {"error": str(exc), "fallback": True}


def csv_lookup(csv_text: str = "", filename: str = "", part_number: str = "") -> dict[str, Any]:
    del filename
    if not csv_text:
        return {"error": "CSV text was not supplied", "fallback": True}
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    if not part_number:
        return {"count": len(rows), "rows": rows[:20]}
    matches = [row for row in rows if row.get("part_number", "").lower() == part_number.lower()]
    if not matches:
        return {"matches": [], "found": False}
    return {"matches": matches, "found": True}


def calculator(expression: str = "") -> dict[str, Any]:
    allowed = set("0123456789+-*/(). ")
    if not expression or any(character not in allowed for character in expression):
        return {"error": "Only numeric arithmetic is allowed", "fallback": True}
    try:
        return {"result": float(eval(expression, {"__builtins__": {}}, {}))}
    except Exception as exc:
        return {"error": str(exc), "fallback": True}


def current_date() -> dict[str, str]:
    return {"date": date.today().isoformat()}


def public_weather(location: str = "") -> dict[str, Any]:
    if not location:
        return {"error": "location is required", "fallback": True}
    api_key = get_settings().weather_api_key
    if not api_key:
        return {
            "error": "Weather API key is not configured",
            "fallback": True,
            "disclosure": "Live weather unavailable; no weather claim is generated.",
        }
    try:
        response = httpx.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": location, "appid": api_key, "units": "metric"},
            timeout=15,
        )
        response.raise_for_status()
        data = response.json()
        return {
            "location": location,
            "temperature_c": data["main"]["temp"],
            "condition": data["weather"][0]["description"],
        }
    except Exception as exc:
        return {"error": str(exc), "fallback": True}


class ToolRegistry:
    def __init__(self) -> None:
        self._tools = {
            "csv_lookup": Tool(
                "csv_lookup",
                "Look up inventory rows or filter them by part number.",
                {
                    "type": "object",
                    "properties": {
                        "csv_text": {"type": "string"},
                        "part_number": {"type": "string"},
                    },
                },
                csv_lookup,
            ),
            "calculator": Tool(
                "calculator",
                "Safely evaluate a numeric arithmetic expression.",
                {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
                calculator,
            ),
            "current_date": Tool(
                "current_date",
                "Get today's system date.",
                {"type": "object", "properties": {}},
                current_date,
            ),
            "public_weather": Tool(
                "public_weather",
                "Get live weather for a location when an API key is configured.",
                {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
                public_weather,
            ),
        }

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in self._tools.values()
        ]

    def select(self, brief: str) -> list[str]:
        text = brief.lower()
        words = set(re.findall(r"[a-z0-9]+", text))
        selected: list[str] = []
        if words.intersection({"inventory", "csv", "part", "parts", "spare", "spares", "procurement"}):
            selected.append("csv_lookup")
        if words.intersection({"calculate", "calculation", "calculator", "quantity", "quantities", "total", "cost"}):
            selected.append("calculator")
        if words.intersection({"date", "today", "calendar"}):
            selected.append("current_date")
        if "weather" in words:
            selected.append("public_weather")
        return selected


tool_registry = ToolRegistry()
