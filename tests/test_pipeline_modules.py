import os

from agents.generator import AgentGenerator
from agents.groundability import GroundabilityGuard
from agents.intake import IntakeInterviewer
from core.config import apply_streamlit_secrets
from core.llm import LLMClient
from core.models import AgentDefinition, CaseResult, EvaluationCase
from evaluation.generator import EvaluationGenerator
from evaluation.judge import AutomatedJudge
from optimization.loop import CriticOptimizer
from tools.registry import tool_registry


def test_streamlit_secrets_populate_environment(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    apply_streamlit_secrets({
        "LLM_API_KEY": "test-key",
        "LLM_MODEL": "test-model",
    })
    assert os.environ["LLM_API_KEY"] == "test-key"
    assert os.environ["LLM_MODEL"] == "test-model"


def test_pipeline_disables_extra_local_ollama_optimization_pass(monkeypatch, tmp_path):
    class Store:
        pass

    monkeypatch.setattr("core.pipeline.RunStore", Store)
    from core.pipeline import ForgeAIPipeline

    local_client = LLMClient()
    local_client.base_url = "http://localhost:11434/v1"
    pipeline = ForgeAIPipeline(local_client, str(tmp_path))
    assert pipeline.optimizer.max_iterations == 0


def test_local_ollama_requests_disable_thinking_and_limit_output(monkeypatch):
    client = LLMClient()
    client.api_key = "ollama"
    client.base_url = "http://localhost:11434/v1"
    client.model = "llama3.2:3b"
    captured = {}

    class Response:
        def raise_for_status(self):
            pass

        @staticmethod
        def json():
            return {"choices": [{"message": {"content": "OK"}}]}

    def fake_post(url, headers, json, timeout):
        captured.update(json)
        return Response()

    monkeypatch.setattr("core.llm.httpx.post", fake_post)
    assert client.generate("system", "user", max_tokens=160) == "OK"
    assert captured["max_tokens"] == 160
    assert captured["think"] is False


def test_requirements_generation():
    requirements = IntakeInterviewer(LLMClient()).generate(
        "Build an HR assistant for leave and attendance policies.",
        [{"filename": "leave.txt", "text": "Employees receive leave."}],
    )
    assert requirements.project_name
    assert requirements.problem_statement


def test_generic_llm_requirements_get_useful_hr_identity():
    class GenericLLM:
        fallback_active = False

        def generate_json(self, system_prompt, user_prompt):
            return {
                "project_name": "ForgeAI Generated Assistant",
                "problem_statement": "HR policies",
                "target_audience": "Intended end users",
                "scope": ["Leave"],
                "must_answer_topics": ["Leave"],
                "must_refuse_topics": ["Unsupported topics"],
                "tone": "professional",
                "required_tools": [],
                "unsupported_requirements": [],
                "assumptions": [],
            }

    requirements = IntakeInterviewer(GenericLLM()).generate(
        "Build an AI-powered HR Policy Assistant for ExampleWorks that helps employees and managers.",
        [{"filename": "handbook.pdf", "text": "Annual leave policy."}],
    )
    assert requirements.project_name == "ExampleWorks HR Policy Assistant"
    assert requirements.target_audience == "Employees and managers"


def test_groundability_classification():
    result = GroundabilityGuard().classify(
        ["Leave policy", "Weather forecasts"],
        [{"filename": "leave.txt", "text": "The leave policy gives annual leave."}],
    )
    assert result[0].classification.value == "Supported"
    assert result[1].classification.value == "Unsupported"


def test_agent_validation_and_tool_selection():
    requirements = IntakeInterviewer(LLMClient()).generate(
        "Build a procurement assistant with inventory CSV and calculator.",
        [{"filename": "inventory.csv", "text": "part_number,quantity"}],
    )
    agent = AgentGenerator(tool_registry).generate(
        "Build procurement with inventory CSV",
        requirements.model_dump(),
    )
    assert isinstance(agent, AgentDefinition)
    assert "csv_lookup" in agent.selected_tools
    assert "section numbers or headings" in agent.system_prompt


def test_evaluation_generation_at_least_twenty():
    requirements = {
        "must_answer_topics": ["leave"],
        "must_refuse_topics": ["payroll"],
    }
    cases = EvaluationGenerator().generate(
        requirements,
        [{"filename": "leave.txt", "text": "Leave policy"}],
    )
    assert len(cases) >= 20
    assert any(case.should_refuse for case in cases)


def test_judge_scores_refusal():
    case = EvaluationCase(
        test_id="x",
        question="Price",
        category="Out-of-scope",
        expected_answer="Refuse",
        should_refuse=True,
    )
    result = AutomatedJudge().judge(
        case,
        "I cannot confirm the price because it is not supported.",
        [],
    )
    assert result.correct_refusal == 1.0
    assert result.overall <= 1.0


def test_failure_classification_and_three_iteration_limit():
    try:
        CriticOptimizer(max_iterations=4)
        raise AssertionError("Expected max iteration validation")
    except ValueError:
        pass

    optimizer = CriticOptimizer(max_iterations=3)
    assert optimizer.max_iterations == 3

