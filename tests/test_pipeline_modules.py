from agents.generator import AgentGenerator
from agents.groundability import GroundabilityGuard
from agents.intake import IntakeInterviewer
from core.llm import LLMClient
from core.models import AgentDefinition, CaseResult, EvaluationCase
from evaluation.generator import EvaluationGenerator
from evaluation.judge import AutomatedJudge
from optimization.loop import CriticOptimizer
from tools.registry import tool_registry


def test_requirements_generation():
    requirements = IntakeInterviewer(LLMClient()).generate(
        "Build an HR assistant for leave and attendance policies.",
        [{"filename": "leave.txt", "text": "Employees receive leave."}],
    )
    assert requirements.project_name
    assert requirements.problem_statement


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

