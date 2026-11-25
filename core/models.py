from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Groundability(str, Enum):
    SUPPORTED = "Supported"
    PARTIALLY_SUPPORTED = "Partially Supported"
    UNSUPPORTED = "Unsupported"


class GroundabilityItem(BaseModel):
    capability: str
    classification: Groundability
    evidence: str


class Requirements(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_name: str
    problem_statement: str
    target_audience: str
    scope: list[str]
    must_answer_topics: list[str]
    must_refuse_topics: list[str]
    tone: str = "professional"
    required_tools: list[str] = Field(default_factory=list)
    unsupported_requirements: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class AgentDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent_name: str
    description: str
    system_prompt: str
    target_audience: str
    knowledge_base: dict[str, Any]
    chunk_size: int = 800
    chunk_overlap: int = 100
    retrieval_top_k: int = 5
    similarity_threshold: float = 0.35
    selected_tools: list[str] = Field(default_factory=list)
    output_contract: str
    refusal_instructions: str
    citation_requirements: str


class EvaluationCase(BaseModel):
    test_id: str
    question: str
    category: str
    expected_answer: str
    expected_facts: list[str] = Field(default_factory=list)
    expected_source_documents: list[str] = Field(default_factory=list)
    should_refuse: bool = False


class CaseResult(BaseModel):
    test_id: str
    question: str
    category: str
    response: str
    should_refuse: bool
    refused: bool
    grounding: float
    factual_correctness: float
    source_relevance: float
    correct_refusal: float
    unsupported_claims: float
    overall: float
    explanation: str
    citations: list[str] = Field(default_factory=list)


class IterationChange(BaseModel):
    iteration: int
    failure_category: str
    change: str
    reason: str
    failures_addressed: list[str]
    score_before: float
    score_after: float | None = None


class FinalReport(BaseModel):
    agent_definition: AgentDefinition
    initial_score: float
    final_score: float
    per_category_scores: dict[str, float]
    per_test_results: list[CaseResult]
    iteration_history: list[IterationChange]
    remaining_failures: list[str]
    known_limitations: list[str]
    recommendations: list[str]
