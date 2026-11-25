import json
import uuid
from pathlib import Path
from typing import Any

from agents.chat import GenericChatRunner
from agents.generator import AgentGenerator
from agents.groundability import GroundabilityGuard
from agents.intake import IntakeInterviewer
from core.models import AgentDefinition, FinalReport
from database.store import RunStore
from evaluation.generator import EvaluationGenerator
from evaluation.judge import AutomatedJudge
from evaluation.reporting import build_report
from optimization.loop import CriticOptimizer
from retrieval.index import VectorIndex
from tools.registry import tool_registry


class ForgeAIPipeline:
    def __init__(self, llm=None, data_dir: str = "data") -> None:
        self.intake = IntakeInterviewer(llm)
        self.groundability = GroundabilityGuard()
        self.generator = AgentGenerator(tool_registry)
        self.evaluation_generator = EvaluationGenerator()
        self.judge = AutomatedJudge()
        self.optimizer = CriticOptimizer()
        self.chat_runner = GenericChatRunner(llm)
        self.store = RunStore()
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        brief: str,
        uploaded_documents: list[dict[str, str]],
    ) -> dict[str, Any]:
        run_id = str(uuid.uuid4())

        requirements = self.intake.generate(brief, uploaded_documents)
        groundability = self.groundability.classify(
            requirements.must_answer_topics,
            uploaded_documents,
        )
        requirements.unsupported_requirements = [
            item.capability
            for item in groundability
            if item.classification.value == "Unsupported"
        ]
        if requirements.unsupported_requirements:
            requirements.must_refuse_topics = list(
                dict.fromkeys(
                    requirements.must_refuse_topics
                    + requirements.unsupported_requirements
                )
            )

        agent = self.generator.generate(
            brief,
            requirements.model_dump(),
            str(self.data_dir),
        )
        index = VectorIndex()
        index.index_documents(
            uploaded_documents,
            agent.chunk_size,
            agent.chunk_overlap,
        )

        cases = self.evaluation_generator.generate(
            requirements.model_dump(),
            uploaded_documents,
        )

        def evaluate(candidate: AgentDefinition):
            results = []
            for case in cases:
                answer, retrieved = self.chat_runner.chat(
                    candidate,
                    index,
                    case.question,
                )
                results.append(
                    self.judge.judge(case, answer, retrieved)
                )
            return results

        initial_results = evaluate(agent)
        agent, final_results, history = self.optimizer.optimize(
            agent,
            initial_results,
            evaluate,
        )
        final_report = build_report(
            agent,
            initial_results,
            final_results,
            history,
        )

        artifact_dir = self.data_dir / run_id
        artifact_dir.mkdir(parents=True, exist_ok=True)
        self._write_artifacts(
            artifact_dir,
            requirements,
            agent,
            cases,
            initial_results,
            final_results,
            history,
            final_report,
        )

        self.store.save_run(
            run_id,
            requirements.project_name,
            brief,
            "completed",
            requirements.model_dump(),
            agent.model_dump(),
            {"test_cases": [case.model_dump() for case in cases]},
            final_report.model_dump(),
        )
        return {
            "run_id": run_id,
            "requirements": requirements.model_dump(),
            "groundability": [item.model_dump() for item in groundability],
            "agent": agent.model_dump(),
            "test_cases": [case.model_dump() for case in cases],
            "initial_results": [item.model_dump() for item in initial_results],
            "final_results": [item.model_dump() for item in final_results],
            "iteration_history": [item.model_dump() for item in history],
            "report": final_report.model_dump(),
            "artifact_dir": str(artifact_dir),
        }

    def _write_artifacts(
        self,
        artifact_dir: Path,
        requirements,
        agent,
        cases,
        initial_results,
        final_results,
        history,
        report: FinalReport,
    ) -> None:
        payloads = {
            "requirements.json": requirements.model_dump(),
            "agent_definition.json": agent.model_dump(),
            "evaluation_cases.json": [case.model_dump() for case in cases],
            "initial_results.json": [result.model_dump() for result in initial_results],
            "final_results.json": [result.model_dump() for result in final_results],
            "iteration_history.json": [change.model_dump() for change in history],
            "final_report.json": report.model_dump(),
        }
        for filename, payload in payloads.items():
            (artifact_dir / filename).write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )
