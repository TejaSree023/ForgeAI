import re

from core.llm import LLMClient
from core.models import Requirements


class IntakeInterviewer:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()

    def generate(self, brief: str, documents: list[dict[str, str]]) -> Requirements:
        document_summary = "\n\n".join(
            f"[{document['filename']}]\n{document['text'][:3000]}"
            for document in documents
        )
        if self.llm.fallback_active:
            lower = brief.lower()
            is_hr = "hr" in lower or "leave" in lower or "employee" in lower
            is_procurement = any(word in lower for word in ("spare", "inventory", "procurement", "supplier"))
            if is_hr:
                name = "HR Policy Assistant"
                audience = "Employees and HR staff"
                scope = ["Leave", "Attendance", "Holidays", "Employee benefits"]
                refuse = ["Payroll calculations", "Legal advice", "Individual disciplinary decisions"]
            elif is_procurement:
                name = "Ship-Spares Procurement Assistant"
                audience = "Procurement staff and vessel operations"
                scope = ["Part availability", "Inventory quantities", "Supplier information", "Procurement policy"]
                refuse = ["Unsupported prices", "Delivery commitments", "Invented supplier claims"]
            else:
                name = "ForgeAI Generated Assistant"
                audience = "Intended end users"
                scope = ["Only topics evidenced in uploaded documents"]
                refuse = ["Questions outside the uploaded knowledge base"]
            return Requirements(
                project_name=name,
                problem_statement=brief,
                target_audience=audience,
                scope=scope,
                must_answer_topics=scope,
                must_refuse_topics=refuse,
                tone="professional",
                required_tools=["csv_lookup", "calculator"] if is_procurement else [],
                unsupported_requirements=[],
                assumptions=["Generated using deterministic fallback; external LLM refinement unavailable."],
            )
        prompt = (
            "Create a requirements JSON object. Ask at most five clarification questions "
            "but include no extra keys. Unsupported requirements must be identified honestly."
        )
        try:
            result = self.llm.generate_json(prompt, f"Brief:\n{brief}\n\nDocuments:\n{document_summary}")
            requirements = Requirements.model_validate(result)
            lower = brief.lower()
            if "hr" in lower or "leave" in lower or "employee" in lower:
                if requirements.project_name.lower() in {
                    "forgeai generated assistant",
                    "assistant",
                    "generated assistant",
                }:
                    organization = re.search(
                        r"\bfor\s+([A-Z][A-Za-z0-9&.-]+)",
                        brief,
                        flags=re.IGNORECASE,
                    )
                    organization_name = organization.group(1) if organization else ""
                    requirements.project_name = (
                        f"{organization_name} HR Policy Assistant"
                        if organization_name
                        else "HR Policy Assistant"
                    )
                if requirements.target_audience.lower() in {
                    "intended end users",
                    "end users",
                    "intended users",
                }:
                    requirements.target_audience = "Employees and managers"
            return requirements
        except Exception:
            return Requirements(
                project_name="ForgeAI Generated Assistant",
                problem_statement=brief,
                target_audience="Intended end users",
                scope=["Topics supported by uploaded documents"],
                must_answer_topics=["Uploaded document topics"],
                must_refuse_topics=["Topics not supported by uploaded documents"],
                assumptions=["Deterministic fallback used after hosted LLM failure."],
            )

    def clarification_questions(self, requirements: Requirements) -> list[str]:
        questions = [
            f"Are there policies or documents about {topic} that were not uploaded?"
            for topic in requirements.unsupported_requirements[:5]
        ]
        return questions[:5]

