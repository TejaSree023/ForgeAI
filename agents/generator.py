from core.models import AgentDefinition
from tools.registry import ToolRegistry


class AgentGenerator:
    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def generate(
        self,
        brief: str,
        requirements: dict,
        kb_directory: str = "data",
    ) -> AgentDefinition:
        selected = self.registry.select(brief)
        name = requirements.get("project_name", "ForgeAI Agent")
        return AgentDefinition(
            agent_name=name,
            description=f"Grounded assistant generated for: {brief}",
            system_prompt=(
                f"You are {name}, a grounded assistant. "
                "Answer only from retrieved uploaded evidence. Cite source filenames "
                "and relevant section numbers or headings when shown in the evidence. "
                "If evidence is missing or ambiguous, say that the information is not "
                "supported and ask for the relevant document. Never invent facts."
            ),
            target_audience=requirements.get("target_audience", "End users"),
            knowledge_base={"directory": kb_directory, "retrieval": "lexical-index"},
            chunk_size=800,
            chunk_overlap=100,
            retrieval_top_k=5,
            similarity_threshold=0.35,
            selected_tools=selected,
            output_contract="Answer with a concise conclusion, evidence summary, and citations.",
            refusal_instructions="Refuse unsupported claims and requests outside the documented scope.",
            citation_requirements=(
                "Use [source: filename, section number or heading] citations for "
                "substantive claims when section details are present; otherwise cite "
                "the filename."
            ),
        )
