from core.llm import LLMClient
from core.models import AgentDefinition
from retrieval.index import VectorIndex
from tools.registry import ToolRegistry


class GenericChatRunner:
    def __init__(
        self,
        llm: LLMClient | None = None,
        registry: ToolRegistry | None = None,
    ) -> None:
        self.llm = llm or LLMClient()
        self.registry = registry or ToolRegistry()

    def chat(
        self,
        agent: AgentDefinition,
        index: VectorIndex,
        question: str,
    ) -> tuple[str, list[dict[str, str]]]:
        retrieved = index.retrieve(question, agent.retrieval_top_k)
        if not retrieved:
            return (
                "I cannot answer this because no relevant uploaded document evidence "
                "was found. Please provide a relevant document or clarify the question.",
                [],
            )

        evidence = "\n\n".join(
            f"[source: {item['document']}]\n{item['text']}"
            for item in retrieved
        )
        system = (
            agent.system_prompt
            + "\n"
            + agent.refusal_instructions
            + "\n"
            + agent.citation_requirements
        )
        user = f"Evidence:\n{evidence}\n\nQuestion:\n{question}"

        if self.llm.fallback_active:
            answer = (
                "I found relevant uploaded evidence, but the hosted LLM is unavailable "
                "because no API key is configured. No unsupported claim is generated.\n\n"
                f"Retrieved evidence:\n{evidence}"
            )
        else:
            from core.exceptions import LLMUnavailableError
            try:
                answer = self.llm.generate(system, user, max_tokens=160)
            except LLMUnavailableError as exc:
                answer = f"LLM unavailable: {exc}. No unsupported claim was generated."
        return answer, retrieved
