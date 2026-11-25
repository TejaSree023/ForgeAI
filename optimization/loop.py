from core.models import AgentDefinition, CaseResult, IterationChange


CATEGORIES = ("Retrieval miss", "Prompt defect", "Hallucination", "Wrong refusal")


def classify_failure(result: CaseResult) -> str:
    if result.should_refuse and not result.refused:
        return "Wrong refusal"
    if result.grounding < 0.5:
        return "Retrieval miss"
    if result.unsupported_claims > 0:
        return "Hallucination"
    if result.factual_correctness < 0.5 or result.source_relevance < 0.5:
        return "Prompt defect"
    return "Prompt defect"


class CriticOptimizer:
    def __init__(self, target_score: float = 0.78, max_iterations: int = 3) -> None:
        if max_iterations > 3:
            raise ValueError("Optimization is limited to three iterations")
        self.target_score = target_score
        self.max_iterations = max_iterations

    def optimize(
        self,
        agent: AgentDefinition,
        initial_results: list[CaseResult],
        evaluation_fn,
    ) -> tuple[AgentDefinition, list[CaseResult], list[IterationChange]]:
        results = initial_results
        history: list[IterationChange] = []
        before = sum(result.overall for result in results) / max(1, len(results))

        for iteration in range(1, self.max_iterations + 1):
            if before >= self.target_score:
                break

            categories = sorted(set(classify_failure(result) for result in results if result.overall < 0.78))
            if not categories:
                break

            category = categories[0]
            change = self._change_for_category(category)
            if category == "Retrieval miss":
                agent.chunk_size = max(400, agent.chunk_size - 100)
                agent.chunk_overlap = min(agent.chunk_overlap + 50, agent.chunk_size // 2)
                agent.retrieval_top_k = min(agent.retrieval_top_k + 2, 10)
            elif category == "Prompt defect":
                agent.system_prompt += " Structure every answer around evidence and explicit uncertainty."
            elif category == "Hallucination":
                agent.refusal_instructions += " Do not state any fact without retrieved evidence."
            elif category == "Wrong refusal":
                agent.refusal_instructions += " Refuse only claims outside the documented scope; answer documented scope clearly."

            after_results = evaluation_fn(agent)
            after = sum(result.overall for result in after_results) / max(1, len(after_results))
            failures_addressed = [
                result.test_id for result in results
                if classify_failure(result) == category
            ]
            history.append(IterationChange(
                iteration=iteration,
                failure_category=category,
                change=change,
                reason=f"Targeted optimization for {category} based on measured failures.",
                failures_addressed=failures_addressed,
                score_before=round(before, 3),
                score_after=round(after, 3),
            ))
            results = after_results
            if after <= before:
                break
            before = after
            if before >= self.target_score:
                break
        return agent, results, history

    def _change_for_category(self, category: str) -> str:
        if category == "Retrieval miss":
            return "Reduced chunk size, increased overlap and retrieval top-k."
        if category == "Prompt defect":
            return "Added explicit evidence-first response instructions."
        if category == "Hallucination":
            return "Strengthened evidence-required refusal instructions."
        return "Refined the distinction between unsupported and documented scope."
