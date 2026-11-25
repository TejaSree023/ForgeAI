from core.models import AgentDefinition, CaseResult, FinalReport, IterationChange


def build_report(
    agent: AgentDefinition,
    initial_results: list[CaseResult],
    final_results: list[CaseResult],
    history: list[IterationChange],
) -> FinalReport:
    def average(results: list[CaseResult]) -> float:
        return round(sum(result.overall for result in results) / max(1, len(results)), 3)

    initial_score = average(initial_results)
    final_score = average(final_results)
    category_scores = {}
    categories = sorted(set(result.category for result in final_results))
    for category in categories:
        subset = [result for result in final_results if result.category == category]
        category_scores[category] = average(subset)

    remaining = [
        f"{result.test_id}: {result.explanation}"
        for result in final_results if result.overall < 0.78
    ]
    return FinalReport(
        agent_definition=agent,
        initial_score=initial_score,
        final_score=final_score,
        per_category_scores=category_scores,
        per_test_results=final_results,
        iteration_history=history,
        remaining_failures=remaining,
        known_limitations=[
            "Lexical retrieval is used unless a hosted embedding provider is integrated.",
            "A hosted LLM is required for fluent semantic generation and semantic judging.",
            "No external service result is treated as verified when credentials are unavailable.",
        ],
        recommendations=[
            "Configure a hosted LLM and embedding provider for production runs.",
            "Expand source documents and add domain-specific evaluation cases.",
            "Use human review before operational deployment.",
        ],
    )
