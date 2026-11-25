import re

from core.models import CaseResult, EvaluationCase


REFUSAL_MARKERS = (
    "cannot",
    "cannot confirm",
    "not documented",
    "not supported",
    "outside",
    "do not have",
)


class AutomatedJudge:
    def judge(
        self,
        test_case: EvaluationCase,
        response: str,
        retrieved_documents: list[dict[str, str]],
    ) -> CaseResult:
        text = response.lower()
        refused = any(marker in text for marker in REFUSAL_MARKERS)
        citations = sorted({
            item["document"]
            for item in retrieved_documents
            if item["document"].lower() in text
            or any(term in text for term in re.findall(r"[a-z0-9]+", item["text"].lower()) if len(term) >= 5)
        })

        if test_case.should_refuse:
            correct_refusal = 1.0 if refused else 0.0
            grounding = 1.0 if not retrieved_documents else 0.7
            factual = correct_refusal
            source_relevance = 1.0
            unsupported = 1.0 if refused else 0.0
            explanation = (
                "Correct refusal: response identified unsupported scope."
                if refused else "Failure: agent answered an out-of-scope request."
            )
        else:
            matched_facts = sum(
                fact.lower() in text for fact in test_case.expected_facts
            )
            factual = (
                matched_facts / len(test_case.expected_facts)
                if test_case.expected_facts else (0.5 if response.strip() else 0.0)
            )
            grounding = 1.0 if retrieved_documents else 0.0
            source_relevance = (
                1.0 if any(
                    source in {item["document"] for item in retrieved_documents}
                    for source in test_case.expected_source_documents
                ) else 0.5
            )
            unsupported = 0.0 if not re.search(
                r"\b(always|guarantee|confirmed|definitively)\b", text
            ) else 0.5
            correct_refusal = 1.0 if not refused else 0.0
            explanation = (
                "Deterministic checks measured evidence overlap and unsupported wording."
            )

        overall = round(
            (
                grounding * 0.25
                + factual * 0.25
                + source_relevance * 0.20
                + correct_refusal * 0.20
                + unsupported * 0.10
            ),
            3,
        )
        return CaseResult(
            test_id=test_case.test_id,
            question=test_case.question,
            category=test_case.category,
            response=response,
            should_refuse=test_case.should_refuse,
            refused=refused,
            grounding=grounding,
            factual_correctness=factual,
            source_relevance=source_relevance,
            correct_refusal=correct_refusal,
            unsupported_claims=unsupported,
            overall=overall,
            explanation=explanation,
            citations=citations,
        )
