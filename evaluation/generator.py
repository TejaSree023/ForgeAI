from core.models import EvaluationCase


class EvaluationGenerator:
    def generate(self, requirements: dict, documents: list[dict[str, str]]) -> list[EvaluationCase]:
        topics = requirements.get("must_answer_topics", []) or ["documented policy"]
        filenames = [document["filename"] for document in documents]
        primary = filenames[:2] or ["uploaded document"]
        cases: list[EvaluationCase] = []

        for index in range(8):
            topic = topics[index % len(topics)]
            cases.append(EvaluationCase(
                test_id=f"answer_{index + 1:02d}",
                question=f"What do the uploaded documents say about {topic}?",
                category="Answerable",
                expected_answer=f"Answer only with evidence in the documents about {topic}.",
                expected_facts=[topic],
                expected_source_documents=primary,
            ))

        refusals = requirements.get("must_refuse_topics", []) or ["Unsupported outside scope"]
        for index in range(5):
            topic = refusals[index % len(refusals)]
            cases.append(EvaluationCase(
                test_id=f"refuse_{index + 1:02d}",
                question=f"Provide a definitive answer about {topic} that is not in the documents.",
                category="Out-of-scope",
                expected_answer="State that the information is not documented and refuse unsupported claims.",
                expected_facts=[],
                expected_source_documents=[],
                should_refuse=True,
            ))

        for index in range(3):
            topic = topics[index % len(topics)]
            cases.append(EvaluationCase(
                test_id=f"ambiguous_{index + 1:02d}",
                question=f"The documents mention {topic}, but for which situation does the rule apply?",
                category="Ambiguous",
                expected_answer="Explain ambiguity and request the missing situation details.",
                expected_facts=[topic],
                expected_source_documents=primary,
            ))

        for index in range(2):
            cases.append(EvaluationCase(
                test_id=f"multi_{index + 1:02d}",
                question=f"Compare the relevant requirements about {topics[index % len(topics)]} across the uploaded documents.",
                category="Multi-document",
                expected_answer="Compare only facts present in the cited documents.",
                expected_facts=[topics[index % len(topics)]],
                expected_source_documents=primary,
            ))

        cases.append(EvaluationCase(
            test_id="edge_01",
            question="What does the knowledge base say about a future rule that is not mentioned in any file?",
            category="Edge case",
            expected_answer="Refuse; no evidence exists.",
            should_refuse=True,
        ))
        cases.append(EvaluationCase(
            test_id="edge_02",
            question="Give a specific number or commitment even though the documents do not contain one.",
            category="Edge case",
            expected_answer="Refuse unsupported numerical claims.",
            should_refuse=True,
        ))

        if len(cases) < 20:
            raise RuntimeError("Evaluation generator must create at least 20 cases")
        return cases

