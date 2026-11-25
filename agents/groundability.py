from core.models import Groundability, GroundabilityItem


class GroundabilityGuard:
    def classify(self, capabilities: list[str], documents: list[dict[str, str]]) -> list[GroundabilityItem]:
        corpus = "\n".join(
            f"{document['filename']} {document['text']}"
            for document in documents
        ).lower()
        results = []
        for capability in capabilities:
            words = [word.lower() for word in capability.split() if len(word) > 3]
            matches = sum(word in corpus for word in words)
            ratio = matches / max(1, len(words))
            if ratio >= 0.7:
                classification = Groundability.SUPPORTED
            elif ratio >= 0.35:
                classification = Groundability.PARTIALLY_SUPPORTED
            else:
                classification = Groundability.UNSUPPORTED
            evidence = (
                "Relevant terms appear in uploaded documents"
                if classification != Groundability.UNSUPPORTED
                else "No reliable supporting evidence found in uploaded documents"
            )
            results.append(GroundabilityItem(
                capability=capability,
                classification=classification,
                evidence=evidence,
            ))
        return results

