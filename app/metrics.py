from __future__ import annotations


def retrieval_metrics(retrieved_ids: list[str], relevant_ids: list[str], k: int | None = None) -> dict:
    k = k or len(retrieved_ids)
    ranked = retrieved_ids[:k]
    relevant = set(relevant_ids)
    hits = [chunk_id for chunk_id in ranked if chunk_id in relevant]
    reciprocal_rank = 0.0
    for rank, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            reciprocal_rank = 1.0 / rank
            break
    return {
        f"recall@{k}": len(set(hits)) / len(relevant) if relevant else None,
        f"precision@{k}": len(hits) / len(ranked) if ranked else 0.0,
        "mrr": reciprocal_rank,
    }


def classification_metrics(gold: list[str], predicted: list[str]) -> dict:
    labels = ["ANSWER", "ABSTAIN", "CONFLICT"]
    if len(gold) != len(predicted):
        raise ValueError("gold and predicted must have equal lengths")
    per_class = {}
    f1s = []
    for label in labels:
        tp = sum(g == label and p == label for g, p in zip(gold, predicted))
        fp = sum(g != label and p == label for g, p in zip(gold, predicted))
        fn = sum(g == label and p != label for g, p in zip(gold, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": sum(g == label for g in gold)}
        f1s.append(f1)
    return {
        "accuracy": sum(g == p for g, p in zip(gold, predicted)) / len(gold) if gold else 0.0,
        "status_macro_f1": sum(f1s) / len(f1s),
        "per_class": per_class,
    }
