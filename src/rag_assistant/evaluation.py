"""Small ranking metrics for checking retrieval results."""


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Return the fraction of the first k results that are relevant."""
    if k < 1:
        raise ValueError('k must be at least 1.')
    return sum(item in relevant for item in retrieved[:k]) / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Return the fraction of all relevant items found in the first k."""
    if k < 1:
        raise ValueError('k must be at least 1.')
    if not relevant:
        return 0.0
    return sum(item in relevant for item in retrieved[:k]) / len(relevant)


def mean_reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """Score the rank of the first relevant result (zero if none is found)."""
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0