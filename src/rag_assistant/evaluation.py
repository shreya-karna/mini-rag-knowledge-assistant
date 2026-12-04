def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k < 1: raise ValueError('k must be at least 1')
    return sum(x in relevant for x in retrieved[:k]) / k

def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k < 1: raise ValueError('k must be at least 1')
    return sum(x in relevant for x in retrieved[:k]) / len(relevant) if relevant else 0.0

def mean_reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    return next((1.0 / i for i, x in enumerate(retrieved, 1) if x in relevant), 0.0)
