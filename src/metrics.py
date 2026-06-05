from __future__ import annotations

import numpy as np


def _prepare_rankings(
    ranked_labels: np.ndarray | list[list[int]],
    query_labels: np.ndarray | list[int],
    k: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    rankings = np.asarray(ranked_labels)
    queries = np.asarray(query_labels)
    if rankings.ndim != 2:
        raise ValueError("ranked_labels must be a 2D array.")
    if queries.ndim != 1:
        raise ValueError("query_labels must be a 1D array.")
    if len(rankings) != len(queries):
        raise ValueError("ranked_labels and query_labels must contain the same number of queries.")
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    return rankings, queries, min(k, rankings.shape[1])


def precision_at_k(
    ranked_labels: np.ndarray | list[list[int]],
    query_labels: np.ndarray | list[int],
    k: int,
) -> float:
    rankings, queries, k = _prepare_rankings(ranked_labels, query_labels, k)
    relevance = rankings[:, :k] == queries[:, None]
    return float(relevance.mean())


def recall_at_k(
    ranked_labels: np.ndarray | list[list[int]],
    query_labels: np.ndarray | list[int],
    k: int,
    relevant_counts: np.ndarray | list[int] | None = None,
) -> float:
    rankings, queries, k = _prepare_rankings(ranked_labels, query_labels, k)
    relevance = rankings[:, :k] == queries[:, None]
    if relevant_counts is None:
        totals = (rankings == queries[:, None]).sum(axis=1)
    else:
        totals = np.asarray(relevant_counts)
    valid = totals > 0
    if not np.any(valid):
        return 0.0
    return float((relevance.sum(axis=1)[valid] / totals[valid]).mean())


def mAP_at_k(
    ranked_labels: np.ndarray | list[list[int]],
    query_labels: np.ndarray | list[int],
    k: int,
    relevant_counts: np.ndarray | list[int] | None = None,
) -> float:
    rankings, queries, k = _prepare_rankings(ranked_labels, query_labels, k)
    relevance = rankings[:, :k] == queries[:, None]
    if relevant_counts is None:
        totals = (rankings == queries[:, None]).sum(axis=1)
    else:
        totals = np.asarray(relevant_counts)

    cumulative_hits = np.cumsum(relevance, axis=1)
    ranks = np.arange(1, k + 1)
    precision_by_rank = cumulative_hits / ranks
    denominators = np.minimum(totals, k)
    valid = denominators > 0
    if not np.any(valid):
        return 0.0
    average_precision = np.zeros(len(queries), dtype=np.float32)
    average_precision[valid] = (
        precision_by_rank[valid] * relevance[valid]
    ).sum(axis=1) / denominators[valid]
    return float(average_precision[valid].mean())


def map_at_k(
    ranked_labels: np.ndarray | list[list[int]],
    query_labels: np.ndarray | list[int],
    k: int,
    relevant_counts: np.ndarray | list[int] | None = None,
) -> float:
    return mAP_at_k(ranked_labels, query_labels, k, relevant_counts)


def retrieval_report(
    ranked_labels: np.ndarray | list[list[int]],
    query_labels: np.ndarray | list[int],
    ks: list[int],
    relevant_counts: np.ndarray | list[int] | None = None,
) -> dict[str, float]:
    report: dict[str, float] = {}
    for k in ks:
        report[f"precision@{k}"] = precision_at_k(ranked_labels, query_labels, k)
        report[f"recall@{k}"] = recall_at_k(ranked_labels, query_labels, k, relevant_counts)
        report[f"mAP@{k}"] = mAP_at_k(ranked_labels, query_labels, k, relevant_counts)
    return report

