"""Consolidate repeated verified episodes into reviewable pattern candidates.

This module proposes compact summaries; it never declares a pattern true,
rewrites old evidence, or promotes knowledge automatically.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Iterable

from .experience import Experience, STATE_DIM


@dataclass(frozen=True)
class ConsolidatedPattern:
    action: str
    state_bucket: tuple[int, ...]
    mean_residual: tuple[float, ...]
    residual_stddev: float
    sample_count: int
    episode_count: int
    source_episode_ids: tuple[str, ...]
    source_records: tuple[str, ...]
    confidence_score: float


@dataclass(frozen=True)
class ConsolidationReport:
    patterns: tuple[ConsolidatedPattern, ...]
    accepted_records: int
    excluded_unverified: int
    excluded_low_support: int


def _record_key(record: Experience, bucket_width: float) -> tuple[str, tuple[int, ...]]:
    bucket = tuple(int(value // bucket_width) for value in record.previous_state)
    return record.action, bucket


def consolidate_experiences(
    experiences: Iterable[Experience],
    *,
    min_support: int = 3,
    min_episodes: int = 2,
    bucket_width: float = 10.0,
) -> ConsolidationReport:
    """Create deterministic pattern candidates from verified records only.

    Confidence is a bounded engineering score combining support and residual
    consistency. It is not a calibrated probability or proof of causation.
    """
    if min_support < 1 or min_episodes < 1:
        raise ValueError("support thresholds must be positive")
    if not math.isfinite(bucket_width) or bucket_width <= 0:
        raise ValueError("bucket_width must be finite and positive")

    groups: dict[tuple[str, tuple[int, ...]], list[Experience]] = defaultdict(list)
    excluded = 0
    accepted = 0
    for record in experiences:
        if not isinstance(record, Experience):
            raise TypeError("consolidation accepts Experience records only")
        if not record.verified:
            excluded += 1
            continue
        groups[_record_key(record, bucket_width)].append(record)
        accepted += 1

    patterns: list[ConsolidatedPattern] = []
    low_support = 0
    for (action, bucket), records in sorted(groups.items()):
        episode_ids = tuple(sorted({record.episode_id for record in records}))
        if len(records) < min_support or len(episode_ids) < min_episodes:
            low_support += 1
            continue

        residuals = [record.residual for record in records]
        mean = tuple(
            sum(row[dimension] for row in residuals) / len(residuals)
            for dimension in range(STATE_DIM)
        )
        squared_distances = [
            sum((row[i] - mean[i]) ** 2 for i in range(STATE_DIM))
            for row in residuals
        ]
        variance = sum(squared_distances) / max(1, len(records) - 1)
        stddev = math.sqrt(variance)

        support_score = min(1.0, len(records) / (2.0 * min_support))
        consistency_score = 1.0 / (1.0 + stddev / 10.0)
        confidence = support_score * consistency_score
        record_ids = tuple(sorted(
            f"{record.episode_id}:{record.timestamp}" for record in records
        ))
        patterns.append(ConsolidatedPattern(
            action=action, state_bucket=bucket, mean_residual=mean,
            residual_stddev=stddev, sample_count=len(records),
            episode_count=len(episode_ids), source_episode_ids=episode_ids,
            source_records=record_ids, confidence_score=confidence,
        ))

    return ConsolidationReport(
        patterns=tuple(patterns), accepted_records=accepted,
        excluded_unverified=excluded, excluded_low_support=low_support,
    )
