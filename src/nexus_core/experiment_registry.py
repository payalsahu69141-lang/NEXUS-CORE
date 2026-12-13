"""Append-only provenance registry for completed NEXUS-CORE training runs."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import uuid
from typing import Any, Sequence


@dataclass(frozen=True)
class ExperimentRunRecord:
    """Immutable, JSON-safe metadata for one completed training experiment.

    Model weights and executable objects are deliberately not stored here.
    """

    run_id: str
    created_at: str
    dataset_fingerprint: str
    seed: int
    config: tuple[tuple[str, int | float | str], ...]
    example_counts: tuple[tuple[str, int], ...]
    episode_ids: tuple[tuple[str, tuple[str, ...]], ...]
    metrics: tuple[tuple[str, float], ...]
    eligible_for_staging: bool
    excluded_unverified: int
    schema_version: int = 1

    def __post_init__(self) -> None:
        if not self.run_id or any(ch in self.run_id for ch in "\r\n"):
            raise ValueError("run_id must be a non-empty single-line string")
        try:
            datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        except (TypeError, ValueError) as exc:
            raise ValueError("created_at must be an ISO-8601 timestamp") from exc
        if len(self.dataset_fingerprint) != 64:
            raise ValueError("dataset_fingerprint must be a SHA-256 hex digest")
        try:
            int(self.dataset_fingerprint, 16)
        except ValueError as exc:
            raise ValueError("dataset_fingerprint must be hexadecimal") from exc
        if self.schema_version != 1:
            raise ValueError("unsupported experiment record schema version")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer")
        if not isinstance(self.eligible_for_staging, bool):
            raise ValueError("eligible_for_staging must be boolean")
        if self.excluded_unverified < 0:
            raise ValueError("excluded_unverified cannot be negative")

        for name, pairs in (
            ("config", self.config),
            ("example_counts", self.example_counts),
            ("episode_ids", self.episode_ids),
            ("metrics", self.metrics),
        ):
            keys = [key for key, _ in pairs]
            if len(keys) != len(set(keys)):
                raise ValueError(f"{name} contains duplicate keys")

        for key, value in self.config:
            if not isinstance(key, str) or not isinstance(value, (str, int, float)):
                raise ValueError("config values must be JSON scalar values")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("config numeric values must be finite")
        for key, value in self.example_counts:
            if not isinstance(key, str) or not isinstance(value, int) or value < 0:
                raise ValueError("example counts must be non-negative integers")
        for key, values in self.episode_ids:
            if not isinstance(key, str) or any(not isinstance(v, str) for v in values):
                raise ValueError("episode IDs must be strings")
        for key, value in self.metrics:
            if not isinstance(key, str) or not math.isfinite(float(value)):
                raise ValueError("metrics must be finite numbers")

    @classmethod
    def from_training_report(
        cls,
        report: Any,
        *,
        run_id: str | None = None,
        created_at: str | None = None,
    ) -> "ExperimentRunRecord":
        """Capture provenance and metrics from a TrainingRunReport."""
        candidate = report.candidate_result
        config = tuple(sorted({
            "seed": report.config.seed,
            "epochs": report.config.epochs,
            "batch_size": report.config.batch_size,
            "learning_rate": report.config.learning_rate,
            "train_fraction": report.config.train_fraction,
            "validation_fraction": report.config.validation_fraction,
            "test_fraction": report.config.test_fraction,
            "min_verified_examples": report.config.min_verified_examples,
            "min_relative_improvement": report.config.min_relative_improvement,
            "device": report.config.device,
        }.items()))
        counts = tuple(sorted({
            "training": report.training_examples,
            "validation": report.validation_examples,
            "test": report.test_examples,
        }.items()))
        episodes = tuple(sorted({
            "training": tuple(sorted(report.training_episode_ids)),
            "validation": tuple(sorted(report.validation_episode_ids)),
            "test": tuple(sorted(report.test_episode_ids)),
        }.items()))
        metrics = tuple(sorted({
            "baseline_validation_mse": candidate.baseline_validation_mse,
            "candidate_validation_mse": candidate.candidate_validation_mse,
            "baseline_test_mse": report.baseline_test_mse,
            "candidate_test_mse": report.candidate_test_mse,
        }.items()))
        return cls(
            run_id=run_id or uuid.uuid4().hex,
            created_at=created_at or datetime.now(timezone.utc).isoformat(),
            dataset_fingerprint=report.dataset_fingerprint,
            seed=report.config.seed,
            config=config,
            example_counts=counts,
            episode_ids=episodes,
            metrics=metrics,
            eligible_for_staging=report.eligible_for_staging,
            excluded_unverified=report.excluded_unverified,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible representation."""
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "created_at": self.created_at,
            "dataset_fingerprint": self.dataset_fingerprint,
            "seed": self.seed,
            "config": dict(self.config),
            "example_counts": dict(self.example_counts),
            "episode_ids": {key: list(values) for key, values in self.episode_ids},
            "metrics": dict(self.metrics),
            "eligible_for_staging": self.eligible_for_staging,
            "excluded_unverified": self.excluded_unverified,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExperimentRunRecord":
        if payload.get("schema_version") != 1:
            raise ValueError("unsupported experiment record schema version")
        return cls(
            run_id=payload["run_id"],
            created_at=payload["created_at"],
            dataset_fingerprint=payload["dataset_fingerprint"],
            seed=payload["seed"],
            config=tuple(sorted(payload["config"].items())),
            example_counts=tuple(sorted(payload["example_counts"].items())),
            episode_ids=tuple(sorted(
                (key, tuple(values)) for key, values in payload["episode_ids"].items()
            )),
            metrics=tuple(sorted(
                (key, float(value)) for key, value in payload["metrics"].items()
            )),
            eligible_for_staging=payload["eligible_for_staging"],
            excluded_unverified=payload["excluded_unverified"],
            schema_version=payload["schema_version"],
        )


class JsonlExperimentRegistry:
    """Single-writer, append-only JSONL registry for experiment metadata."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def read_all(self) -> tuple[ExperimentRunRecord, ...]:
        """Read records in append order; malformed lines fail loudly."""
        if not self.path.exists():
            return ()
        records: list[ExperimentRunRecord] = []
        seen: set[str] = set()
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = ExperimentRunRecord.from_dict(json.loads(line))
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"invalid experiment registry record at line {line_number}"
                    ) from exc
                if record.run_id in seen:
                    raise ValueError(f"duplicate run_id in registry: {record.run_id}")
                seen.add(record.run_id)
                records.append(record)
        return tuple(records)

    def append(self, record: ExperimentRunRecord) -> None:
        """Append one new record; existing records are never rewritten."""
        if not isinstance(record, ExperimentRunRecord):
            raise TypeError("record must be an ExperimentRunRecord")
        existing_ids = {item.run_id for item in self.read_all()}
        if record.run_id in existing_ids:
            raise ValueError(f"run_id already exists: {record.run_id}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(
            record.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded + "\n")
            handle.flush()
            os.fsync(handle.fileno())
