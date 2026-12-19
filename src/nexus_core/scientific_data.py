"""Domain-neutral records and leakage-aware transition building for scientific data."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from typing import Iterable, Mapping

SUPPORTED_DOMAINS = frozenset({"engineering", "bio_science", "human_science", "environment"})


@dataclass(frozen=True)
class ScientificObservation:
    """Provenance-bearing structured numeric observation.

    Human-science records must be public, aggregate or anonymized, and
    non-personal before entering this schema.
    """
    dataset_id: str
    record_id: str
    entity_id: str
    episode_id: str
    domain: str
    timestamp: str
    features: Mapping[str, float]
    units: Mapping[str, str]
    source: str
    license_id: str
    verified: bool = False
    action: str = "OBSERVE"

    def __post_init__(self) -> None:
        for name in ("dataset_id", "record_id", "entity_id", "episode_id", "source", "license_id"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must be non-empty")
        if self.domain not in SUPPORTED_DOMAINS:
            raise ValueError(f"domain must be one of {sorted(SUPPORTED_DOMAINS)}")
        if not self.action.strip():
            raise ValueError("action must be non-empty")
        try:
            parsed = datetime.fromisoformat(self.timestamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("timestamp must be ISO-8601") from exc
        if parsed.tzinfo is None:
            raise ValueError("timestamp must include a timezone")
        if not self.features:
            raise ValueError("features must not be empty")
        clean: dict[str, float] = {}
        for key, raw in self.features.items():
            if not key.strip():
                raise ValueError("feature names must be non-empty")
            value = float(raw)
            if not math.isfinite(value):
                raise ValueError(f"feature {key!r} must be finite")
            clean[key] = value
        if set(self.units) - set(clean):
            raise ValueError("units may only describe declared features")
        if any(not unit.strip() for unit in self.units.values()):
            raise ValueError("unit labels must be non-empty")
        object.__setattr__(self, "features", clean)
        object.__setattr__(self, "units", dict(self.units))


@dataclass(frozen=True)
class ScientificTransition:
    dataset_id: str
    domain: str
    entity_id: str
    episode_id: str
    timestamp: str
    feature_names: tuple[str, ...]
    units: tuple[str, ...]
    previous_state: tuple[float, ...]
    action: str
    observed_next_state: tuple[float, ...]
    source: str
    license_id: str


def build_scientific_transitions(
    observations: Iterable[ScientificObservation],
    *,
    feature_names: tuple[str, ...],
    verified_only: bool = True,
    max_gap_seconds: float | None = None,
) -> list[ScientificTransition]:
    """Build adjacent transitions within dataset/domain/entity/episode groups.

    Unverified rows remain in their episode as barriers, so no synthetic
    transition can bridge over a rejected or unreviewed observation.
    """
    if not feature_names or len(set(feature_names)) != len(feature_names):
        raise ValueError("feature_names must be non-empty and unique")
    if max_gap_seconds is not None and (
        not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0
    ):
        raise ValueError("max_gap_seconds must be finite and positive")
    groups: dict[tuple[str, str, str, str], list[ScientificObservation]] = {}
    for item in observations:
        missing = set(feature_names) - set(item.features)
        if missing:
            raise ValueError(f"record {item.record_id} missing features: {sorted(missing)}")
        key = (item.dataset_id, item.domain, item.entity_id, item.episode_id)
        groups.setdefault(key, []).append(item)

    result: list[ScientificTransition] = []
    for (dataset_id, domain, entity_id, episode_id), records in sorted(groups.items()):
        records.sort(key=lambda item: datetime.fromisoformat(item.timestamp.replace("Z", "+00:00")))
        for previous, current in zip(records, records[1:]):
            if verified_only and (not previous.verified or not current.verified):
                continue
            previous_time = datetime.fromisoformat(previous.timestamp.replace("Z", "+00:00"))
            current_time = datetime.fromisoformat(current.timestamp.replace("Z", "+00:00"))
            if previous_time == current_time:
                raise ValueError(f"duplicate timestamp in episode {episode_id}")
            if (
                max_gap_seconds is not None
                and (current_time - previous_time).total_seconds() > max_gap_seconds
            ):
                # A long outage is a sequence boundary, not an ordinary transition.
                continue
            for feature in feature_names:
                if previous.units.get(feature) != current.units.get(feature):
                    raise ValueError(f"inconsistent unit for feature {feature!r}")
            result.append(ScientificTransition(
                dataset_id=dataset_id, domain=domain, entity_id=entity_id,
                episode_id=episode_id, timestamp=current.timestamp,
                feature_names=feature_names,
                units=tuple(current.units.get(name, "unspecified") for name in feature_names),
                previous_state=tuple(previous.features[name] for name in feature_names),
                action=previous.action,
                observed_next_state=tuple(current.features[name] for name in feature_names),
                source=current.source, license_id=current.license_id,
            ))
    return result
