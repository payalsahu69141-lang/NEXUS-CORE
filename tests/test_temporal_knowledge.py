from datetime import datetime, timedelta, timezone

import pytest

from nexus_core.knowledge import Claim
from nexus_core.temporal_knowledge import (
    TemporalClaim,
    TemporalKnowledgeBase,
)


UTC = timezone.utc
T0 = datetime(2026, 1, 1, tzinfo=UTC)
T1 = datetime(2026, 2, 1, tzinfo=UTC)
T2 = datetime(2026, 3, 1, tzinfo=UTC)


def record(eid, obj, recorded, start, end=None, supersedes=()):
    return TemporalClaim(
        evidence_id=eid,
        claim=Claim("service", "status", obj, f"source-{eid}", 0.8, True),
        recorded_at=recorded, valid_from=start, valid_until=end,
        supersedes=tuple(supersedes),
    )


def test_validity_window_is_distinct_from_recorded_time():
    base = TemporalKnowledgeBase([
        record("old", "open", T0, T0, T1)
    ])
    assert len(base.active_at("service", "status", T0 + timedelta(days=10))) == 1
    assert base.active_at("service", "status", T1) == ()
    assert len(base.history_for("service", "status")) == 1


def test_superseding_record_preserves_old_history():
    base = TemporalKnowledgeBase([record("old", "open", T0, T0)])
    base.add(record("new", "closed", T1, T1, supersedes=("old",)))
    at_old = base.active_at("service", "status", T0 + timedelta(days=5))
    at_new = base.active_at("service", "status", T2)
    assert [item.evidence_id for item in at_old] == ["old"]
    assert [item.evidence_id for item in at_new] == ["new"]
    assert len(base.history_for("service", "status")) == 2


def test_supersession_is_not_effective_before_new_validity_begins():
    future_start = T2
    base = TemporalKnowledgeBase([record("old", "open", T0, T0)])
    base.add(record("new", "closed", T1, future_start, supersedes=("old",)))
    assert [x.evidence_id for x in base.active_at("service", "status", T1)] == ["old"]
    assert [x.evidence_id for x in base.active_at("service", "status", T2)] == ["new"]


def test_view_reports_supersession_and_activity_separately():
    base = TemporalKnowledgeBase([record("old", "open", T0, T0)])
    base.add(record("new", "closed", T1, T1, supersedes=("old",)))
    views = base.view_at("service", "status", T2)
    old_view = next(item for item in views if item.record.evidence_id == "old")
    assert old_view.active is True
    assert old_view.superseded_by == ("new",)


def test_duplicate_or_unknown_supersession_is_rejected():
    base = TemporalKnowledgeBase([record("old", "open", T0, T0)])
    with pytest.raises(ValueError, match="duplicate"):
        base.add(record("old", "closed", T1, T1))
    with pytest.raises(ValueError, match="already exist"):
        base.add(record("new", "closed", T1, T1, supersedes=("missing",)))


def test_invalid_intervals_and_naive_datetimes_are_rejected():
    with pytest.raises(ValueError, match="later"):
        record("bad", "closed", T0, T1, T0)
    with pytest.raises(ValueError, match="timezone-aware"):
        record("bad2", "closed", datetime(2026, 1, 1), T0)


def test_query_requires_timezone_aware_datetime():
    base = TemporalKnowledgeBase()
    with pytest.raises(ValueError, match="timezone-aware"):
        base.view_at("service", "status", datetime(2026, 1, 1))
