# EAM Review Queue

## Purpose

The EAM review queue connects experience scoring to an explicit review backlog.
Each observed transition receives prediction-error, novelty, and evidence-conflict
signals. The queue keeps the highest-priority items and uses FIFO ordering when
priorities are equal.

## Capacity behavior

The queue has a configurable fixed capacity. If it is full, a new item replaces
the lowest-priority item only when its priority is strictly higher. Otherwise
the new item is rejected and the caller receives `review_queued=False`.
This prevents an unbounded review backlog but means operators should monitor
rejections and choose capacity based on workload.

## Safety and interpretation

Queue priority is a review heuristic, not a truth score or a measure of
importance in the outside world. A queued item is not automatically used for
training. Human or separately governed evaluation must inspect provenance,
verification status, contradictions, and held-out performance before any
candidate update is considered. Queue operations never modify model parameters.
