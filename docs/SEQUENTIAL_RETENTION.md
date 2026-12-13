# Sequential Learning & Retention v1

## Research question

After learning one task and then training on a second task, how much does
performance on the first task change? Does a simple rehearsal/replay baseline
reduce that change?

## Synthetic tasks

Task A uses a low input-state range and maps its first state dimension upward.
Task B uses a high input-state range and maps that dimension downward. Both
use the same action label, but occupy separated input regions. The task data
generator creates disjoint train/test episode IDs.

## Compared procedures

- Sequential fine-tuning: train on Task A, then train only on Task B.
- Replay baseline: train on Task A, then train on a combined Task A + Task B
  training set for the second stage.

Both procedures begin from the same model initialization and receive the same
first-stage Task A training. The model's episodic-summary input is disabled
so this experiment measures parameter retention, not within-episode memory.

## Metrics

The report includes Task A test MSE after Stage A, Task A and Task B test MSE
after Stage B, the same two scores for replay, and the change in Task A MSE
from its post-A score.

Positive forgetting means Task A error increased. Negative forgetting means
Task A error decreased. Replay retention gain is sequential Task A error minus
replay Task A error; positive values favor replay on this test.

## Limits

This is a two-task synthetic diagnostic, not a comprehensive continual-learning
benchmark. Replay receives additional Task A examples during Stage B, so it
is a rehearsal baseline rather than a parameter-matched method. No result
establishes human-like memory, general intelligence, or real-world retention.
Preserve a separate untouched benchmark before tuning methods against test
scores.
