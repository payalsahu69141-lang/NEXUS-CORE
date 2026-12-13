# UEL Memory Generalization v1

## Research question

Does a short, within-episode history summary help predict outcomes when the
current state and action alone are insufficient?

This is narrower than persistent long-term memory. The existing episodic
buffer stores records, while training constructs a rolling mean of up to five
prior observed states within the current episode. The model receives that
summary as an optional input. These are distinct mechanisms and should not be
described as equivalent.

## Synthetic diagnostic task

The history task creates episodes with two hidden modes. The first observed
transition encodes the mode. Later transitions use the same current state and
WAIT action across modes, but the target differs according to the earlier
episode observation. The memory-enabled model can use the rolling history
summary; the no-memory ablation cannot.

The task is artificial and tests only whether the current implementation can
exploit a short history signal. It is not a real-world environment or evidence
of general intelligence.

## Evaluation

The evaluation trains two models with identical episode-disjoint train,
validation and test splits; the same random seed, optimizer settings, epoch
count, batch size, action vocabulary and hidden width; and memory disabled
versus enabled.

The report includes validation/test MSE, test MSE by hidden mode, relative
test-set difference, example counts and episode provenance. It does not
select, promote or deploy either model.

## Interpretation limits

- A positive result demonstrates performance on this constructed task only.
- A negative result may indicate the current summary or model is inadequate;
  it does not establish that all forms of memory are unhelpful.
- The two models have different input dimensions, so identical seeds do not
  make their initial parameter tensors identical.
- The task measures within-episode history, not cross-session memory retention
  or catastrophic forgetting. Those require a separate sequential-task
  benchmark.
- Repeated tuning against the same test set can overfit it. Preserve a final
  untouched holdout for confirmatory evaluation.
