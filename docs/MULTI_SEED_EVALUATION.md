# Multi-Seed Research Evaluation

The repeated-seed runner trains independent candidate copies from the same
baseline and the same caller-supplied train/validation/test episode splits.
Only the training shuffle seed changes between runs.

## Reported results

For every seed, the report records validation eligibility and validation MSE.
Only candidates that pass the existing validation gate are evaluated by the
held-out robustness gate. The aggregate report includes the number of eligible
runs, the number passing robustness, the pass rate across all requested seeds,
and mean/population standard deviation of candidate test MSE for eligible runs.

## Interpretation and safeguards

- Seeds must be unique; split episode IDs must remain disjoint.
- Each candidate is trained from a deep copy; the baseline is not modified.
- Test results do not change training, candidate eligibility, or promotion.
- No candidate is selected or promoted by this runner.
- A repeated-seed pass rate is evidence about stability under this training
  procedure, not proof of generalization or a novel intelligence capability.
- Reusing one test set across many development cycles can lead to test-set
  overfitting. Keep a final untouched holdout for confirmatory evaluation.
- For this first model, seed variation changes minibatch order; the initial
  baseline weights are held fixed. It is not a full sweep over initialization,
  data generation, or environment randomness.
