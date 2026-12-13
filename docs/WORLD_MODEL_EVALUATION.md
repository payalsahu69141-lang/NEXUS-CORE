# World Model Rollout Evaluation v1

## Purpose

This evaluator measures open-loop multi-step prediction error against observed
transitions in caller-supplied held-out episodes. It reports MSE and MAE at
each horizon, making compounding prediction error visible rather than hiding
it inside one aggregate score.

## API

`evaluate_world_model_rollouts(world_model, episodes, max_horizon=None)`

Each episode is an ordered sequence of verified `Experience` records. The
records must be contiguous, have a single episode ID, and use a constant
context. The evaluator rolls forward using model predictions only; it does
not feed observed intermediate states back into the rollout.

## Interpretation and limits

- The caller must supply episodes that were not used for training or model
  selection. The evaluator cannot independently establish split provenance.
- Results are descriptive prediction metrics, not proof of causal effects,
  general intelligence, or real-world accuracy.
- The current world model is a synthetic-environment transition predictor.
- The current rollout interface holds context constant within an episode.
- This evaluator does not train, update, promote, or deploy model weights.
- Lower horizon errors do not guarantee reliable long-horizon behavior.

## Tests

`tests/test_world_model_evaluation.py` covers horizon metrics, unverified
records, episode continuity and identity, context consistency, and horizon
validation.
