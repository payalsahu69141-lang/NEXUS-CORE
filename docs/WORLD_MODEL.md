# UEL World Model

## Scope

The first World Model API wraps the existing `UELCore` transition predictor.
It provides bounded multi-step rollouts and comparisons of alternative action
sequences from the same initial state and context.

## API

- `UELWorldModel.rollout(state, actions, context=())` predicts a sequence.
- `UELWorldModel.compare_scenarios(state, scenarios, context=())` runs two or
  more named action sequences from a shared initial condition.
- `max_horizon` bounds the number of predicted steps per sequence.

## Interpretation limits

Every state after the initial state is a model prediction. Scenario comparisons
are hypothetical model outputs, not observed outcomes and not proof of causal
effects. A multi-step rollout feeds predictions back into the model, so errors
can compound with horizon. The current transition model is trained and evaluated
first on a synthetic plant simulator; it is not a general-purpose world model.

The wrapper does not train the model, update weights, execute actions in the
real world, or authorize external tools. Predictions must be verified against
held-out observations before claims about accuracy or usefulness are made.
