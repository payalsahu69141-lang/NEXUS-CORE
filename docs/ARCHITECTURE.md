# Unified Experience Learning (UEL) Architecture

## Objective

UEL is a research architecture coordinating experience representation, prediction, memory, verification, and controlled adaptation. Its value must be established experimentally.

## Conceptual pipeline

1. **Perception:** receive an observation \(x_t\).
2. **Representation:** infer a structured state or latent representation \(z_t\). Keep it distinct from simulator ground truth \(s_t\).
3. **Experience construction:** associate prior state, context, event/action, prediction, and observed outcome.
4. **Prediction:** estimate the next state conditioned on current state, event, and context.
5. **Verification:** compare prediction with the subsequent observation and record uncertainty.
6. **Memory:** retain episodic records and derive semantic relationships only when supported by evidence.
7. **Adaptation review:** prioritize candidate updates, evaluate them against held-out data, and preserve rollback.

## Data distinctions

| Symbol | Meaning |
|---|---|
| \(s_t\) | Environment/simulator ground-truth state (available in controlled experiments) |
| \(x_t\) | Raw observation/input |
| \(z_t\) | Learned internal representation |
| \(a_t\) | Event or intervention |
| \(M_t\) | Retrieved/persisted memory |
| \(\hat{s}_{t+1}\) | Predicted next state |

Never treat a latent estimate as ground truth.

## Memory layers

- **Episodic:** timestamped experiences with context, prediction, outcome, source, and verification status.
- **Semantic:** concepts and relationships with provenance, confidence, and contradiction links.
- **Procedural:** strategies/methods with version, evaluation results, and known limits.

The first experiment uses a deterministic rolling buffer. Learnable memory is deferred until the baseline is reproducible.

## EAM review signals

Prediction error, novelty, and evidence conflict can prioritize experiences for review. A combined score is only a triage signal; it is not proof that an experience is important or true and must not directly authorize parameter updates.

## Safety and deployment boundary

Initial research runs only in a local or simulated environment. Future integrations must separate proposals from execution, use least-privilege permissions, log tool calls, require human confirmation for consequential actions, and provide a pause/stop control. Unrestricted self-modification and uncontrolled real-world actuation are out of scope.
