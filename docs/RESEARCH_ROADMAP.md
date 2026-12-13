# Research Roadmap

## Hypothesis

A coordinated experience loop—event-conditioned state prediction, evidence-linked memory, and prediction-error-guided review—may improve generalization and adaptation over simpler predictors. This is unverified.

## Experiment 001: synthetic environment

State: \(s_t=[m_t,l_t,g_t]\), each variable clipped to [0, 100].

- \(m_t\): soil-moisture variable
- \(l_t\): light variable
- \(g_t\): abstract growth score

Actions: WATER, WAIT, MORE_LIGHT, LESS_LIGHT.

\[
m_{t+1}=\operatorname{clip}(0.9m_t+20W_t-3,0,100)
\]
\[
l_{t+1}=\operatorname{clip}(l_t+12U_t-12D_t,0,100)
\]
\[
g_{t+1}=\operatorname{clip}\left(g_t+0.02\frac{\max(0,m_{t+1}-20)\max(0,l_{t+1}-20)}{80},0,100\right)
\]

Here \(W_t\), \(U_t\), and \(D_t\) indicate watering, increasing light, and decreasing light. This is a synthetic software testbed, not a biological model or real-world growing guide.

## Baselines

- **A:** basic state predictor.
- **B:** predictor plus rolling episodic memory.
- **C:** predictor plus memory and explicit event representation.
- **D:** state + event + episodic-memory predictor (combined UEL input ablation). EAM-guided candidate adaptation is a separate follow-up experiment and is not measured by this A/B/C/D run.

Use identical episode splits and comparable compute. Split by episode/source rather than adjacent rows to reduce leakage.

## Metrics

- One-step state prediction error.
- Generalization to held-out initial states and action sequences.
- Response to controlled interventions from identical initial states.
- Memory retention and interference.
- Adaptation benefit versus regression/forgetting.
- Uncertainty calibration.
- Runtime and memory cost.

## Experimental discipline

1. Fix random seeds and record configurations/model versions.
2. Keep train, validation, and test episodes separate.
3. Do not tune on the final test set.
4. Report negative and null results.
5. Run ablations to identify component contributions.
6. Do not infer causation from passive correlation alone.

## Stages

1. Reproducible simulator and tests.
2. Baseline predictor and metrics.
3. Rolling-memory baseline.
4. Event-conditioned predictor.
5. EAM candidate review and sandboxed adaptation.
6. Literature/prior-art review across world models, causal learning, neuro-symbolic systems, continual learning, and memory-augmented learning.
7. Only after evidence, consider integration behind a provider interface in SS-NEXUS.
