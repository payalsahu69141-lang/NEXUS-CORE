# Experience Alignment Mechanism (EAM)

## Experience record

Represent one transition as:

\[
E_t=(S_t,C_t,A_t,P_t,O_t,\delta_t)
\]

- \(S_t\): previous state or state estimate
- \(C_t\): context
- \(A_t\): event/intervention
- \(P_t\): predicted outcome
- \(O_t\): observed outcome
- \(\delta_t=O_t-P_t\): prediction residual

Store provenance, timestamp, model version, uncertainty, and verification status alongside each record.

## Candidate review signals

For normalized state variables:

\[
e_t=\frac{1}{d}\sum_{i=1}^{d}|O_{t,i}-P_{t,i}|
\]

Novelty may be estimated as:

\[
n_t=1-\max_j \operatorname{Similarity}(z_t,m_j)
\]

A conflict signal \(c_t\) should come from explicit evidence/claim comparison, not an unsupported model impression.

A candidate review priority is:

\[
q_t=w_e e_t+w_n n_t+w_c c_t
\]

Weights require validation-set calibration. The score prioritizes investigation; it is not proof and does not directly authorize updates.

## Update protocol

1. Record experience without overwriting prior evidence.
2. Compute prediction-error, novelty, and conflict signals.
3. Propose a candidate memory/model update.
4. Evaluate against validation episodes and regression tests.
5. Compare with the previous stable version and simple baselines.
6. Keep, revise, or reject the candidate; preserve version history and rollback.

## Initial objective

Experiment 001 begins with state-prediction mean-squared error:

\[
L_{state}=\frac{1}{d}\sum_{i=1}^{d}(\hat{s}_{t+1,i}-s_{t+1,i})^2
\]

Other objectives are deferred until individually defined and testable.
