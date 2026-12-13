# Weather Experiment Runner v1

## Purpose
The runner composes the existing evidence-review, chronological dataset, and
persistence-baseline modules into one deterministic evaluation call.

## Workflow
1. Receive normalized evidence records and human review events.
2. Build chronological train/validation/test partitions using only accepted
   evidence.
3. Evaluate the untrained next-hour persistence baseline on test targets.
4. Return split counts, review exclusions, baseline MAE/RMSE, and a SHA-256
   experiment fingerprint.

## Fingerprint
The fingerprint covers normalized evidence fields, ordered review events, and
split fractions. It is an input-identity checksum, not proof that a source is
authentic or that an observation is true.

## Limitations
- No network fetching or automatic human review.
- No model training or weight updates.
- The persistence baseline is not a learned predictor.
- Meaningful real-world evaluation requires actual historical observations
  and documented review decisions.
- Open-Meteo archive data may be reanalysis/model-derived rather than
  independent weather-station ground truth.
