# Repeated-Seed Sequential Retention v1

## Purpose

Repeat the existing two-task sequential-retention diagnostic across independent
model seeds and independently generated synthetic task datasets. Report each
seed's result plus population mean and standard deviation for forgetting and
replay retention gain.

## Protocol

- Each run generates disjoint Task A and Task B train/test episodes.
- Each run uses a separately initialized model determined by its model seed.
- The existing retention experiment compares sequential Task B fine-tuning
  with a simple Task A + Task B rehearsal baseline.
- Reported aggregates are descriptive; they do not select, promote, or deploy
  a model. Do not tune settings against these test metrics.
- Preserve a separate untouched task distribution for confirmatory evaluation.

## Important limitation

The replay baseline receives additional Task A examples during Stage B and
may perform more optimizer updates because its combined dataset is larger.
This is not a compute-matched comparison. Results are limited to two simple,
synthetic tasks and do not establish general continual learning or real-world
memory retention.
