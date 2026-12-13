# Weather Persistence Baseline v1

## Purpose
This is the first reference forecast for the weather research track. For each
test target hour, it predicts temperature using the previous exact hour's
observed temperature (the persistence baseline).

## Evaluation rules
- Test targets only contribute to reported metrics.
- Earlier training/validation observations may provide historical context for
  test forecasts, matching a real forecasting setup.
- A predecessor must be from the same grid-cell subject and exactly one hour
  earlier.
- Missing predecessor or target temperatures are skipped and counted.
- MAE and RMSE are reported in degrees Celsius.
- Evaluation fails clearly if there are no usable test pairs.

## Interpretation and limitations
This is not a trained model and does not update NEXUS-CORE weights. Persistence
is a deliberately simple baseline; a learned model must beat it on the same
chronological test split to demonstrate predictive value. The result is only
meaningful when the imported source data, review decisions, and grid/time
coverage are appropriate. Open-Meteo archive values may be reanalysis/model
products rather than independent station ground truth.
