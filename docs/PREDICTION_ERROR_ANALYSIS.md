# Predictive Error Analysis

The `error_analysis.py` module summarizes residuals from recorded experiences.
Residual is defined as observed state minus predicted state.

It reports:
- overall mean absolute error (MAE), root mean squared error (RMSE),
  mean signed error (bias), and maximum absolute error;
- the same metrics grouped by action;
- the same metrics grouped by state dimension;
- the number of unverified records excluded by default.

Errors are expressed in the original state units (0..100). Unverified records
are excluded unless the caller explicitly opts in. Empty eligible datasets are
rejected rather than silently producing misleading zero scores.

This module is descriptive only. It does not explain why an error occurred,
estimate causal effects, calculate confidence intervals, train the model, or
change model parameters. A later learning stage must use separate training and
validation data, preserve an untouched test set, and compare candidates against
a stable baseline before any human-approved promotion.
