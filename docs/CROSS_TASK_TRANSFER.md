# Cross-Task Transfer Experiment v1

## Question

Does pretraining a recurrent UEL model on one synthetic sequence family improve learning on another, compared with training the same architecture only on the target task?

## Controlled comparison

- Evaluate both directions: delayed-order → variable-token and variable-token → delayed-order.
- The transfer and target-only arms use identical architecture, identical initial weights, and identical target train/validation/test episodes.
- The transfer arm receives source-task training, then target-task fine-tuning. The control receives only target-task training.
- Report target validation and test episode-end MSE separately. Validation is the primary comparison; test is descriptive and must not be used to tune settings.
- No model is selected, promoted, or deployed by this experiment.

## Limitations

This is a small synthetic transfer experiment, not evidence of general transfer, broad reasoning, or real-world intelligence. A negative transfer delta means the transfer arm scored worse on that metric. Results require repeated seeds and independent task distributions before drawing robust conclusions.
