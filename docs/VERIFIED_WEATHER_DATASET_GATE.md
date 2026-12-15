# Verified Weather Dataset Gate v1

Use `nexus_core.weather_dataset_gate.build_verified_weather_dataset` when
preparing a weather dataset that must pass both local content-integrity and
human-review gates.

The wrapper:
1. Recomputes each evidence record's normalized SHA-256 digest.
2. Stops dataset construction if any record's digest does not match.
3. Orders review events by their timezone-aware `reviewed_at` timestamps.
4. Rejects conflicting review decisions for one evidence ID at the same time.
5. Delegates to the existing dataset builder, which excludes pending and
   rejected records and applies chronological train/validation/test splits.

## Safety and limits

- The wrapper never creates or edits review events.
- A review marked accepted is still a human review record, not proof of truth.
- A matching digest only verifies consistency with the stored digest; it does
  not authenticate the source or validate factual accuracy.
- No source freshness is inferred from collection or observation timestamps.
- No network access, model training, weight update, or automatic promotion occurs.
- This gate is an explicit API for verified dataset preparation; existing
  experimental callers of the lower-level builder remain unchanged.
