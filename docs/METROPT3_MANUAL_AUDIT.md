# MetroPT-3 Manual GitHub Actions Audit

This workflow is manual-only. It does not run on every push and does not train
NEXUS-CORE. Start it only when you are ready to download the approximately
208 MB public UCI archive and spend GitHub Actions runner time.

## Start the workflow

1. Open the repository's **Actions** tab.
2. Select **MetroPT-3 manual data audit**.
3. Select **Run workflow** on the `main` branch.
4. Keep the timezone input as `Europe/Lisbon` unless the dataset's timestamp
   documentation has been independently checked and a different timezone is
   justified.
5. Start the run and wait for it to finish.

The runner downloads and extracts the UCI archive, computes SHA-256 hashes,
and runs the streaming structural audit. It uploads only the text audit report
as a short-lived artifact (7 days); the raw archive and CSV are not uploaded
or committed to Git.

A failed audit is a stop condition, not a reason to weaken the checks. A
successful structural audit still does **not** establish trusted provenance,
correct units, event semantics, or scientific validity. Keep all observations
unverified until a maintainer reviews those points and approves a
chronological train/validation/test protocol. No training or model promotion
is performed by this workflow.

For local download and audit instructions, see [METROPT3_DOWNLOAD.md](./METROPT3_DOWNLOAD.md).
