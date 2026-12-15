# Evidence Provenance Audit v1

`nexus_core.provenance_audit.audit_evidence_provenance(records)` creates a
read-only report for normalized `EvidenceRecord` objects.

It reports:
- Source name and URI components (scheme and host), without fetching the URI.
- Collection time and observation time, including whether the observation time
  is later than collection time.
- Whether the stored SHA-256 digest matches a recomputation from normalized
  evidence content.
- Missing observation timestamps and duplicate content hashes.

## Limits

This is a metadata and integrity audit, not a truth or quality certificate.
A matching hash only detects mismatch against the stored digest; it does not
prove that the original source was accurate or that the record was not already
incorrect when first imported. URI scheme/host extraction does not verify that
a site exists or that its content supports the record.

The current evidence schema does not contain a source snapshot-update timestamp.
The audit therefore does not calculate source freshness. Do not substitute
collection time or observation time for a source update timestamp.

The audit does not inspect review decisions, accept or reject evidence, or
change training eligibility. It performs no network requests and no training.
