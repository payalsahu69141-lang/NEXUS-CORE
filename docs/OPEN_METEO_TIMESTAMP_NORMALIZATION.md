# Open-Meteo Timestamp Normalization Fix

Open-Meteo archive responses can contain timezone-naive hourly strings when a
timezone parameter is used. The adapter now preserves timestamps that already
carry an explicit UTC offset and otherwise requires the response's
`utc_offset_seconds` value. It never assumes the phone's local timezone or
silently treats an unspecified timestamp as UTC.

For deterministic UTC imports, request the archive with `timezone=GMT` (or
`timezone=UTC`) and retain the response's `utc_offset_seconds` and
`timezone` metadata alongside the original response. The offset is used only
to make the returned local clock time unambiguous; the original source URI and
collection timestamp remain attached to each evidence record.
