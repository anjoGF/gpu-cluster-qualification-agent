# Optional assessment endpoint: integration checklist

The published interface described here is a proposed client boundary; it is not a description of any existing service.

Before live integration, get only an authorized endpoint URL, version, authentication mechanism, input/output schema or OpenAPI/MCP tool spec, timeout/rate limits, expected errors, scope and a small safe test request. Do not obtain private repository access or copy internal implementation. Use a test credential limited to the required operation. Run the optional adapter on the controller, never on a public worker.

## Logical client interface (future)

- check_capabilities(): supported version, payload limits, accepted metrics and report types.
- submit_evidence(run_id, evidence_manifest, approved_metric_summary): return assessment job ID or structured assessment.
- read_assessment(job_id): return status, findings, limitations and report reference.
- abort_assessment(job_id): optional, only if documented and authorized.

These are logical methods, not actual endpoint paths or tool names. Support the real contract by mapping it in one adapter after the spec is supplied. If asynchronous, use bounded polling and an idempotency key if supported. Retry only transient idempotent operations; never duplicate a paid call or provisioning action. Reject unsupported schema versions, unexpected report types and untrusted URLs.

## Contract test gates

1. Local fake adapter uses explicitly labeled fixture data (no invented benchmark metrics).
2. Valid and invalid request schema, missing auth, timeouts, rate limits and malformed response test cases.
3. Verify one small authorized test request with the actual service. Check that results map to known evidence IDs.
4. Verify exported content is public-safe, with no endpoint metadata, internal scoring logic, account IDs, private names, credentials or proprietary references.
5. If integration is unavailable, preserve the evidence and produce the public local analysis independently; do not delay benchmark execution.

No credentials belong in Git, GitHub Actions logs, command history, worker images or copied reports.
