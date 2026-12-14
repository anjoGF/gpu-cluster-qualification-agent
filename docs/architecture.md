# Architecture and trust boundaries

## Scope

Build the public experimental client and worker from scratch. Do not clone, import, depend on, or publish a private backend. The backend is optional and replaceable; treat it as an external API service. Public execution must still support a local analysis path if that endpoint is unavailable.

```mermaid
flowchart TD
    U[Operator approves plan and budget] --> C[Controller and run ledger]
    C --> P[Provider adapter]
    P --> A[GPU environment A]
    P --> B[GPU environment B]
    A --> E[Private evidence store]
    B --> E
    E --> V[Deterministic validation]
    V --> X[Optional assessment API adapter]
    V --> L[Local analysis]
    X --> R[Review and approved export]
    L --> R
    R --> G[Public results via reviewed Git commit]
```

## Controller vs. worker

Controller stays in a trusted operator environment. It maintains resource IDs, sequence of states, budget limit and deadlines. A worker on each GPU environment receives only a workload configuration and short-lived scoped artifact-upload capability when implemented; no provider-wide token or private assessment credential is sent to a GPU worker. It runs fixed, version-pinned commands with a timeout, collects per-rank logs and telemetry, and returns an evidence bundle.

Expected states: plan -> approved -> provisioned -> preflight -> executing -> collected -> verified -> assessment -> review -> published. Failures can transition to teardown and investigation. Every provider resource must be tracked and terminated when no longer needed. Do not use autonomous payment, no arbitrary shell execution through an agent, no automatic public upload.

## MCP boundary

MCP is a tool protocol, not the underlying performance measurement engine. The controller may use an authorized provider MCP server or explicit API adapter for supported operations. Implement allowlisted tools, validate tool arguments, log sanitized operation metadata and require operator approval for cost-bearing provisioning. Do not presume an MCP service exists: a conventional HTTP assessment API can be adapted behind the same contract. Treat tool outputs and remote logs as untrusted data, never instructions. Keep server address and auth outside the repo.

## Evidence model

A run ID associates immutable configuration, source commit, software versions, non-identifying hardware topology, completed test records, timing/units, data provenance, failure notes and SHA-256 checksums. Use explicit statuses: planned, mock, failed, partially measured, measured, reviewed. Only actual measured and reviewed material is eligible for publication.
