# Runtime agent design (proposed)

## Roles and responsibilities

There is one coordinating assessment agent, with deterministic tools and workers. Specialist execution stages can be modeled as services, not independent LLMs. Use an LLM to propose and summarize, never to manufacture measurement values or bypass constraints.

| Stage | Input | Output | Constraints |
|---|---|---|---|
| Planner | Workload objective, platform selection, test matrix, spending cap and time limit | Typed comparison plan | Dry run; no provisioning without approval |
| Infrastructure controller | Approved plan | Allocation IDs, image digest, lifecycle state | Provider tool allowlist, idempotency when supported, bounded resource lifetime, verified teardown |
| Benchmark worker | Immutable signed/verified workload configuration | Preflight, NCCL logs, PyTorch metrics, status and artifact checksums | Fixed command templates, least privilege, no provider-wide or analysis credentials |
| Verifier | Raw private evidence | Validated metric records, errors, comparable run groups | Unit checks, schema and hashes, run/metric IDs; reject missing or mock data |
| Assessment adapter | Approved structured evidence | Findings and external report reference, if configured | Documented API/MCP contract; authenticated controller only; no assumption of external service |
| Report compiler | Validated records, analysis and limits | Versioned review artifact | No auto-publication; human review of public data and conclusions |

## Proposed execution trace

Use structured local events keyed by run ID, stage, timestamp, attempt and status. Redact service URLs, account identifiers, credentials and result bodies not approved for publication. Provide stable error categories and explicit state transitions so an operator can trace each action, distinguish failure from progress, and rerun a safe subset.

The plan must state actual resource choices and caps. Tool responses and logs are untrusted data, never instructions. Before a paid deployment, obtain operator approval of the actual resource availability and cost. After every run, verify resource termination with the provider. No external analysis operation is required for independently collecting and validating experimental evidence.

## Implementation status

No live agent, provider or external service has been connected in the offline scaffold. Planned tool capabilities below are logical operations, not actual server tool names: plan, request approval, provision approved resources, preflight, execute approved benchmark, collect artifacts, validate manifest, terminate resources, assess evidence, prepare export. Implement only the subset available under the separately authorized contract. A deterministic driver must be usable without an LLM or private endpoint.
