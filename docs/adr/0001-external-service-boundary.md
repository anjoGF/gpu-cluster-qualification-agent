# ADR-0001: Public worker and optional external assessment service

**Status:** Accepted for the public project; integration implemented only after an authorized contract is supplied.

**Context:** The project must demonstrate infrastructure engineering in independently runnable, publicly inspectable code while allowing a future external analysis service. A remote GPU worker needs repeatable command execution and evidence capture, not unrestricted access to the controller's provider or service credentials.

**Decision:** Place the provider adapter and optional assessment client in the trusted controller. Keep worker command templates versioned and fixed, use scoped run-specific artifact transport, and maintain deterministic local evidence validation. The public CLI and worker must run without an external service. Keep real endpoint details and auth out of public Git. Operator must explicitly approve provisioning and any public release.

**Alternatives considered:**
- Remote worker holding full provider/analysis credentials: rejected due to credential scope and security consequences.
- Hard dependency on proprietary implementation: rejected because it prevents independent reproduction and creates disclosure risk.
- Agent with arbitrary shell authority: rejected because it undermines reproducibility, safety and auditability.

**Consequences:** Additional adapter and evidence-contract work is needed. Testing can proceed with local fixtures while actual provider and analysis integrations remain unavailable. The artifact boundary enables future service integration without importing private source code.
