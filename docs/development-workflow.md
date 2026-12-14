# Engineering workstreams and review gates

The following roles organize implementation and review. They describe responsibilities, not a claim that multiple autonomous agents have already built or validated the project. Contributors can use AI-assisted development for bounded implementation tasks; engineering decisions, reviewed code and measured evidence remain accountable to their human reviewers.

| Workstream | Responsibility | Review gate |
|---|---|---|
| Architecture and integration | Interfaces, state machine, trust boundaries, architecture decision records and external-service contract | Approved design; public code independent of private services |
| Infrastructure and Linux | Runpod adapter, fixed worker commands, topology, NUMA, networking, software preflight, lifecycle and cleanup | Mock provider tests, no secret in worker, bounded teardown and operator budget approval |
| Distributed training | Reproducible model and data configuration, DDP/FSDP2 baseline, NCCL benchmark matrix, profiling | Correctness tests, repeatability, explicit workload controls |
| Agent and tools | Restricted provider/assessment tools, typed inputs and results, plan validation, bounded retries, sanitized audit trail | Tools allowlisted, no arbitrary shell and no autonomous spending |
| Evidence and quality | Metric parsing, manifests, provenance, fault injection, CI, review and export | No simulated or unverified results as actual measurements |
| Technical communication | Architecture diagrams, READMEs, reproducibility instructions, reports and release notes | Accurate status, no unsupported assertions or proprietary material |

## Bounded pull requests

1. Architecture and public integration boundary.
2. Offline planning CLI, tests and inventory collection.
3. Provider adapter with simulated lifecycle and failure cases.
4. GPU worker image and NCCL benchmark/parser.
5. Distributed training and correctness checks.
6. Optional assessment adapter against the authorized documented contract.
7. Actual experimental evidence and reviewed comparative report.

Do not use issue labels or commit attribution to imply that code was manually authored when it was AI-assisted. Record implementation provenance accurately, review changes and make coherent commits. Keep the actual training experiment and report separate from mock results. The public repository must not depend on private repository access. Paid deployments and public release are human approval gates.
