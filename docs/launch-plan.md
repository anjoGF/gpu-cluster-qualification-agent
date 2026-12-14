# Readiness milestones and first experiment runbook

## Pre-integration milestone

- [x] Define project boundary, initial experiment protocol and publication policy.
- [x] Implement offline plan validation, mock evidence ledger, and read-only local Linux inventory collector.
- [ ] Review repository identity, license and public contents, then initialize the public repo.
- [ ] Implement provider adapter and restricted execution/teardown logic against current supported provider API/MCP tools.
- [ ] Implement worker image using a pinned GPU-compatible image, NCCL Tests and PyTorch training script; validate CPU tests and container build.
- [ ] Implement deterministic parsing, actual metric schemas, artifact checksums, and reviewed report export.
- [ ] Exercise simulated provider failures, timeout and resource cleanup. No GPU spending in CI.
- [ ] Prepare GPU availability and price check; select matching environments and approve budget.
- [ ] Freeze experiment configuration and commit before deployment.

## Endpoint handoff milestone

- [ ] Receive only endpoint specification and scoped test auth via an appropriate private setup.
- [ ] Map external contract in isolated optional adapter. Test using a local fake then one authorized live request.
- [ ] If service is unavailable, execute benchmark independently; do not block or alter the external service's workstream.

## First paid experiment (operator-approved)

1. Verify provider availability, costs, access and budget. Launch a single environment first.
2. Run preflight and compare GPU count, topology, driver and image with expectation. Stop on capability mismatch.
3. Run NCCL microbenchmark, a short real training smoke, then a matched timed workload. Collect raw logs privately.
4. Terminate the first environment and verify the provider reports teardown. Repeat identical protocol for the second configuration. Resource limits and deadlines must be enforced in code, not left to the agent.
5. Verify checksums, metrics, training correctness, repeats, and cost. Correlate observations with profiling. If a run failed, document it; rerun only with explicit budget allowance.
6. Optionally submit approved structured evidence to the authorized private assessment endpoint. Collect returned findings privately; if unavailable use the local report methodology.
7. Review report and artifact contents for secrets, proprietary logic, identifiers and unintended metadata. Publish only verified evidence via a reviewed commit/PR; tag a versioned release. No automated publishing from cloud worker.

## Definition of done for the first real release

A reviewer can reproduce the workload and understand the actual platforms, all configuration, completed measurement results, limitations, provenance and comparison rationale. No simulated results appear as measured. Public history contains no credentials or proprietary material. A clean checkout can run the offline tests, and a documented run can be repeated with explicitly approved hardware/budget.
