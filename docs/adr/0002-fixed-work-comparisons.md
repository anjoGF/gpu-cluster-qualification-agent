# ADR-0002: Fixed work and global batch for training comparison

**Status:** Accepted for the DDP worker and experiment protocol; GPU-level validation pending.

**Context:** Comparing tokens per second between distributed configurations is misleading when model, input, optimizer, precision, sequence length or effective global batch changes. Gradient accumulation is relevant to memory and communication behavior but can change the optimization problem if not controlled.

**Decision:** Use a fixed global batch, sequence length, dataset token stream, model dimensions, optimizer configuration, initialization seed and measurement step count for direct performance comparisons. Derive the required accumulation factor from world size and microbatch size, reject indivisible configurations, and allocate disjoint target tokens across ranks. Report aggregate tokens per second using defined measured wall time and separately record loss, GPU memory and topology. Distinguish strong scaling, weak scaling and context-specific tuning as different experiments.

**Alternatives considered:**
- Highest achievable throughput with arbitrary batch changes: useful for a separately labeled capacity-tuning study, not for the primary matched comparison.
- Synthetic token-only benchmarking: useful as a diagnostic smoke test but insufficient for real-data training claims.
- Unmatched hardware or network topology: may be a legitimate platform comparison but cannot isolate the GPU model as the causal variable.

**Consequences:** Plans may be rejected for nondivisible effective batches and some GPU configurations may not support equivalent workload settings. Additional validation is needed before conclusions about training stability, numerical correctness or convergence. Actual results are published only with complete evidence and limitations.
