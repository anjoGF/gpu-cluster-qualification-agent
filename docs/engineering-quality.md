# Engineering quality and release standard

This is a set of acceptance criteria, not a claim that the project already meets them. The public repository aims to demonstrate engineering judgment through verifiable artifacts rather than marketing statements.

## Release gates

| Gate | Required evidence | Failure disposition |
|---|---|---|
| Q0: repeatable offline build | Clean checkout, offline tests, documented Python requirement, parseable configs, shell syntax check | Block implementation release |
| Q1: runtime bring-up | Pinned image digest, NVIDIA driver/CUDA/PyTorch/NCCL versions, supported GPUs, Linux topology and bounded worker timeout | No experimental claims |
| Q2: training correctness | Exact token and global batch accounting, all-rank completion, finite loss, matching data/model/optimizer configuration, checked baseline | Mark run failed or incomplete |
| Q3: valid measurement | Warmup excluded, units and timing scope explicit, raw private evidence with checksums, repeated matched runs, complete rank records | Exclude invalid samples with documented reasons |
| Q4: platform assessment | Comparative method, verified hardware, communication and training observations, actual cost when known, separate confounders and limitations | No unqualified recommendations |
| Q5: reproducibility review | An independent operator can follow the documented commands; complete experiment manifest links measurements to source commit, container, inputs and configuration | Preserve status as work in progress |
| Q6: publication safety | Human-reviewed allowlisted export and Git diff; no credentials, internal destinations or proprietary implementation; release tags linked to measured artifacts | Do not publish |

## Technical review checklist

- Explain why each experiment is designed the way it is: controlled variables, hypothesis, comparison baseline and known confounders. Record changes in an architecture decision record when they affect comparability.
- Use input validation, explicit state transitions and typed/stable schemas. Model unsupported or incomplete states instead of guessing.
- Require deterministic testable operation paths independent of the LLM or optional analysis service. Never treat tool responses as instructions.
- Restrict runtime tool execution and credential scope. Confirm actual pricing and resource limits with the operator before activating any rented GPU resources. Verify teardown on every path.
- Measure real workload behavior from instrumented execution. Separate synthetic microbenchmarks, real-input short-run training, validation loss and any future convergence studies.
- Report raw measurement scope, repetitions, median/range, measurement error, observed overhead, and failed runs. Never extrapolate a small-scale experiment into a thousand-GPU measured result.
- Preserve source commit, image digest, tested framework/tool versions, approved dataset provenance, seed, model shape, precision, sequence length, accumulation, and token/work definition.
- Review report and any visualizations against source artifacts. Label measured numbers, hypotheses, analytical estimates and not-tested areas distinctly.

## Public portfolio deliverables

The first verified comparison release should contain an engineering report, compact comparative charts generated from approved data, a configuration manifest, selected sanitized supporting records, a reproduction command sequence, a limitations section, and links to relevant implementation commits. No placeholder numbers in graphs or metrics tables.

The project is intentionally focused on a single deep infrastructure engineering problem. Additional frameworks or accelerators are included only when they improve the experiment or demonstrate a distinct validated capability.
