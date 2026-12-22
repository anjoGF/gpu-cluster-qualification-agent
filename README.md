# GPU Cluster Qualification Agent

**Reproducible infrastructure assessment for distributed transformer training.**

This public engineering project investigates how GPU topology, collective communication, training behavior and infrastructure economics change across NVIDIA GPU environments. The system is designed to coordinate infrastructure assessment through restricted agent tools while collecting deterministic, auditable evidence from Linux and PyTorch workers.

**Development status:** offline planning and diagnostics are implemented and tested. A CUDA/NCCL-backed DDP worker is implemented as a draft and awaits GPU validation. Provider provisioning, live MCP integration, FSDP2, multi-node execution and measured comparison reports are not yet complete.

## Engineering objectives

- Compare homogeneous GPU configurations using **fixed work and effective global batch size** rather than unconstrained synthetic throughput.
- Diagnose topology, CPU/NUMA placement, GPU memory pressure, collective behavior, and computation/communication tradeoffs.
- Produce reproducible, versioned evidence with explicit measurement definitions, hardware/software provenance and known limitations.
- Separate deterministic workload execution from agent-assisted orchestration; keep paid deployment, credentials and publication under operator control.

## Architecture

```mermaid
flowchart TD
    O["Operator: workload, platform and budget"] --> P["Implemented: comparison planner"]
    P --> G{"Approval and constraints"}
    G -.-> C["Planned: provider / MCP lifecycle adapter"]
    C -.-> A["GPU environment A"]
    C -.-> B["GPU environment B"]
    A -.-> W["Draft: Linux diagnostics + DDP workers"]
    B -.-> W
    W -.-> E["Draft: rank checks; collection planned"]
    E -.-> X["Optional: authorized assessment adapter"]
    E -.-> L["Local analysis"]
    X -.-> R["Review and release"]
    L -.-> R
    R -.-> Q["Public, reviewed engineering evidence"]
```

Dashed edges denote planned integration or deployment flows. The offline planner, local diagnostic collector, and draft training worker do not provision cloud resources, contact an external assessment service, or publish results.

## Implementation status

| Component | Status | Technical evidence |
|---|---|---|
| Comparison planner and resource limits | Implemented, offline-tested | [CLI](gpuqual/__main__.py), [configuration](configs/comparison.json), [tests](tests/test_scaffold.py) |
| Linux and NVIDIA hardware diagnostics | Implemented, shell syntax-checked | [Inventory collector](worker/collect_inventory.sh) |
| Causal transformer DDP training worker | Implemented, GPU validation pending | [Worker](worker/train_ddp.py), [training controls](worker/training_plan.py), [bring-up protocol](docs/ddp-worker.md) |
| NCCL collective benchmarks and profiling | Classic table parser implemented/offline fixture-tested; runtime and measurements planned | [Parser guide](docs/nccl-table.md), [tests](tests/test_nccl_evidence.py), [experiment protocol](docs/experiment-protocol.md) |
| Provider lifecycle and MCP adapters | Local fake create/status, virtual deadlines and bounded cleanup recovery implemented/offline-tested; real provider and MCP planned | [Lifecycle fixture](docs/lifecycle-fixture.md), [runtime design](docs/agent-execution.md) |
| Rank evidence consistency | Implemented, offline fixture-tested; no GPU validation or provenance certification | [Validator](gpuqual/evidence.py), [tests](tests/test_evidence.py) |
| Source/config fingerprints | Implemented, offline-tested; fixed byte scope, not execution provenance | [Manifest guide](docs/source-manifest.md), [tests](tests/test_source_manifest.py) |
| Full evidence verification and comparison reports | Planned | [Release criteria](docs/engineering-quality.md), [report template](docs/report-template.md) |

No measured benchmark results or verified GPU configurations have been published. See [results](results/README.md) for the evidence boundary.

## Reproduce the offline workflow

Requires Python 3.11+; no third-party package, GPU, account or external API is needed.

```bash
git clone https://github.com/anjoGF/gpu-cluster-qualification-agent.git
cd gpu-cluster-qualification-agent
python -m unittest discover -s tests -v
python -m gpuqual plan --config configs/comparison.json
python -m gpuqual demo --output local_runs/demo
python -m gpuqual inspect local_runs/demo/manifest.json
```

The demo is explicitly marked **simulated**. It contains no performance measurements and cannot pass the publication gate. The output directory is local and excluded from version control.

On an authorized Linux GPU worker, collect private inventory:

```bash
bash worker/collect_inventory.sh local_runs/inventory-001
```

The [DDP worker bring-up guide](docs/ddp-worker.md) explains how to run an isolated CUDA smoke test and a controlled real-token experiment when a compatible GPU runtime is available. Raw data, logs, unreviewed results, and identifying metadata are not public evidence.

## Engineering documentation

| Topic | Design artifact |
|---|---|
| Control plane and trust boundaries | [Architecture](docs/architecture.md), [ADR-0001](docs/adr/0001-external-service-boundary.md) |
| Correctness of experimental comparisons | [Experiment protocol](docs/experiment-protocol.md), [ADR-0002](docs/adr/0002-fixed-work-comparisons.md) |
| Agent tools, state transitions and recovery | [Runtime agent design](docs/agent-execution.md) |
| Bring-up and measurement semantics | [DDP worker guide](docs/ddp-worker.md) |
| Quality, reproducibility and evidence | [Engineering quality standard](docs/engineering-quality.md), [Publication checklist](docs/publication.md) |
| Developer workflows and staged interoperability | [Developer workflow roadmap](docs/developer-workflows.md) |
| Delivery and integration | [Launch plan](docs/launch-plan.md), [Development workstreams](docs/development-workflow.md), [Endpoint contract](docs/endpoint-contract.md) |

## Technology scope

Implemented: Python, Bash and draft PyTorch/NCCL DDP. Planned: NVIDIA CUDA/NCCL Tests, Nsight Systems, DCGM, FSDP2, Runpod/MCP, and advanced Megatron Core and Slurm experiments. Actual support depends on verified hardware and software capabilities.

Reference documentation: [PyTorch distributed](https://docs.pytorch.org/tutorials/distributed.html), [NVIDIA NCCL Tests](https://github.com/NVIDIA/nccl-tests), [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/), [Runpod Pods](https://docs.runpod.io/pods/overview), [Runpod Instant Clusters](https://docs.runpod.io/instant-clusters), [Runpod MCP](https://docs.runpod.io/get-started/mcp-servers), [Model Context Protocol](https://modelcontextprotocol.io/).

License selection is pending owner approval. Third-party software and datasets retain their respective licenses.
