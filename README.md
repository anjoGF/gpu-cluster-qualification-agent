# GPU Cluster Qualification Agent

An independent engineering project for repeatable GPU infrastructure assessment across cloud environments. The goal is to deploy controlled workloads, collect auditable system and training evidence, and compare platform suitability using NVIDIA technologies and distributed AI frameworks.

**Status:** pre-integration planning and local scaffold; CUDA DDP worker draft is not GPU-validated. No cloud deployment, GPU benchmark, remote API connection, or performance result has been completed in this repository.

## Engineering problem

How do GPU topology, collective communication, model training behavior, and operating cost change between equally sized GPU configurations? Can an agent coordinate the evaluation reproducibly across environments, while retaining a verifiable record of its actions and measurements?

## Architecture

- Controller: configuration validation, dry-run plans, execution state, bounded resource lifetimes, run identifiers and evidence manifest.
- Linux worker: diagnostics and fixed benchmark commands inside isolated GPU environments.
- Provider adapter: target Runpod Pods initially; a later multi-node cluster experiment uses the same worker and evidence contract.
- Assessment adapter: optional external service, configured outside the repository; no backend implementation or credentials required to run the public tools.
- Results: reviewed measurements, records of limitations, reproducible configuration and an approved comparative assessment.

The controller is designed to use a model or MCP tools for constrained orchestration, while commands, measurements and validation remain deterministic.

## Run the local scaffold

Requires Python 3.11+; no packages, GPU or cloud account needed.

```bash
python -m gpuqual plan --config configs/comparison.json
python -m gpuqual demo --output local_runs/demo
python -m gpuqual inspect local_runs/demo/manifest.json
python -m unittest discover -s tests -v
```

The demo is explicitly marked simulated and has no benchmark values. It cannot pass the publication gate.

On an authorized Linux GPU worker, collect private inventory:

```bash
bash worker/collect_inventory.sh local_runs/inventory-001
```

Raw inventory is not publication-ready. Review it privately; only explicitly approved artifacts go into `results/`.

## Documentation

- [Architecture and trust boundaries](docs/architecture.md)
- [Runtime agent design](docs/agent-execution.md)
- [Development workstreams and review gates](docs/development-workflow.md)
- [Experiment protocol](docs/experiment-protocol.md)
- [DDP worker bring-up and measurement semantics](docs/ddp-worker.md)
- [Endpoint integration contract](docs/endpoint-contract.md)
- [Implementation milestones and launch runbook](docs/launch-plan.md)
- [Publication and evidence checklist](docs/publication.md)
- [Report template](docs/report-template.md)

## Planned technology stack

Linux, Bash, Python, NVIDIA CUDA, NVIDIA NCCL Tests, PyTorch DDP/FSDP2, NVIDIA Nsight Systems, DCGM, and MCP. Megatron Core and multi-node Slurm experiments are subsequent work, not implemented features.

## References

- [Runpod Pods](https://docs.runpod.io/pods/overview)
- [Runpod Instant Clusters](https://docs.runpod.io/instant-clusters)
- [Runpod MCP](https://docs.runpod.io/get-started/mcp-servers)
- [NVIDIA NCCL Tests](https://github.com/NVIDIA/nccl-tests)
- [PyTorch distributed tutorials](https://docs.pytorch.org/tutorials/distributed.html)
- [NVIDIA Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/)
- [NVIDIA DCGM Exporter](https://docs.nvidia.com/datacenter/cloud-native/gpu-telemetry/latest/dcgm-exporter.html)
- [Model Context Protocol](https://modelcontextprotocol.io/)

License selection is pending owner approval. Third-party software and datasets retain their respective licenses.
