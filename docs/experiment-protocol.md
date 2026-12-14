# Comparative GPU qualification experiment

## Objective

Characterize two equally sized NVIDIA GPU environments on Runpod for distributed transformer training. Initial candidate: H100 vs H200, subject to availability and cost. Use separate homogeneous allocations; avoid mixed GPU types in a single distributed training group. Start with one multi-GPU Pod per platform. A Pod with multiple GPUs is not a multi-node cluster. Extend to two-node homogeneous clusters only under an approved budget and equivalent topology.

## Before deployment

Choose actual GPU model/form factor, GPU count, provider tier, location when possible, maximum runtime, and maximum total spend. Record real rates immediately before approval. Capture immutable container digest, commit, driver, CUDA, PyTorch, NCCL versions and workload/dataset licenses. Verify both setups are available. Do not assume NVLink, InfiniBand, RDMA or FP8 availability; collect topology/capabilities and report what is detected.

## Test sequence

| Stage | Measurements / evidence |
|---|---|
| Preflight | GPU count/model, memory, driver, PCIe/NVLink topology, NUMA, CPU, storage, supported fabric, software versions |
| NCCL | AllReduce, AllGather, ReduceScatter; message-size sweep; latency, algorithm bandwidth, bus bandwidth, correctness |
| Training baseline | Small decoder-only model using a licensed dataset; fixed token budget, initial seed, sequence length, optimizer, precision and effective batch size |
| Distributed training | Same model/data and effective batch: 1-GPU reference then DDP; FSDP2 where memory/architecture supports a meaningful comparison |
| Profiling | NVTX/Nsight traces for representative steps; communication, overlap, GPU/CPU stalls and allocator behavior |
| Telemetry | GPU memory, utilization, power if exposed, per-rank step timing and errors; DCGM or supported alternatives |
| Resilience (optional) | Controlled restart from an approved checkpoint, correct optimizer progress, recovery time and lost work |
| Economics | Actual allocated GPU-hours, actual cost if obtained, useful non-padding tokens and throughput; cost per million tokens |
| Analysis | Compare matched runs; discuss platform and fabric confounders; never attribute all changes solely to GPU type |

Use three repeated measurements after warmup where budget permits. Record median/range plus individual observations; do not invent uncertainty or drop failed runs. Fixed work for platform throughput comparisons; report both throughput and loss behavior. For 1-to-N strong scaling keep work fixed and report efficiency; weak scaling is a separate experiment. Treat gradient accumulation as a configuration change; keep effective global batch size constant or explicitly document how the optimization problem changes. Synthetic input results, if any, are labeled microbenchmarks, not model convergence evidence.

## Metric definitions

- Throughput: count actual processed non-padding training tokens / active measured seconds; distinguish aggregate from per-GPU.
- Scaling efficiency: measured N-GPU aggregate throughput / (N × measured 1-GPU throughput) when the workload is comparable.
- GPU memory: per-rank peak allocated/reserved bytes vs. device capacity; separate framework and device metrics.
- Cost per million tokens: actual attributable cost / verified processed tokens × 1,000,000; identify billing interval and excluded expenses.
- NCCL algbw and busbw: use the tool's reported definitions; don't substitute link peak bandwidth.
- Loss: report matched validation method and comparable tokens; short smoke runs do not establish convergence.

When any required comparison input differs, explicitly label the result as a platform comparison rather than a controlled GPU-only attribution. No benchmark numbers exist until the tests execute.

## Reference sources

[NCCL Tests performance metrics](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md); [PyTorch distributed tutorials](https://docs.pytorch.org/tutorials/distributed.html); [Runpod Instant Clusters](https://docs.runpod.io/instant-clusters).
