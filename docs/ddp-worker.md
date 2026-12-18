# Distributed training worker (implementation draft)

The worker implements a compact decoder-only causal transformer with PyTorch SDPA, AdamW, NCCL-backed DDP, BF16 (when supported), and explicit gradient accumulation. The framework-independent BatchPlan constrains global batch and token counts across world sizes. Each measurement records the slowest rank's optimizer-step wall time and per-rank CUDA peak memory. Source token counts are exact for fixed-length, non-padding sequences.

## Runtime requirements and bring-up

This draft has passed CPU-side batch arithmetic/data-input tests and Python syntax checks only. It has not been executed on a PyTorch/CUDA runtime in this workspace. Select an approved, compatible pinned container; verify CUDA, PyTorch and NCCL and confirm BF16 support before using the worker.

On a GPU allocation, use a private new evidence directory. For a synthetic smoke only:

```bash
umask 077
mkdir -m 700 local_runs/ddp-smoke
timeout 10m torchrun --standalone --nproc-per-node=2 worker/train_ddp.py \
  --synthetic --output local_runs/ddp-smoke \
  --global-batch 16 --microbatch 2 --precision bf16
```

For the actual comparison, select a licensed pretokenized dataset and the matching vocabulary size. Keep the exact same dataset, model hyperparameters, initial random seed, token budget, optimizer, effective global batch, precision and sequence length for both platforms. Use `--tokens /private/path/to/tokens.txt` instead of `--synthetic`. The token file is whitespace-separated integer IDs from a separately pinned tokenizer, enough for warmup and measurement. With defaults the first 61,441 tokens are needed. Do not publish dataset contents without permission; record the approved provenance and tokenizer version.

Run a 1-GPU reference only when a comparable 1-GPU configuration is available, then the matching distributed configuration. Keep the global batch constant; when world size changes the accumulation factor changes automatically, provided it divides evenly. No result from a synthetic smoke may be presented as measured real-data training behavior.

## Evidence and review

Each rank creates its own raw JSON file with measured step times, mean training loss, model metadata and peak CUDA allocation/reservation. The controller must later collect and verify all ranks from all nodes; the local rank validator now checks structural consistency of collected worker records, with offline fixtures only. Automated collection, source/run provenance, repeat-level aggregation and hardware validation are not yet implemented. See gpuqual/evidence.py and tests/test_evidence.py. No validator result is publication-eligible. The aggregate tokens/s is based on fixed token count divided by the sum of per-step slowest-rank measured wall time; metric reductions are outside that measurement. Do not treat a short trajectory as validation loss or convergence. Include GPU host topology and measured actual costs separately. The worker does not provision, upload or publish anything.

## Next validation

- Confirm real GPU execution, numerical correctness and per-rank completion.
- Verify the batch and token alignment against baseline, timing method and memory definitions.
- Exercise timeouts and failed rank behavior with a controlled smoke.
- Implement NCCL test and parser, report aggregation, and a reviewed evidence-export gate.
- Run the actual two-platform comparison only after operator-approved resource and spending limits.
