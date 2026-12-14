"""Small causal-transformer DDP performance worker, launched with torchrun.

Requires a compatible NVIDIA GPU/PyTorch runtime. No automatic cloud
provisioning; writes private raw metrics locally. Not a convergence benchmark.
"""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from training_plan import BatchPlan, read_tokens

class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        assert width % heads == 0
        self.heads, self.dim = heads, width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, self.dim).unbind(dim=2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().view(b, t, w))

class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = Attention(width, heads)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class Decoder(nn.Module):
    def __init__(self, vocab, seq, width, heads, layers):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(seq, width)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, ids):
        positions = torch.arange(ids.shape[1], device=ids.device)
        return self.head(self.norm(self.blocks(self.token(ids) + self.position(positions))))

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path, help="Existing private output dir; run creates per-rank JSON exclusively")
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--tokens", type=Path, help="Licensed pretokenized real data, integer IDs")
    data.add_argument("--synthetic", action="store_true", help="Diagnostic only; not a real-data result")
    p.add_argument("--vocab", default=4096, type=int)
    p.add_argument("--sequence-length", default=256, type=int)
    p.add_argument("--width", default=256, type=int)
    p.add_argument("--heads", default=4, type=int)
    p.add_argument("--layers", default=4, type=int)
    p.add_argument("--global-batch", default=16, type=int)
    p.add_argument("--microbatch", default=2, type=int)
    p.add_argument("--warmup-steps", default=3, type=int)
    p.add_argument("--steps", default=12, type=int)
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--learning-rate", default=0.0003, type=float)
    args = p.parse_args()
    if min(args.vocab, args.width, args.heads, args.layers) <= 0 or args.vocab < 2 or args.width % args.heads:
        p.error("invalid decoder configuration")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        p.error("learning rate must be positive and finite")
    world, rank, local = (int(os.environ[key]) for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))
    plan = BatchPlan(world, args.microbatch, args.global_batch, args.sequence_length, args.warmup_steps, args.steps)
    if not args.output.is_dir():
        p.error("output directory must already exist and be private")
    target = args.output / f"rank-{rank:03d}.json"
    if target.exists():
        p.error("refusing to overwrite a prior run")
    if not torch.cuda.is_available() or local >= torch.cuda.device_count():
        p.error("CUDA GPU required")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        p.error("BF16 is unsupported on this GPU")
    torch.manual_seed(args.seed)
    # Every rank reads identical data; deterministic rank assignment is disjoint.
    if args.tokens:
        dataset_sha = sha256(args.tokens)
        tokens = torch.tensor(read_tokens(args.tokens, args.vocab, plan.required_tokens), dtype=torch.long)
        input_kind = "user_supplied_pretokenized"
    else:
        dataset_sha = None
        gen = torch.Generator().manual_seed(args.seed)
        tokens = torch.randint(0, args.vocab, (plan.required_tokens,), generator=gen)
        input_kind = "synthetic_diagnostic"
    # CPU staging with cached input tensors; measured wall time includes transfer.
    dist.init_process_group("nccl", timeout=timedelta(minutes=3))
    try:
        model = Decoder(args.vocab, args.sequence_length, args.width, args.heads, args.layers).to(device)
        parameter_count = sum(p.numel() for p in model.parameters())
        model = DDP(model, device_ids=[local])
        optim = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        records = []
        for step in range(args.warmup_steps + args.steps):
            optim.zero_grad(set_to_none=True)
            if step == args.warmup_steps:
                torch.cuda.synchronize()
                dist.barrier()
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            loss_sum = torch.zeros((), device=device, dtype=torch.float32)
            for micro in range(plan.accumulation):
                starts = plan.starts(step, micro, rank)
                x = torch.stack([tokens[i:i+args.sequence_length] for i in starts]).to(device)
                y = torch.stack([tokens[i+1:i+args.sequence_length+1] for i in starts]).to(device)
                # no_sync must wrap forward as well as backward.
                with model.no_sync() if micro + 1 < plan.accumulation else nullcontext():
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16"):
                        logits = model(x)
                        loss = F.cross_entropy(logits.reshape(-1, args.vocab), y.reshape(-1))
                    (loss / plan.accumulation).backward()
                    loss_sum += loss.detach().float()
            optim.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            duration = torch.tensor(elapsed, device=device, dtype=torch.float64)
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
            global_loss = float(loss_sum.item()) / (world * plan.accumulation)
            if not math.isfinite(global_loss):
                raise RuntimeError("nonfinite training loss")
            if step >= args.warmup_steps:
                records.append({"step": step, "slowest_rank_seconds": float(duration.item()), "rank_seconds": elapsed, "mean_training_loss": global_loss})
        total = sum(x["slowest_rank_seconds"] for x in records)
        result = {
            "status": "measured_raw_unreviewed", "input_kind": input_kind,
            "utc_completed": datetime.now(timezone.utc).isoformat(),
            "rank": rank, "world_size": world, "gpu": torch.cuda.get_device_name(local),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "nccl": list(torch.cuda.nccl.version()), "dataset_sha256": dataset_sha,
            "model_parameters": parameter_count,
            "model": {"vocab": args.vocab, "seq": args.sequence_length, "width": args.width, "heads": args.heads, "layers": args.layers},
            "training": {"seed": args.seed, "precision": args.precision, "global_batch": args.global_batch, "microbatch": args.microbatch, "gradient_accumulation": plan.accumulation, "warmup_steps": args.warmup_steps, "steps": args.steps, "optimizer": "AdamW", "learning_rate": args.learning_rate},
            "aggregate_measured_tokens": plan.measured_tokens, "sum_slowest_rank_step_seconds": total,
            "aggregate_tokens_per_second": plan.measured_tokens / total,
            "rank_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "rank_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "step_records": records,
            "limitations": ["Short-run training loss is not validation loss or convergence evidence.", "Tokens/s excludes warmup and metric reductions; denominator is sum of slowest-rank step wall times.", "This raw output is not approved for publication."]
        }
        # O_EXCL prevents parallel or accidental overwrites. Every rank writes
        # privately; controller must verify all ranks completed before accepting.
        with target.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()
