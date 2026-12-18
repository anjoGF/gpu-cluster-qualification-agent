"""Offline structural validation for private DDP rank records.

A structurally consistent set does not prove hardware execution, provenance,
or publication approval. This module never provisions, uploads or publishes.
"""
import math
import json
import re
from statistics import median


def integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name}: invalid integer")
    return value


def finite(value, name, *, positive=False):
    if type(value) not in (int, float):
        raise ValueError(f"{name}: expected finite number")
    try:
        valid = math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name}: expected finite number")
    if positive and value <= 0:
        raise ValueError(f"{name}: must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name}: must be nonnegative")
    return float(value)


def equal_number(actual, expected, name):
    if not math.isclose(finite(actual, name), expected, rel_tol=1e-7, abs_tol=1e-9):
        raise ValueError(f"{name}: inconsistent value")


def object_field(record, name):
    value = record.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"{name}: expected object")
    return value


def validate_ranks(records, *, fixture):
    """Check a single run's rank records; fixture explicitly labels local tests."""
    if type(fixture) is not bool:
        raise ValueError("fixture flag must be explicit")
    if not isinstance(records, list) or not records or any(not isinstance(r, dict) for r in records):
        raise ValueError("expected nonempty list of rank records")
    first = records[0]
    world = integer(first.get("world_size"), "world_size")
    if len(records) != world:
        raise ValueError("incomplete rank set")
    model = object_field(first, "model")
    training = object_field(first, "training")
    for key in ("vocab", "seq", "width", "heads", "layers"):
        integer(model.get(key), f"model.{key}")
    if model["vocab"] < 2 or model["width"] % model["heads"]:
        raise ValueError("invalid model dimensions")
    integer(first.get("model_parameters"), "model_parameters")
    batch = integer(training.get("global_batch"), "global_batch")
    micro = integer(training.get("microbatch"), "microbatch")
    accum = integer(training.get("gradient_accumulation"), "gradient_accumulation")
    warmup = integer(training.get("warmup_steps"), "warmup_steps", 0)
    steps = integer(training.get("steps"), "steps")
    integer(training.get("seed"), "seed", 0)
    if batch != world * micro * accum:
        raise ValueError("effective global batch mismatch")
    if training.get("precision") not in ("bf16", "fp32") or training.get("optimizer") != "AdamW":
        raise ValueError("unsupported training precision or optimizer")
    finite(training.get("learning_rate"), "learning_rate", positive=True)
    input_kind = first.get("input_kind")
    sha = first.get("dataset_sha256")
    if input_kind == "user_supplied_pretokenized":
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
            raise ValueError("missing dataset hash")
    elif input_kind != "synthetic_diagnostic" or sha is not None:
        raise ValueError("invalid input provenance")
    for key in ("gpu", "torch", "cuda"):
        if not isinstance(first.get(key), str) or not first[key].strip():
            raise ValueError(f"missing {key} metadata")
    nccl = first.get("nccl")
    if not isinstance(nccl, list) or not nccl or any(type(v) is not int or v < 0 for v in nccl):
        raise ValueError("missing or invalid NCCL metadata")
    tokens = batch * model["seq"] * steps
    shared = ("world_size", "gpu", "torch", "cuda", "nccl", "dataset_sha256",
              "input_kind", "model_parameters", "model", "training")
    ranks = set()
    step_rows = []
    allocated, reserved = [], []
    for r in records:
        rank = integer(r.get("rank"), "rank", 0)
        if rank >= world or rank in ranks:
            raise ValueError("duplicate or out-of-range rank")
        ranks.add(rank)
        if r.get("status") != "measured_raw_unreviewed":
            raise ValueError("unexpected rank record status")
        if any(json.dumps(r.get(k), sort_keys=True, allow_nan=False) !=
               json.dumps(first.get(k), sort_keys=True, allow_nan=False) for k in shared):
            raise ValueError("mixed hardware, runtime or workload metadata")
        if integer(r.get("aggregate_measured_tokens"), "aggregate_measured_tokens") != tokens:
            raise ValueError("aggregate token count mismatch")
        a = integer(r.get("rank_peak_allocated_bytes"), "rank_peak_allocated_bytes", 0)
        b = integer(r.get("rank_peak_reserved_bytes"), "rank_peak_reserved_bytes", 0)
        if a > b:
            raise ValueError("allocated memory exceeds reserved memory")
        allocated.append(a)
        reserved.append(b)
        rows = r.get("step_records")
        if not isinstance(rows, list) or len(rows) != steps:
            raise ValueError("step count mismatch")
        checked = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict) or integer(row.get("step"), "step", 0) != warmup + index:
                raise ValueError("invalid step ordering")
            rank_s = finite(row.get("rank_seconds"), "rank_seconds", positive=True)
            slow_s = finite(row.get("slowest_rank_seconds"), "slowest_rank_seconds", positive=True)
            loss = finite(row.get("mean_training_loss"), "mean_training_loss")
            checked.append((rank_s, slow_s, loss))
        step_rows.append(checked)
    slowest = []
    for index in range(steps):
        rows = [rank[index] for rank in step_rows]
        max_rank_s = max(x[0] for x in rows)
        for _, reported_max, loss in rows:
            equal_number(reported_max, max_rank_s, "slowest-rank reduction")
            equal_number(loss, rows[0][2], "global loss reduction")
        slowest.append(max_rank_s)
    elapsed = sum(slowest)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("invalid aggregate duration")
    try:
        throughput = tokens / elapsed
    except OverflowError as exc:
        raise ValueError("invalid aggregate throughput") from exc
    if not math.isfinite(throughput):
        raise ValueError("invalid aggregate throughput")
    for r in records:
        equal_number(r.get("sum_slowest_rank_step_seconds"), elapsed, "summed step time")
        equal_number(r.get("aggregate_tokens_per_second"), throughput, "aggregate throughput")
    return {
        "status": "offline_fixture_validated" if fixture else "structurally_consistent_unreviewed",
        "fixture": fixture,
        "input_kind": input_kind,
        "world_size": world,
        "step_count": steps,
        "aggregate_tokens": tokens,
        "sum_slowest_rank_step_seconds": elapsed,
        "median_slowest_rank_step_seconds": median(slowest),
        "aggregate_tokens_per_second": throughput,
        "peak_allocated_bytes_max_rank": max(allocated),
        "peak_reserved_bytes_max_rank": max(reserved),
        "publication_eligible": False,
        "limitations": "Structural checks only; run identity, source/config checksums, actual hardware, repeats and human review are separate gates.",
    }
