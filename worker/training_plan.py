"""Framework-independent controls for an exact-work DDP experiment."""
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class BatchPlan:
    world_size: int
    microbatch: int
    global_batch: int
    sequence_length: int
    warmup_steps: int
    measured_steps: int

    def __post_init__(self):
        for name in ("world_size", "microbatch", "global_batch", "sequence_length", "measured_steps"):
            val = getattr(self, name)
            if type(val) is not int or val <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.warmup_steps) is not int or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        if self.global_batch % (self.world_size * self.microbatch):
            raise ValueError("global_batch must be divisible by world_size * microbatch")

    @property
    def accumulation(self):
        return self.global_batch // (self.world_size * self.microbatch)

    @property
    def required_tokens(self):
        # Contiguous segments of length sequence_length+1: one token overlaps
        # between adjacent examples, without target duplication.
        return (self.warmup_steps + self.measured_steps) * self.global_batch * self.sequence_length + 1

    @property
    def measured_tokens(self):
        return self.measured_steps * self.global_batch * self.sequence_length

    def starts(self, step, microstep, rank):
        if not 0 <= rank < self.world_size:
            raise ValueError("rank out of bounds")
        if not 0 <= microstep < self.accumulation:
            raise ValueError("microstep out of bounds")
        if not 0 <= step < self.warmup_steps + self.measured_steps:
            raise ValueError("step out of bounds")
        first = step * self.global_batch + microstep * self.world_size * self.microbatch + rank * self.microbatch
        return [(first + i) * self.sequence_length for i in range(self.microbatch)]

def read_tokens(path: Path, vocab_size: int, required: int) -> list[int]:
    """Read a whitespace-separated sequence of pretokenized integer IDs."""
    if type(vocab_size) is not int or vocab_size < 2 or type(required) is not int or required <= 0:
        raise ValueError("invalid vocabulary size or required token count")
    tokens = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            for field in line.split():
                try:
                    token = int(field)
                except ValueError as exc:
                    raise ValueError("data must contain whitespace-separated integer token IDs") from exc
                if not 0 <= token < vocab_size:
                    raise ValueError(f"token outside configured vocabulary [0, {vocab_size})")
                tokens.append(token)
                if len(tokens) == required:
                    return tokens
    raise ValueError(f"dataset has insufficient tokens: {len(tokens)} < {required}")
