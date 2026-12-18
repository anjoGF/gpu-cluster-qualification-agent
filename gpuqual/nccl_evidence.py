"""Strict offline parser for an isolated classic NCCL Tests table.

It does not run NCCL, load files, certify a run, or make output publishable.
"""
import math
import re

MAX_CHARS = 1_048_576
MAX_ROWS = 4096
COLLECTIVES = {"all_reduce", "all_gather", "reduce_scatter"}
HEADER = "size count type redop root time algbw busbw #wrong time algbw busbw #wrong".split()
UNITS = "(B) (elements) (us) (GB/s) (GB/s) (us) (GB/s) (GB/s)".split()
INTEGER = re.compile(r"[0-9]{1,20}", re.ASCII)
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?", re.ASCII)


def _integer(token: str, *, positive: bool = False) -> int:
    if not INTEGER.fullmatch(token):
        raise ValueError("invalid integer column")
    value = int(token)
    if value > 2**64 - 1 or (positive and value == 0):
        raise ValueError("integer column outside supported range")
    return value


def _number(token: str, *, positive: bool = False) -> float:
    if not NUMBER.fullmatch(token):
        raise ValueError("invalid metric column")
    value = float(token)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError("invalid metric value")
    return value


def _mode(columns: list[str]) -> dict:
    wrong = None if columns[3] == "N/A" else _integer(columns[3])
    return {
        "time_us": _number(columns[0], positive=True),
        "algorithm_bandwidth_gb_s": _number(columns[1]),
        "bus_bandwidth_gb_s": _number(columns[2]),
        "wrong_elements": wrong,
        "reported_correctness": (
            "not_checked" if wrong is None else "failed" if wrong else "passed"
        ),
    }


def parse_nccl_table(table: str, *, collective: str, fixture: bool) -> dict:
    """Parse only the explicit table section, not an entire NCCL process log.

    The collective and fixture flag are caller-provided metadata, not verified
    provenance. This initial format supports float/sum (or none for gather),
    positive sizes and one strictly increasing sweep; unknown layouts fail closed.
    Reported correctness is not proof of process success or GPU execution.
    """
    if type(fixture) is not bool or not isinstance(collective, str) or collective not in COLLECTIVES:
        raise ValueError("explicit fixture flag and supported collective required")
    if not isinstance(table, str) or len(table) > MAX_CHARS:
        raise ValueError("invalid or oversized table")
    lines = [line.strip() for line in table.splitlines() if line.strip()]
    if len(lines) < 4 or len(lines) > MAX_ROWS + 3 or any(len(line) > 512 for line in lines):
        raise ValueError("missing or excessive table rows")
    if (lines[0].split() != ["#", "out-of-place", "in-place"]
            or lines[1].split() != ["#", *HEADER]
            or lines[2].split() != ["#", *UNITS]):
        raise ValueError("unsupported table layout or units")

    rows = []
    previous_size = 0
    states = set()
    for line in lines[3:]:
        columns = line.split()
        if len(columns) != 13:
            raise ValueError("invalid row shape")
        size = _integer(columns[0], positive=True)
        count = _integer(columns[1], positive=True)
        expected_op = "none" if collective == "all_gather" else "sum"
        if columns[2:5] != ["float", expected_op, "-1"]:
            raise ValueError("unsupported datatype, reduction or root")
        if size <= previous_size:
            raise ValueError("message sizes must be strictly increasing")
        if collective == "all_reduce" and size != count * 4:
            raise ValueError("float all-reduce size/count mismatch")
        previous_size = size
        out = _mode(columns[5:9])
        inplace = _mode(columns[9:13])
        states.update((out["reported_correctness"], inplace["reported_correctness"]))
        rows.append({
            "size_bytes": size,
            "reported_element_count": count,
            "datatype": "float",
            "reduction": expected_op,
            "root": -1,
            "out_of_place": out,
            "in_place": inplace,
        })
    correctness = "failed" if "failed" in states else "not_checked" if "not_checked" in states else "passed"
    return {
        "schema": "gpuqual-nccl-table/0.1",
        "status": "synthetic_fixture_parsed" if fixture else "structurally_parsed_unreviewed",
        "fixture": fixture,
        "collective": collective,
        "reported_correctness": correctness,
        "rows": rows,
        "publication_eligible": False,
        "limitations": (
            "Table only; collective label, source/version, run configuration, "
            "process exit, complete sweep, hardware and provenance not verified."
        ),
    }
