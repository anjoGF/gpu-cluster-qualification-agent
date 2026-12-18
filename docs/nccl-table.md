# NCCL Tests table parser (offline)

**Status:** implemented and tested with fabricated fixtures only. Not a
benchmark runner, GPU validation, provider integration or publication gate.

AI engineers can use the parser to keep collective timing and bandwidth
columns distinct; AI SREs can identify missing or failed reported correctness;
architects and DevOps engineers can inspect structured records before later
matched-run analysis. Neither a valid row nor a reported zero error count
establishes successful process completion, hardware execution or provenance.

## Supported input

`gpuqual.nccl_evidence.parse_nccl_table` accepts one isolated classic NCCL Tests
table: placement header, column header, explicit unit header and strictly
increasing positive message-size rows. The caller supplies the collective
(`all_reduce`, `all_gather`, or `reduce_scatter`) and an explicit fixture flag.
The initial format is limited to float, sum reduction (none for all-gather),
root -1 and the conventional eight timing/bandwidth/error fields. Other
formats, per-iteration summary columns, arbitrary logs and mixed sweeps are
not supported. An operator must extract the table locally from a single
unreviewed log; do not silently discard malformed rows or retain only
successful observations. Preserve the full raw log privately.

The structured fields are bytes, reported elements, microseconds (per the
explicit table unit header), and decimal GB/s as reported. Algorithm and bus
bandwidth are separate, not link peak bandwidth. The element count is kept
as reported; only float all-reduce has an enforced size/count relationship.
Both in-place and out-of-place wrong-element counts are retained; `N/A`
means no reported validation, not a pass. Any nonzero count marks reported
correctness failed. Missing numeric metrics, malformed rows or unsupported
units raise a fixed validation error. No output is publication-eligible.

Reference: [NVIDIA NCCL Tests](https://github.com/NVIDIA/nccl-tests) describes
collective correctness/performance testing and the check option; its
[performance notes](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)
explain the algorithm and bus bandwidth distinction. The parser explicitly
checks the table units rather than assuming a time unit from a prose guide.
Confirm the exact format of the selected release before using real output.

## Offline verification

```bash
python -m unittest discover -s tests -p test_nccl_evidence.py -v
python -m unittest discover -s tests -v
```

The tests construct synthetic tables in code; the numbers are fabricated
and must never be treated as measurements or published in a results report.
Test cases cover placement, units, collective labels, invalid/missing cells,
duplicate or descending sizes, nonfinite values, validation failures and
unreviewed provenance.

## Remaining gates

Pin and approve the CUDA/PyTorch/NCCL worker image, NCCL Tests tag/digest,
and license obligations. Establish matched command templates, rank counts,
sweep, datatype, iterations and checks, process exit, complete sweep, private
raw log and checksum manifest. No runtime build, benchmark invocation,
GPU allocation or real performance comparison has been performed by this
increment. The initial December 19 target is a readiness decision, not an
execution or publication deadline.
