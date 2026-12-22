# Local source and configuration fingerprints

**Status:** implemented, offline-tested only. For developers, AI engineers and
AI SREs preparing repeatable experiments: compare the bytes of a fixed set of
benchmark source and configuration files before an experiment or analysis.
A match is not proof of execution, hardware identity, or measurement validity.

From the repository root, using Python 3.11+ and a trusted checkout with no
concurrent edits:

```bash
mkdir -p local_runs
source_commit=$(git rev-parse HEAD)
python -m gpuqual.source_manifest create --source-commit "$source_commit" > local_runs/source-manifest.json
python -m gpuqual.source_manifest verify --source-commit "$source_commit" local_runs/source-manifest.json
```

Preserve the original manifest locally from the intended checkout. Re-check
against that trusted reference (not a newly regenerated manifest) and the
expected commit label. A mismatch, missing file, invalid JSON, unexpected
schema or scope, or symlink in the source scope fails with exit code 2. The
manifest uses deterministic SHA-256 over raw bytes (line-ending differences
therefore matter), a versioned fixed allowlist defined in
[the implementation](../gpuqual/source_manifest.py), and a caller-supplied
full commit label. It includes the comparison config, planner, evidence
validators, local lifecycle fixture, manifest module, inventory collector
and training worker/control source. It does not read paths supplied by the
manifest, scan unrelated files or include file contents, secrets, logs or
results. The manifest and inputs have bounded byte sizes.

The commit label is not independently resolved or authenticated by this
tool. A matching manifest is not a signature or an attestation, cannot
detect coordinated replacement of both source and manifest, and does not
pin the container, installed libraries, dataset, runtime configuration or
device topology. Use a trusted, stable local checkout and preserve the
original reference independently. Never upload the local manifest or use
its match as passage through the human publication or GPU execution gates.
All outputs remain marked non-publication-eligible.

Next: repeat-level aggregation, fuller environment/evidence linkage, and
operator-approved physical experiments; none follows automatically from
a successful local check.
