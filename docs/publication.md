# Public evidence and release checklist

Raw logs, full traces, run credentials and externally generated reports are private by default. Never commit them directly. Use an allowlisted export with known fields; manually review every file, hidden metadata, Git diff and staged changes.

For an actual run, retain privately: UTC run time, non-identifying hardware configuration, actual software versions, input configuration, commit SHA/image digest, command exit status, per-rank data, raw benchmark output, checksum manifest, billing evidence and report source.

For public release, include: reviewed sanitized JSON/CSV measurements (units, status, repeats, test IDs), methodology, reproducible commands/configuration, appropriate plots, known limitations, actual verified GPU setup and substantive findings. Include failure modes and incomplete stages. If an external service supports analysis, identify any material dependency honestly without publishing proprietary architecture or unapproved results.

No private endpoints, secrets, provider account/instance identifiers, IPs, user paths, proprietary method text, private service branding, personal info, unrelated logs, dataset content without permission, or internal links. Inspect PDF metadata and embedded attachments if publishing a report. A string scan alone is insufficient. Never publish a native full service report unless each element has been approved for public release.

Every result record must reference a real run and configuration. Separate planned and mock data from measured results, and use an explicit review gate. Code and CI cannot certify legal/IP approval; a human controls publication and licensing.
