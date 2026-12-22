# Developer workflow roadmap

Public-facing design and proposed work only. Local workflows must work without credentials, GPU spend or an external assessment service. Any optional remote service is a replaceable adapter requiring documented contract and permission. No model-provider partnership, official connector, deployment or measured performance is claimed.

## Personas, outcomes and interfaces

| User | Why use the toolkit | Planned artifact / expected outcome |
| --- | --- | --- |
| Developer | Integrate a deterministic tool into code | Typed Python/CLI example, local fake result, schema and error handling |
| AI engineer | Compare distributed model training fairly | Jupyter fixed-work plan and verified rank consistency, measured results only after real runs |
| AI architect | Evaluate topology, parallelism and trade-offs | Versioned comparison plan, configuration and architecture decision report |
| AI SRE | Detect configuration drift and runtime failures | Linux preflight and bounded diagnostics, machine-readable failure explanations |
| LLMOps specialist | Qualify training/serving environments | Reproducible workload controls, evidence schemas and model/runtime compatibility checks |
| DevOps specialist | Automate repeatable infrastructure tests | Versioned container, CI fixture tests, dry-run lifecycle and teardown evidence |
| Sales account manager / account executive / sales engineer | Explain a workflow quickly without spending GPU resources | Three-minute offline CLI/demo, clearly labeled simulated outputs, no unsupported savings |
| Product specialist or agent | Show a useful, repeatable tool workflow | Typed tool registry, safe summaries for chat/demo, approved public information only |

## Interoperability design

Implement one provider-neutral callable interface and JSON Schema for restricted read-only local qualification tools. Export an OpenAPI description only for a real documented HTTP service, and MCP only behind a verified protocol implementation. The application, not the LLM, executes the approved function, checks authorization and returns sanitized structured results. No arbitrary commands, arbitrary URLs, cloud provisioning, implicit tool delegation or credential disclosure.

Documentation confirms approaches for developer-defined tool calls, not that this repository is certified or tested with any provider. Start with fixture-based schema translation and response parsing. Provider APIs/models may have distinct supported schemas, authentication, permissions, pricing and data policies. Select supported model/provider combination; no live calls without owner-approved accounts, cost caps and safe input.

| Candidate | Approach | Status |
| --- | --- | --- |
| OpenAI | User-defined function calls; typed schema and application-side dispatch | Documented capability; planned local fixture |
| Anthropic Claude | Client tool schema and tool result | Documented capability; planned local fixture |
| Google Gemini | Function declaration and application dispatch | Documented capability; planned local fixture |
| Hugging Face Inference Providers | Tool-capable model/provider; standard chat tool schema | Documented capability; planned fixture, verify selected provider/model |
| vLLM / Ollama | Optional local tool-capable inference framework | Documented capability; model/template dependent, planned fixture |
| Amazon Bedrock | Optional client-side tool-use sample for supported models | Documented capability; planned later |

Use descriptive examples instead of implying vendor affiliation or native provider integrations. Each example includes expected schema, fixture, timeout/error handling, supported-version notes, and public-safe result. No real service integration until live validation is separately authorized.

References (reviewed Dec 16, 2026):
- https://developers.openai.com/api/docs/guides/function-calling
- https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview
- https://ai.google.dev/gemini-api/docs/function-calling
- https://huggingface.co/docs/inference-providers/en/guides/function-calling
- https://docs.vllm.ai/en/latest/features/tool_calling/
- https://docs.ollama.com/capabilities/tool-calling
- https://docs.aws.amazon.com/bedrock/latest/userguide/tool-use.html

## Targeted engineering sequence

Daily work should produce a bounded tested commit when there is meaningful progress; use draft PRs and evidence notes, no empty commits and no fabricated completion. Dependency order and validation determine what ships. Targets are a proposed sequence, not guarantees. License selection and any redistribution of third-party assets require owner approval. Operator-approved hardware access is a separate gate, never a calendar-driven provision.

| Target | Engineering objective | Evidence |
| --- | --- | --- |
| Dec 16 | Rank consistency validator and persona roadmap (#2) | Local negative-path tests |
| Dec 17 | Pin compatible GPU worker/container design (#1) | Build plan, compatibility matrix, offline lint/tests; no GPU |
| Dec 18 | NCCL Tests parser and validated synthetic fixtures (#1) | [Classic table parser](nccl-table.md) implemented/offline fixture-tested; no GPU execution |
| Dec 19 | First-experiment readiness checklist (#5); pilot only if separately approved | Go/no-go, no measured result until execution |
| Dec 20 | Lifecycle interface and fake create/status (#3) | [Local single-record fixture](lifecycle-fixture.md); bounded inputs and negative-path tests, no network or provisioning |
| Dec 21 | Fake teardown and failure recovery (#3) | [Virtual deadline and bounded cleanup](lifecycle-fixture.md) implemented/offline-tested; no real resource teardown |
| Dec 22 | Source/config checksum manifest | [Local fixed-scope fingerprints](source-manifest.md) implemented/offline-tested; tamper and mismatch checks, not execution provenance |
| Dec 23 | Repeat-level aggregation | Unit tests, no publication |
| Dec 24 | Provider-neutral assessment schema | Versioned request/result fixtures |
| Dec 25 | Adapter errors, timeout and scope tests | Deny-by-default mock |
| Dec 26 | Restricted tool registry and JSON Schema | Allowlist, no arbitrary commands |
| Dec 27 | Python quickstart and OpenAI-style function-call fixture | Offline example |
| Dec 28 | Claude-style and Gemini-style function-call fixtures | Offline schema/response tests |
| Dec 29 | Hugging Face tool-call example | Model capability notes and fixtures |
| Dec 30 | Local vLLM/Ollama example and MCP design | Model/template notes; no live integration |
| Dec 31 | AI engineer notebook: fixed-work planner | Executable offline notebook |
| Jan 1 | AI architect notebook: topology and comparison design | Synthetic inputs; no rankings |
| Jan 2 | Cost methodology and estimate notebook | Explicit assumptions, no savings claims |
| Jan 3 | AI SRE preflight/failure diagnostics | Failure injection |
| Jan 4 | LLMOps runtime compatibility and workload controls | Validation fixtures |
| Jan 5 | DevOps CI and dry-run recipe | Reproducibility/cleanup tests |
| Jan 6 | Sales/product demo and chat-safe summary | Three-minute simulation |
| Jan 7 | Pre-launch review | Acceptance checklist and go/no-go |
| Jan 8 | Local MCP SDK/tool-schema prototype | Protocol and authorization tests, if compatible SDK available |
| Jan 9 | Quickstart and notebook regression | Offline CI and reproducibility |
| Jan 10 | Sanitization and release review | Human review; no unapproved measured reports |
| Jan 11 | Readiness handoff and approved next steps | No automatic external publication or deployment |

Any external assessment API requires an approved versioned contract, endpoint and scopes, safe fixture, rate/timeout/error semantics, and scoped credentials supplied securely only when approved. A local simulation is not equivalent to live API support.
