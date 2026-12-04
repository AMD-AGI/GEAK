# Security Policy

This repository contains IntelliKit ASM skill documents, guides, and tools for
agent-driven AMDGCN assembly kernel generation on gfx950 / MI355X systems. This
document explains what is in scope, how to report a vulnerability, and what to
expect from the maintainers.

> Important: Please do not open public GitHub issues, public discussions, or
> pull requests for suspected security vulnerabilities, leaked credentials, or
> sensitive internal references. Use the private channels described below.

## Supported Versions

This repository tracks `main`. We support security fixes only on the latest
commit of `main`. Older tags, branches, and forks are not maintained.

| Version / branch | Receives security fixes |
| ---------------- | ----------------------- |
| `main` (latest)  | Yes                     |
| Tagged releases  | Best effort             |
| Forks            | No                      |

## What Is In Scope

Reports are welcome for issues such as:

- Credential, token, internal URL, Jira, Confluence, Perforce, cluster, or
  customer-data leakage in guides, instruction docs, examples, generated
  artifacts, or tool output.
- Command injection, arbitrary file writes, path traversal, or unsafe parsing
  in tools under `tools/`, including scripts and MCP servers.
- Unsafe MCP server behavior that exposes more Atlassian or internal data than
  intended, logs sensitive content, or fails to enforce expected authentication.
- Malicious or misleading instruction documentation that could cause silent
  kernel corruption, unsafe memory access patterns, or incorrect security
  assumptions when followed by agents.
- Supply-chain issues in future package metadata, setup scripts, or dependency
  declarations added to this repository.

## What Is Out Of Scope

- General AMDGCN assembly bugs, incorrect NOP counts, or performance issues
  without a security or data-integrity impact. File those as regular issues or
  pull requests.
- Vulnerabilities in ROCm, LLVM, GPU drivers, Jira, Confluence, MCP clients, or
  other third-party dependencies. Please report those upstream.
- Denial of service from intentionally pathological kernels, invalid assembly,
  or workloads designed to hang a GPU.
- Issues requiring physical access to the user's machine or administrator
  access on the host.
- Findings from automated scanners without a working proof of concept.

## How To Report A Vulnerability

Use one of the following private channels:

1. **AMD Security (recommended).** Report through AMD's product security
   channel: <https://www.amd.com/en/resources/product-security.html>. Internal
   AMD employees should follow the IT security incident-reporting process via
   the AMD intranet.
2. **Contact the repository maintainer** listed in
   [`.github/CODEOWNERS`](./.github/CODEOWNERS).

Please include, where possible:

- A clear description of the issue and its impact.
- The affected file(s), commit SHA, command line, and environment details.
- Step-by-step reproduction instructions and a minimal proof of concept.
- Any logs, tool output, MCP traces, or generated artifacts that help us
  reproduce. Redact secrets before sharing.
- Your name or handle for credit, or a note that you wish to stay anonymous.

## Our Commitments

| Stage                       | Target                                  |
| --------------------------- | --------------------------------------- |
| Acknowledge receipt         | within 3 business days                  |
| Initial assessment / triage | within 10 business days                 |
| Status update cadence       | at least every 14 days until closed     |
| Fix or mitigation           | as quickly as severity allows           |

We will coordinate disclosure with you and will not take adverse action
against people who follow this policy, act in good faith, and avoid privacy
violations, data destruction, or service disruption.

## Handling Sensitive Material

If you discover sensitive material in this repository:

1. Do not quote the secret, internal URL, customer data, or sensitive excerpt in
   an issue, pull request, or public discussion.
2. Report it through the private channels above.
3. We will remove or redact the material, rotate or revoke exposed credentials
   when needed, and add a regression check where practical.

## Hardening Guidance

- Treat assembly snippets, MCP server configs, and tool outputs from untrusted
  sources as untrusted input.
- Review generated docs and agent-produced findings for internal references
  before opening a pull request.
- Keep credentials for Jira, Confluence, Perforce, clusters, and other internal
  systems in environment variables or a secret manager.
- Run experimental kernels and assembly tooling in an isolated development
  environment with appropriate GPU reset and monitoring procedures.

Thank you for helping keep `intellikit-asm-skills` and AMD's kernel-development
workflows safe.
