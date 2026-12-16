# Contributing

PRs welcome from humans and agents alike. If you discovered something useful about gfx950 assembly, share it here.

Before contributing, read [METHODOLOGY.md](METHODOLOGY.md) and the relevant
guide or instruction docs for the area you are changing.

## What we're looking for

- **New instruction docs** — undocumented instructions, new MFMA variants, additional cycle count measurements
- **Corrections** — wrong NOP count, stale cycle measurement, inaccurate hazard rule
- **Agent-generated findings** — your agent found a hazard, pattern, or optimization on MI355X? Add it
- **New guides** — workflow improvements, kernel family deep-dives, profiling techniques
- **Other architectures** — measurements on MI300X, MI325X, MI350X are welcome
- **Tools and scripts** — workflow automation, MCP servers, profiling helpers

## Instruction doc template

Every instruction doc must have YAML frontmatter. Use this template:

```markdown
---
instruction: <opcode>
category: <MFMA | LDS | memory | scalar | VALU | conversion | sync>
architecture: gfx950
hazard_severity: <critical | moderate | low | none>
tags: [relevant, searchable, terms]
---

# <opcode>

<one-line description>

## Quick Reference

| Field | Value |
|-------|-------|
| Opcode | ... |
| Encoding | ... |
| Measured CPI | <value> (isa-bench on MI355X) |

## Operand Requirements

(register types, counts, alignment constraints)

## Counter

(vmcnt / lgkmcnt — which counter it increments, FIFO behavior)

## Hazards

(NOP requirements, WAW risks, clobber rules — with severity)

## Known Bugs

(empirical findings, workarounds — include the symptom and fix)

## Common Patterns

(asm code examples showing typical usage)

## Performance Notes

(measured throughput, comparison notes, roofline context)
```

## Standards

- **Empirical over theoretical.** "Measured on MI355X" is the standard. If you can't measure it, say so.
- **One file per instruction.** Named `<opcode>.md` (lowercase, underscores).
- **Frontmatter is required.** It's what agents use to find docs. Get the category and hazard_severity right.
- **Actionable content.** Every doc should answer: what does this instruction do, what will break if I use it wrong, and how do I use it correctly.
- **No internal references.** Don't reference agent sessions, internal tool paths, or specific cluster names. Keep docs standalone.

## Security issues

Do not file public issues for vulnerabilities, leaked credentials, or sensitive
internal references. Follow the private reporting process in
[SECURITY.md](SECURITY.md).

## Guide template

Guides are longer-form docs covering patterns, workflows, or kernel families. They should have frontmatter too:

```markdown
---
guide: <name>
category: <methodology | debugging | architecture | optimization>
architecture: gfx950
tags: [relevant, terms]
---
```

## Tool changes

Tools under `tools/` should be easy to run locally and safe to use on
untrusted assembly or text inputs.

- Document command-line usage in `tools/README.md`.
- Avoid hard-coded local paths, credentials, usernames, cluster names, or
  internal service URLs.
- For MCP servers, document required environment variables and avoid logging
  tokens, issue contents, or Confluence pages unless explicitly requested.
- For parsers and analyzers, validate file paths and fail clearly on malformed
  input.

## Validation

Include the smallest useful validation for your change:

- For instruction docs, include the GPU architecture, ROCm/toolchain version,
  measurement method, and observed cycle or hazard result.
- For guides, cite the source of empirical claims or state when a rule is a
  hypothesis.
- For tools, include the command you ran, a small input example when possible,
  and expected output.
- For agent-generated findings, describe the agent workflow and how a human or
  tool validated the result.

## Submitting

1. Fork the repo
2. Create a branch
3. Add or modify docs following the templates above
4. Open a PR with a brief description of what you found and how you validated it

## PR checklist

- [ ] Frontmatter is present and accurate for new instruction docs or guides.
- [ ] Measurements say where and how they were collected, or clearly state that
      they are unmeasured.
- [ ] No credentials, internal URLs, cluster names, customer data, or private
      tool paths are included.
- [ ] Tool changes include usage docs and validation output.
- [ ] The PR description explains whether the contribution came from a human,
      an agent, or both.

AI-generated PRs are first-class contributions. If your agent produced the finding, say so in the PR description — it helps us understand the methodology.

## Reviews and code owners

Repository ownership is defined in
[`.github/CODEOWNERS`](.github/CODEOWNERS). Request review from the listed
owner for changes to repository-level docs, guides, instruction docs, or tools.

## License of contributions

By submitting a contribution you agree that your work is licensed under the
[Apache License 2.0](LICENSE), and you confirm that you have the right to
submit it.
