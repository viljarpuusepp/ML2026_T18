# Shared project memory

This directory is a short, version-controlled index of project knowledge for people and compatible coding agents. The repository's code, configuration, source data and dated experiment artifacts remain the evidence; memory is a navigational and interpretive layer. It requires no hosted service or agent-specific memory product.

## Start here

1. Read [context.md](context.md) for scope and source locations.
2. Consult [decisions.md](decisions.md), [experiments.md](experiments.md) and [findings.md](findings.md) for the task at hand.
3. Check [open-questions.md](open-questions.md) and [progress.md](progress.md); inspect current files and Git state before acting.
4. Follow the common protocol in [AGENTS.md](../../../AGENTS.md).

## Status and provenance

Use **Confirmed** for a claim supported by a specific source, with its scope; this does not imply physical ground truth or team-wide approval. **Proposed** is an unaccepted approach; **Hypothesis** is an unverified explanation; **Rejected** records a reasoned rejection; **Superseded** preserves an obsolete decision or finding. Record the event date when known, otherwise the date recorded and state that the event date is unknown. Give source links, evidence and rationale; identify an author only when known and appropriate. Conflicting sources remain visible.

## Maintain with Git

Make focused, reviewable edits alongside significant work. Add dated entries instead of silently erasing history; use `Superseded` or a correction and link the replacement. Coordinate concurrent changes through the normal Git review and conflict-resolution process; verify both sides against source evidence. Do not copy raw data, personal identifiers, credentials, private URLs or personal agent memory into this directory. Do not commit or push unless explicitly requested.

## Agent entry points

- Codex and Hermes: root [AGENTS.md](../../../AGENTS.md); Hermes may choose a higher-priority local context file if one exists.
- Claude Code: [CLAUDE.md](../../../CLAUDE.md) imports the common instructions.
- Gemini CLI: [GEMINI.md](../../../GEMINI.md) imports the common instructions.
- GitHub Copilot: [.github/copilot-instructions.md](../../../.github/copilot-instructions.md) points to them; supported discovery varies by product and settings.

These files provide instructions, not a technical guarantee that an agent reads or follows them. Team members should check their agent's loaded context and keep personal settings and memory local. The team's reviewed Git changes are the shared record.
