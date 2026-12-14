# Repository agent instructions

## Start of work

1. Check the working directory and Git status; preserve existing changes.
2. Read [memory/context.md](production/agents/memory/context.md), then the relevant files in [memory/README.md](production/agents/memory/README.md). Check the cited source code, configuration, data documentation and reports before relying on a memory entry.
3. Search prior decisions and findings before repeating investigations. Note conflicts and stale claims rather than choosing a convenient interpretation.

## Working principles

- Current executable code, configuration and source data describe actual behavior; dated reports describe particular historical runs. Treat memory as a sourced index, not a substitute for evidence. Explicit user instructions govern the current task.
- Distinguish observed facts, reported decisions, proposals and hypotheses. Record uncertainty, data provenance, validation split and reference-label scope. A suspicious label or disagreement with a label is not proof of physical truth.
- Preserve raw data, existing labels, experiment artifacts and unrelated work. Avoid committing generated data or model artifacts without the team's explicit decision; check size, sensitivity and Git policy first. Do not include credentials, personal data, raw trajectories or private identifiers in shared memory.
- Do not automatically commit or push. Do not contact others or publish results unless the user explicitly requests it.

## After significant work

Update only relevant memory entries for significant decisions, results, findings, unresolved questions or progress. Include date, status, source, evidence and rationale where applicable; record the author only if known and appropriate. Preserve history: mark entries superseded or corrected and link to the replacement. Keep concurrent edits small and resolve conflicts from source evidence. Summarize substantive memory changes in the handoff. Do not log every conversation or routine edit.

## Repository commands

Run from the repository root. `python run.py --help` displays the available entry points. `python -m unittest discover -s tests -q` runs the current test suite; tests use temporary data and folders. See [docs/README_REFACTOR.md](docs/README_REFACTOR.md) and the configuration before training or predicting; default paths refer to a local external project directory, and training can be expensive. A test pass does not establish model accuracy or hosted CI enforcement.
