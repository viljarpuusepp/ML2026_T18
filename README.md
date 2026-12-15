# ML2026_T18

T18.P9 - Improving trajectory data in mobile networks.

## Install

From the repository root, install the project in a Python environment:

```sh
python -m pip install -e .
python run.py --help
```

Reference labels are under `data/labels/`. Archived experiment inputs and results are under `artifacts/originals/`. The comparison runner restores the packaged datasets into a fresh run directory; use explicit input flags for raw data that is not distributed with the repository. The standalone configurable runner uses the external project root in its JSON config.

- [Project documentation](docs/README.md)
- [Reproduce the comparisons](docs/reproduce.md)
- [Project completion assessment](docs/PROJECT_COMPLETION_ASSESSMENT.md)
- [Truth v3 manual-label assessment](docs/PROJECT_COMPLETION_ASSESSMENT_TRUTH_V3.md)

- [Shared project memory and agent documentation](production/agents/memory/README.md)

- [Team contributions](contributions/CONTRIBUTIONS.md) and [AI use disclosure](contributions/AI_DISCLOSURE.md)
