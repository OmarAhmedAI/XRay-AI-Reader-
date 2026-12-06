# Contributing

**Branches** – `main` (releases only, protected) ← `develop` (integration, protected) ← `feature/<issue#>-<slug>` (one per issue).
**Flow** – branch from `develop` → small commits → PR to `develop` → 1 review + green CI → squash merge. Release PR `develop → main`, then tag `vX.Y.Z`.
**Commits** – `feat:`, `fix:`, `docs:`, `test:`, `chore:` + short imperative message.
**Rules** – never commit data, weights, `.env`, or patient information; contract changes need an issue labelled `contract`.
**Setup** – `pip install -e ".[dev]"`, `pre-flight: ruff check . && pytest -q`.
**Weekly rhythm** – 15-min sync (blockers per milestone), board = GitHub issues grouped by milestone, demo of `develop` every Friday.
