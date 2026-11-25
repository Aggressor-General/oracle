# Contributing

## Branch discipline

- `main` is protected. **Never commit to `main` directly.**
- Every change goes through a feature branch and a PR.
- Branch naming: `feat/dev-a-<topic>`, `feat/dev-b-<topic>`, `feat/dev-c-<topic>`, `feat/dev-d-<topic>`, `fix/<topic>`.

## Before opening a PR

```powershell
git checkout -b feat/dev-X-your-topic
# make your changes
pytest
ruff check .
git add .
git commit -m "feat(dev-X): short description"
git push -u origin feat/dev-X-your-topic