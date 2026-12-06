#!/usr/bin/env bash
# One-time GitHub setup: repo, branches, protection, labels, milestones, issues.
# Prereqs: GitHub CLI (`gh auth login`), git. Usage: scripts/bootstrap_github.sh <owner/repo> [--public]
set -euo pipefail

REPO="${1:?usage: bootstrap_github.sh <owner/repo> [--public]}"
VIS="--private"; [[ "${2:-}" == "--public" ]] && VIS="--public"
cd "$(dirname "$0")/.."

# 1) repo + branches ---------------------------------------------------------------
[ -d .git ] || git init -b main
git add -A && git commit -qm "chore: initial project scaffold" || true
gh repo view "$REPO" >/dev/null 2>&1 || gh repo create "$REPO" "$VIS" --source=. --remote=origin --push
git push -u origin main
git show-ref --verify --quiet refs/heads/develop || git branch develop
git push -u origin develop
gh repo edit "$REPO" --default-branch develop --delete-branch-on-merge --enable-squash-merge

# 2) labels -------------------------------------------------------------------------
while IFS='|' read -r name color desc; do
  gh label create "$name" --color "$color" --description "$desc" --repo "$REPO" --force
done <<'EOF'
owner:m1|1d76db|Member 1 - architecture/orchestration/UI
owner:m2|2e8b4a|Member 2 - models and SHAP
owner:m3|fbca04|Member 3 (rename to your role)
owner:m4|d93f0b|Member 4 (rename to your role)
contract|b60205|Changes a cross-component data contract
type:feature|0e8a16|New functionality
type:docs|0075ca|Documentation
type:test|5319e7|Testing / evaluation
type:data|c5def5|Data work
type:infra|bfd4f2|Repo, CI, release
priority:high|e11d21|Blocks other work
EOF

# 3) milestones ---------------------------------------------------------------------
# Set due dates later in the GitHub UI (or add -f due_on=2026-12-01T00:00:00Z).
for m in "M1 – Foundations & Contracts" "M2 – Components in isolation" "M3 – Integration & Evaluation" "M4 – Documentation & Final Demo"; do
  gh api "repos/$REPO/milestones" -f title="$m" >/dev/null 2>&1 || echo "milestone exists: $m"
done

# 4) issues from docs/project_plan.tsv ------------------------------------------------
while IFS=$'\t' read -r milestone title labels body; do
  gh issue create --repo "$REPO" --title "$title" --label "$labels" --milestone "$milestone" \
    --body "$(printf '%b' "$body")" >/dev/null
  echo "created: $title"
done < docs/project_plan.tsv

# 5) branch protection (needs admin; private repos need a paid plan) -------------------
for b in main develop; do
  gh api -X PUT "repos/$REPO/branches/$b/protection" --input - >/dev/null <<JSON || echo "skip protection on $b (plan/permissions)"
{
  "required_status_checks": {"strict": true, "contexts": ["test"]},
  "enforce_admins": false,
  "required_pull_request_reviews": {"required_approving_review_count": 1},
  "restrictions": null
}
JSON
done
echo "Done. Next: invite members, assign issues, set milestone due dates."
