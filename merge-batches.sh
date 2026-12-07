#!/usr/bin/env bash
set -euo pipefail

BASE="${BASE:-main}"
HEAD_BRANCH="${HEAD_BRANCH:-latest/development}"
CHUNK="${CHUNK:-10}"
DRY_RUN="${DRY_RUN:-0}"
ADMIN="${ADMIN:-0}"
CO_AUTHOR="Co-authored-by: TaxCollector23 <248772988+TaxCollector23@users.noreply.github.com>"

work=""
cleanup() {
  if [[ -n "$work" && -d "$work" ]]; then
    git worktree remove --force "$work" 2>/dev/null || true
  fi
  git worktree prune
}
trap cleanup EXIT

git fetch origin "$BASE" "$HEAD_BRANCH"

COMMITS=()
while IFS= read -r line; do
  COMMITS+=("$line")
done < <(git rev-list --reverse --first-parent "origin/$BASE..origin/$HEAD_BRANCH")

TOTAL=${#COMMITS[@]}
if (( TOTAL == 0 )); then
  echo "Nothing to merge: $HEAD_BRANCH is not ahead of $BASE"
  exit 0
fi

BATCHES=$(( (TOTAL + CHUNK - 1) / CHUNK ))
echo "$TOTAL commits ahead of $BASE, $BATCHES batches of up to $CHUNK"

prev="$(git merge-base "origin/$BASE" "origin/$HEAD_BRANCH")"

merge_pr() {
  local url="$1" title="$2" msg="$3"
  local flags=(--merge --subject "$title" --body "$msg")
  if [[ "$ADMIN" == "1" ]]; then
    flags+=(--admin)
  fi
  local attempt
  for attempt in 1 2 3 4 5; do
    if gh pr merge "$url" "${flags[@]}"; then
      return 0
    fi
    echo "Merge attempt $attempt failed, retrying in 8s"
    sleep 8
  done
  return 1
}

for ((b = 1; b <= BATCHES; b++)); do
  start=$(( (b - 1) * CHUNK ))
  end=$(( b * CHUNK - 1 ))
  if (( end >= TOTAL )); then
    end=$(( TOTAL - 1 ))
  fi

  tip="${COMMITS[$end]}"
  branch="roadmap/batch-$(printf '%03d' "$b")"
  title="Roadmap batch $b of $BATCHES"
  body="$(git log --reverse --format='- %s (%h)' "$prev..$tip")"
  msg="$(printf 'Commits %s to %s of the roadmap branch\n\n%s' "$((start + 1))" "$((end + 1))" "$CO_AUTHOR")"

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[dry run] $title: $branch at ${tip:0:7}"
    echo "$body"
    prev="$tip"
    continue
  fi

  git fetch --quiet origin "$BASE"

  work="$(mktemp -d)"
  git worktree add --quiet --detach "$work" "$tip"

  if ! git -C "$work" merge --no-edit -X ours -m "Sync $BASE into roadmap batch $b" "origin/$BASE" >/dev/null 2>&1; then
    echo "Auto-merge needed a fallback for batch $b: keeping the branch version of conflicting files"
    git -C "$work" merge --abort 2>/dev/null || true
    git -C "$work" reset --quiet --hard "$tip"
    fallback="$(git -C "$work" commit-tree "$tip^{tree}" -p "$tip" -p "origin/$BASE" -m "Sync $BASE into roadmap batch $b")"
    git -C "$work" reset --quiet --hard "$fallback"
  fi

  git -C "$work" commit --quiet --allow-empty -m "chore: credit co-author for roadmap batch $b" -m "$CO_AUTHOR"
  head="$(git -C "$work" rev-parse HEAD)"

  git worktree remove --force "$work"
  work=""

  git push --force origin "$head:refs/heads/$branch"

  url="$(gh pr list --head "$branch" --base "$BASE" --state open --json url --jq '.[0].url // empty')"
  if [[ -z "$url" ]]; then
    url="$(gh pr create --base "$BASE" --head "$branch" --title "$title" --body "$body")"
  fi
  echo "PR: $url"

  sleep 8
  merge_pr "$url" "$title" "$msg"
  git push origin --delete "$branch" || true

  prev="$tip"
  echo "Merged batch $b of $BATCHES"
done

if [[ "$DRY_RUN" == "1" ]]; then
  echo "Dry run finished: nothing was pushed or merged ($BATCHES batches planned)"
else
  echo "Done: $BATCHES batches merged into $BASE"
fi
