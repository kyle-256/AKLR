#!/bin/bash
# Commit what a run decided to keep to the request's branch, and print the run's record with the commit.
# usage: commit_version.sh <branch> <target>
# The change is results/commit.patch. The job that wrote it may have run an agent's code, so only its paths are trusted
# after the check below. Never forces: a branch that moved meanwhile fails the push. Repeating it changes nothing.
set -euo pipefail

branch=$1 result=results/$2.json
mark="Shepherd-Run: $GITHUB_RUN_ID"
checkout=$(mktemp -d)/version

git fetch --quiet origin
start=$(git rev-parse --quiet --verify "origin/$branch") || start=$(jq -er .version prepared/state.json)
git worktree add --quiet --detach "$checkout" "$start"
if [[ -s results/commit.patch ]] && ! git log --format=%B "$(jq -er .version prepared/state.json)..$start" | grep -qxF "$mark"; then
  git -C "$checkout" apply --index "$PWD/results/commit.patch"
  if git -C "$checkout" diff --cached --name-only --no-renames | grep -vE '^(aklr/plugins|tests/plugins|measured)/' >&2; then
    echo "The change leaves the plugins, their tests and the measurements" >&2
    exit 1
  fi
  git -C "$checkout" -c user.name="AKLR shepherd" -c user.email=shepherd@users.noreply.github.com \
    commit --quiet -m "$(jq -er .details.summary "$result")" -m "$mark"
fi
git -C "$checkout" push --quiet origin "HEAD:refs/heads/$branch"
jq --arg commit "$(git -C "$checkout" rev-parse HEAD)" '.details + {commit: $commit}' "$result"
