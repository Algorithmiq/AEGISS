#!/usr/bin/env bash
# Decide, for the event of a run, which commit it tests and whether its slow jobs run, and write
# both to GITHUB_OUTPUT:
#
#   ref   the commit to check out: empty for the commit of the event. When the pull request below
#         in a stack merges, GitHub moves this one onto its base and sends `edited` with
#         `changes.base`, but the run's commit is still the merge with the old base. The new one
#         is the pull request's merge commit once GitHub has computed it with the new base: its
#         first parent is the new base of the event, or a later commit of that branch. A first
#         parent other than the old base proves nothing: GitHub computes a merge again against
#         later commits of its base, while `changes.base.sha.from` stays at the base of the
#         last update of the pull request. The script waits for it (MERGE_COMMIT_TIMEOUT seconds,
#         120 by default), and fails if the pull request conflicts with its new base, or with the
#         last error of `gh` when the requests to GitHub fail.
#   slow  true, unless the run is for a pull request that is a draft or that is stacked on
#         another one (based on a branch other than the default branch and release/*): those
#         get the fast checks only, and the slow ones once based on the default branch.
#
# Environment: EVENT_NAME, and for a pull request ACTION, NUMBER, DRAFT, BASE_REF,
# DEFAULT_BRANCH, OLD_BASE_SHA (`changes.base.sha.from`, empty unless the base changed),
# NEW_BASE_SHA (`pull_request.base.sha`, the script fails without it when the base changed),
# SLOW_JOBS_ONLY (true when only the slow jobs check out `ref`, as in qa.yml and build.yml:
# without them, there is no merge commit to wait for), REPOSITORY and GH_TOKEN
# (`contents: read` and `pull-requests: read`); MERGE_COMMIT_POLL is the wait between two
# questions to GitHub, 5 seconds by default. An edit that doesn't change the base runs no job:
# the workflows skip it before this script.
#
# The template owns this file: `copier update` replaces it.
set -euo pipefail

ref=""
slow=true

if [ "$EVENT_NAME" = pull_request ]; then
  if [ "$DRAFT" = true ]; then
    slow=false
    echo "A draft: the slow jobs wait until it is ready for review"
  fi
  case "$BASE_REF" in
    "$DEFAULT_BRANCH" | release/*) ;;
    *)
      slow=false
      echo "Stacked on $BASE_REF: the slow jobs wait until it is based on $DEFAULT_BRANCH"
      ;;
  esac

  if [ "$ACTION" = edited ] && [ -n "$OLD_BASE_SHA" ] && [ "$slow" = false ] && [ "${SLOW_JOBS_ONLY:-false}" = true ]; then
    echo "No slow job runs: no merge commit to wait for"
  elif [ "$ACTION" = edited ] && [ -n "$OLD_BASE_SHA" ]; then
    if [ -z "${NEW_BASE_SHA:-}" ]; then
      echo "::error::NEW_BASE_SHA is empty: the step must give it github.event.pull_request.base.sha"
      exit 1
    fi
    errors=$(mktemp)
    trap 'rm -f "$errors"' EXIT
    # asks GitHub (the arguments of `gh api`), the answer in `answer`; a failed request counts as
    # no answer yet, and its error stays in `failed` for the timeout
    ask() {
      if answer=$(gh api "$@" 2>"$errors"); then
        return 0
      fi
      failed="$1: $(tr '\n' ' ' <"$errors")"
      return 1
    }
    # whether a first parent is the new base of the event, or a later commit of its branch (it can
    # move before GitHub computes the merge). Not a commit of the old base, ahead of the new one
    # (a pull request moved down its stack) or behind it (merged with a merge commit), nor a later
    # commit of another branch (main, when the new base is a release branch cut from it)
    on_new_base() {
      if [ "$1" = "$NEW_BASE_SHA" ]; then
        return 0
      fi
      ask "repos/$REPOSITORY/compare/$NEW_BASE_SHA...$1" --jq .status && [ "$answer" = ahead ] \
        && ask "repos/$REPOSITORY/compare/$1...$BASE_REF" --jq .status \
        && { [ "$answer" = identical ] || [ "$answer" = ahead ]; }
    }
    deadline=$((SECONDS + ${MERGE_COMMIT_TIMEOUT:-120}))
    while :; do
      failed=""
      mergeable=null
      merge_sha=null
      if ask "repos/$REPOSITORY/pulls/$NUMBER" --jq '"\(.mergeable) \(.merge_commit_sha)"'; then
        read -r mergeable merge_sha <<< "$answer"
      fi
      if [ "$mergeable" = false ]; then
        echo "::error::The pull request conflicts with its new base $BASE_REF: rebase it, and the push tests it"
        exit 1
      fi
      if [ "$mergeable" = true ] && [ "$merge_sha" != null ] \
        && ask "repos/$REPOSITORY/git/commits/$merge_sha" --jq '.parents[0].sha' && on_new_base "$answer"; then
        ref=$merge_sha
        echo "Based on $BASE_REF now: testing its merge commit $ref"
        break
      fi
      if [ "$SECONDS" -ge "$deadline" ] && [ -n "$failed" ]; then
        echo "::error::A request to GitHub fails, so the merge commit with the new base $BASE_REF is unknown: $failed"
        exit 1
      elif [ "$SECONDS" -ge "$deadline" ]; then
        echo "::error::GitHub has no merge commit of the pull request with its new base $BASE_REF yet: run the workflow again"
        exit 1
      fi
      sleep "${MERGE_COMMIT_POLL:-5}"
    done
  fi
fi

{
  echo "ref=$ref"
  echo "slow=$slow"
} >> "$GITHUB_OUTPUT"
