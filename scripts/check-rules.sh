#!/usr/bin/env bash
# Enforces the repository rules described in CONTRIBUTING.md.
#
#   scripts/check-rules.sh files              every tracked text file (but Cargo.lock) is <= MAX_LINES lines
#   scripts/check-rules.sh branch <name>      branch name follows the naming scheme
#   scripts/check-rules.sh tag <name>         tag name is a release version (vX.Y.Z)
#   scripts/check-rules.sh message <file>     one commit message (used by the commit-msg hook)
#   scripts/check-rules.sh commits <range>    every commit in a git revision range
#   scripts/check-rules.sh all [<range>]      files + current branch + commits (default range: origin/main..HEAD)
set -euo pipefail

MAX_LINES=${MAX_LINES:-500}
TYPES='feat|fix|perf|refactor|docs|test|ci|chore|build|style|revert'
SUBJECT_RE="^($TYPES)(\([a-z0-9][a-z0-9._/,-]*\))?!?: [^ ].{0,99}$"
BRANCH_RE="^(main|release/v[0-9]+(\.[0-9]+)*|($TYPES)/[a-z0-9][a-z0-9._-]*)$"
TAG_RE='^v[0-9]+\.[0-9]+\.[0-9]+$'
FORBIDDEN_RE='co-authored-by|generated (with|by)([^a-z]|$)|claude|chatgpt|copilot|openai codex|ai[- ]generated|anthropic\.com|noreply@anthropic'
AUTHOR_NAME=${AUTHOR_NAME:-Rxflex}
AUTHOR_EMAIL=${AUTHOR_EMAIL:-39628283+Rxflex@users.noreply.github.com}

fail=0
err() { echo "error: $*" >&2; fail=1; }

# Tracked text files: binary files and the generated Cargo.lock are left out.
check_files() {
    while IFS= read -r f; do
        [ -f "$f" ] || continue
        n=$(wc -l <"$f")
        [ "$n" -le "$MAX_LINES" ] || err "$f has $n lines (max $MAX_LINES)"
    done < <(git grep -I -l -e '' -- . ':!Cargo.lock')
}

check_branch() {
    [[ "$1" =~ $BRANCH_RE ]] || err "branch '$1' does not match $BRANCH_RE"
}

check_tag() {
    [[ "$1" =~ $TAG_RE ]] || err "tag '$1' does not match $TAG_RE"
}

# $1: full message text, $2: label for diagnostics.
check_message_text() {
    local text subject
    # No pipe into a reader that stops early: under pipefail the SIGPIPE of the
    # writer would end the script, or hide a forbidden line that was found.
    text=$(sed '/^#/d' <<<"$1")
    subject=${text%%$'\n'*}
    [[ "$subject" =~ $SUBJECT_RE ]] || err "$2: subject '$subject' is not a Conventional Commit ($TYPES)"
    if grep -qiE "$FORBIDDEN_RE" <<<"$text"; then
        err "$2: message contains a forbidden attribution line"
    fi
}

# Author and committer are both the maintainer identity: a commit made or
# rebased with another git identity fails here.
check_commits() {
    local sha who identity="$AUTHOR_NAME <$AUTHOR_EMAIL>"
    for sha in $(git rev-list --no-merges "$1"); do
        check_message_text "$(git log -1 --format=%B "$sha")" "${sha:0:7}"
        who=$(git log -1 --format='%an <%ae>' "$sha")
        [ "$who" = "$identity" ] || err "${sha:0:7}: author $who is not $identity"
        who=$(git log -1 --format='%cn <%ce>' "$sha")
        [ "$who" = "$identity" ] || err "${sha:0:7}: committer $who is not $identity"
    done
}

case "${1:-all}" in
    files) check_files ;;
    branch) check_branch "${2:?branch name}" ;;
    tag) check_tag "${2:?tag name}" ;;
    message) check_message_text "$(cat "${2:?message file}")" "commit message" ;;
    commits) check_commits "${2:?revision range}" ;;
    all)
        check_files
        branch=$(git rev-parse --abbrev-ref HEAD)
        [ "$branch" = HEAD ] || check_branch "$branch"
        check_commits "${2:-origin/main..HEAD}"
        ;;
    *) echo "usage: $0 {files|branch <name>|tag <name>|message <file>|commits <range>|all [<range>]}" >&2; exit 2 ;;
esac

[ "$fail" -eq 0 ] && echo "rules: ok"
exit "$fail"
