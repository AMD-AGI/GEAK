#!/bin/bash
# Pin one immutable formal-session identity to a validation workspace.
set -euo pipefail

WORK="${1:?usage: formal_session_guard.sh <work_dir> [expected_session_id]}"
EXPECTED_SESSION_ID="${2:-}"
REQUESTED_SESSION_ID="${GEAK_FORMAL_SESSION_ID:-}"
SESSION_FILE="$WORK/.geak_formal_session_id"

if [ ! -d "$WORK" ]; then
    echo "formal session guard: work directory does not exist: $WORK" >&2
    exit 64
fi

if [ -n "$EXPECTED_SESSION_ID" ] \
    && [ -n "$REQUESTED_SESSION_ID" ] \
    && [ "$REQUESTED_SESSION_ID" != "$EXPECTED_SESSION_ID" ]; then
    echo "formal session guard: requested session '$REQUESTED_SESSION_ID' does not match expected session '$EXPECTED_SESSION_ID'" >&2
    exit 64
fi

SESSION_ID="${EXPECTED_SESSION_ID:-$REQUESTED_SESSION_ID}"
if [ -z "$SESSION_ID" ] && [ -f "$SESSION_FILE" ]; then
    SESSION_ID="$(tr -d '\r\n' < "$SESSION_FILE")"
fi
SESSION_ID="${SESSION_ID:-formal_$(date +%s)_$$}"
case "$SESSION_ID" in
    *[!A-Za-z0-9._:-]*)
        echo "formal session guard: invalid session identity: $SESSION_ID" >&2
        exit 64
        ;;
esac

if [ ! -f "$SESSION_FILE" ]; then
    (
        set -o noclobber
        printf '%s\n' "$SESSION_ID" > "$SESSION_FILE"
    ) 2>/dev/null || true
fi

LOCKED_SESSION_ID="$(tr -d '\r\n' < "$SESSION_FILE")"
if [ -z "$LOCKED_SESSION_ID" ]; then
    echo "formal session guard: empty session identity in $SESSION_FILE" >&2
    exit 64
fi
if [ "$SESSION_ID" != "$LOCKED_SESSION_ID" ]; then
    echo "formal session guard: session identity is immutable for this workspace (locked='$LOCKED_SESSION_ID', requested='$SESSION_ID')" >&2
    exit 64
fi

printf '%s\n' "$LOCKED_SESSION_ID"
