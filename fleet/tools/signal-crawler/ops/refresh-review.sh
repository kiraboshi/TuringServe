#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
out="${XDG_STATE_HOME:-$HOME/.local/state}/signal-review"
mkdir -p "$out"
exec 9>"$out/.refresh.lock"
flock -w 20 9
tmp=$(mktemp "$out/.review.XXXXXXXX")
trap 'rm -f "$tmp"' EXIT
export PGCONNECT_TIMEOUT=5 LC_MESSAGES=C
"$HOME/.local/pg17/bin/psql" -X -w -q -P pager=off -v ON_ERROR_STOP=1 \
  -h "$HOME/.local/pg17/run" -p 55433 -d signal_crawler >"$tmp" <<'SQL'
BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;
SET LOCAL ROLE signal_ro;
SET LOCAL statement_timeout = '15s';
SET LOCAL timezone = 'UTC';
SELECT now() AS generated_utc;
\i freshness.sql
\echo Ranked discovery links for manual primary-source review. Priority reflects post keywords only. Age starts at the earliest qualifying live observation. Check prior discovery before claiming novelty.
\i ../queries/inference-leads.sql
COMMIT;
SQL
python3 -B social_review_diff.py "$tmp"
mv -f "$tmp" "$out/latest.txt"
python3 -B read_pair.py "$out"
