#!/bin/sh
set -u
CDPATH= cd -- "$(dirname -- "$0")" || exit 1
LAKE=${LAKE:-lake}
export LC_ALL=C RAYON_NUM_THREADS=8 LEAN_NUM_THREADS=4
: > audit.log || exit 1

# Keep the build's exit status: a logging pipeline would hide failures in POSIX sh.
(
  set -eu
  fail() { printf '%s\n' "FAIL: $*"; exit 1; }
  date -u '+Build started: %Y-%m-%dT%H:%M:%SZ'

  # Conservative token scan, including comments, over every project Lean source.
  scan_status=0
  grep -nE '(^|[^[:alnum:]_])(sorry|admit|axiom|sorryAx)([^[:alnum:]_]|$)' ./*.lean || scan_status=$?
  case "$scan_status" in
    0) fail 'proof placeholder or custom axiom token in project sources' ;;
    1) ;;
    *) fail 'could not scan project sources' ;;
  esac

  # These fixed sources declare one named theorem per line in a single namespace.
  expected=$(sed -n 's/^theorem[[:space:]][[:space:]]*\([A-Za-z_][A-Za-z_0-9]*\).*/FullBrain.\1/p' FullBrain.lean)
  count=$(printf '%s\n' "$expected" | grep -c .)
  unique_count=$(printf '%s\n' "$expected" | sort -u | grep -c .)
  [ "$count" -eq 24 ] || fail 'unexpected theorem count'
  [ "$count" -eq "$unique_count" ] || fail 'duplicate theorem declarations'
  printed=$(sed -n 's/^#print axioms[[:space:]][[:space:]]*\([^[:space:]]*\)[[:space:]]*$/\1/p' Audit.lean)
  [ "$printed" = "$expected" ] || fail 'Audit.lean must print every theorem once, in source order'
  printf 'PASS: source scan and complete audit coverage for %s theorems\n' "$count"

  "$LAKE" --version
  "$LAKE" env lean --version
  printf '%s\n' 'Command: lake --no-ansi --no-cache build FullBrain'
  "$LAKE" --no-ansi --no-cache build FullBrain
  printf '%s\n' 'Command: lake --no-ansi --no-cache env lean -j4 Audit.lean'
  audit_status=0
  "$LAKE" --no-ansi --no-cache env lean -j4 Audit.lean > audit.log 2>&1 || audit_status=$?
  cat audit.log
  [ "$audit_status" -eq 0 ] || fail 'Lean audit failed'

  scan_status=0
  grep -nF 'sorryAx' audit.log || scan_status=$?
  case "$scan_status" in
    0) fail 'a theorem depends on sorryAx' ;;
    1) ;;
    *) fail 'could not scan audit output' ;;
  esac
  recorded=$(sed -n "s/^'\(FullBrain\.[A-Za-z_][A-Za-z_0-9]*\)' .*$/\1/p" audit.log)
  [ "$recorded" = "$expected" ] || fail 'missing, extra, duplicate, or reordered audit results'
  scan_status=0
  grep -nEv "^'FullBrain\.[A-Za-z_][A-Za-z_0-9]*' (does not depend on any axioms|depends on axioms: \[((propext|Classical[.]choice|Quot[.]sound)(, (propext|Classical[.]choice|Quot[.]sound))*)?\])$" audit.log || scan_status=$?
  case "$scan_status" in
    0) fail 'unexpected audit output or non-foundational axiom dependency' ;;
    1) ;;
    *) fail 'could not validate audit output' ;;
  esac
  printf 'PASS: dependency audit for all %s theorems; only propext, Classical.choice, Quot.sound permitted\n' "$count"
  printf '%s\n' 'PASS: no proof placeholders or custom axioms; every theorem audited.'
  if command -v sha256sum >/dev/null 2>&1; then
    printf '%s\n' 'Source and audit script SHA-256 checksums:'
    sha256sum FullBrain.lean Audit.lean lean-toolchain build.sh
  fi
  date -u '+Build completed: %Y-%m-%dT%H:%M:%SZ'
) > build.log 2>&1
build_status=$?
cat build.log || exit 1
exit "$build_status"
