#!/usr/bin/env bash
# Package a reproducible source tarball from `git archive HEAD` and scan every
# archived file for common anonymity and hygiene leaks before writing output.
#
# Generic checks (always active):
#   - absolute home paths (Linux and macOS user directories)
#   - e-mail addresses
#   - IPv4 addresses
#   - PEM private-key headers
#   - .env files (.env or .env.*)
#   - files larger than 5 MB (5,242,880 bytes)
#
# Optional extra deny-list:
#   Set DENYLIST=/path/to/denylist.txt (or pass --denylist FILE), outside the
#   repository. Each non-empty, non-# line is compiled as a regular expression.
#
# Usage:
#   tools/make-archive.sh [options] [OUTPUT_TARBALL]
#
# Options:
#   --out FILE        output .tar.gz path (default: zkdarkroom-artifact.tar.gz)
#   --prefix NAME     top-level directory name inside the tarball (default: zkdarkroom)
#   --denylist FILE   extra regex deny-list file (overrides $DENYLIST)
#   --max-bytes N     maximum allowed file size in bytes (default: 5242880)
#   --scan-only       scan `git archive HEAD` without writing a tarball
#   --public DIR      build the non-anonymous release: DIR (kept outside the
#                     repository) holds authors.cff, which replaces the
#                     anonymous author entry of CITATION.cff, and optionally
#                     readme-note.md, inserted below the README title. The
#                     scan runs after these substitutions.
#   -h, --help        show this help
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT_FILE="zkdarkroom-artifact.tar.gz"
PREFIX="zkdarkroom"
DENYLIST_FILE="${DENYLIST:-}"
MAX_BYTES=5242880
SCAN_ONLY=0
PUBLIC_DIR=""
POSITIONAL=()

usage() {
  sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
  exit "${1:-0}"
}

while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT_FILE="$2"; shift 2 ;;
    --prefix) PREFIX="$2"; shift 2 ;;
    --denylist) DENYLIST_FILE="$2"; shift 2 ;;
    --max-bytes) MAX_BYTES="$2"; shift 2 ;;
    --scan-only) SCAN_ONLY=1; shift ;;
    --public) PUBLIC_DIR="$2"; shift 2 ;;
    -h|--help) usage 0 ;;
    -*) echo "make-archive.sh: unknown option: $1" >&2; usage 2 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done

if [ "${#POSITIONAL[@]}" -gt 1 ]; then
  echo "make-archive.sh: too many positional arguments" >&2
  usage 2
elif [ "${#POSITIONAL[@]}" -eq 1 ]; then
  OUT_FILE="${POSITIONAL[0]}"
fi

if [ -n "$DENYLIST_FILE" ] && [ ! -f "$DENYLIST_FILE" ]; then
  echo "make-archive.sh: DENYLIST file not found: $DENYLIST_FILE" >&2
  exit 2
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/$PREFIX"
git archive --format=tar HEAD | tar -xf - -C "$STAGE/$PREFIX"

if [ -n "$PUBLIC_DIR" ]; then
  if [ ! -f "$PUBLIC_DIR/authors.cff" ]; then
    echo "make-archive.sh: $PUBLIC_DIR/authors.cff not found" >&2
    exit 2
  fi
  python3 -I - "$STAGE/$PREFIX" "$PUBLIC_DIR" <<'PY'
import sys
from pathlib import Path

root, meta = Path(sys.argv[1]), Path(sys.argv[2])
cff = root / "CITATION.cff"
anon = '  - name: "Anonymous Authors"\n'
text = cff.read_text(encoding="utf-8")
if text.count(anon) != 1:
    sys.exit("make-archive.sh: CITATION.cff: anonymous author entry not found")
authors = (meta / "authors.cff").read_text(encoding="utf-8")
if not authors.endswith("\n"):
    authors += "\n"
cff.write_text(text.replace(anon, authors), encoding="utf-8")

note = meta / "readme-note.md"
if note.is_file():
    readme = root / "README.md"
    head, sep, rest = readme.read_text(encoding="utf-8").partition("\n")
    readme.write_text(
        head + sep + "\n" + note.read_text(encoding="utf-8").strip() + "\n" + rest,
        encoding="utf-8",
    )
print("make-archive.sh: public release metadata applied")
PY
fi

SCAN_RC=0
python3 -I - "$STAGE/$PREFIX" "$MAX_BYTES" "$DENYLIST_FILE" <<'PY' || SCAN_RC=$?
import os
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
max_bytes = int(sys.argv[2])
denylist_path = sys.argv[3]

# Construct trigger patterns dynamically so this script does not contain
# literal matches of its own generic rules.
HOME_PAT = re.compile(
    r"(?<![A-Za-z0-9_])/(?:" + "ho" + "me" + "|" + "Us" + "ers" + r")/"
)
EMAIL_PAT = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9-])"
)
IPV4_PAT = re.compile(
    r"(?<![0-9.])(?:(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])\.){3}"
    r"(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])(?![0-9.])"
)
PRIVKEY_PAT = re.compile(
    r"-----" + "BEGIN" + r"[A-Z0-9 ]*" + "PRIVATE KEY" + r"-----"
)

GENERIC_RULES = [
    ("home-path", HOME_PAT),
    ("email", EMAIL_PAT),
    ("ipv4", IPV4_PAT),
    ("private-key", PRIVKEY_PAT),
]

extra_rules = []
if denylist_path:
    with open(denylist_path, "r", encoding="utf-8") as fh:
        for idx, raw in enumerate(fh, 1):
            line = raw.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            try:
                extra_rules.append((f"denylist:{idx}", re.compile(line)))
            except re.error as exc:
                print(
                    f"make-archive.sh: invalid regex in {denylist_path}:{idx}: {exc}",
                    file=sys.stderr,
                )
                sys.exit(2)

all_rules = GENERIC_RULES + extra_rules
hits = 0

files = []
for dirpath, dirnames, filenames in os.walk(root):
    dirnames.sort()
    for fn in sorted(filenames):
        files.append(Path(dirpath) / fn)

for path in files:
    rel = path.relative_to(root).as_posix()
    name = path.name

    # Check .env files.
    if name == ".env" or name.startswith(".env."):
        print(f"{rel}:1: [.env] disallowed environment file")
        hits += 1

    # Skip symlink targets when checking file size and contents.
    if path.is_symlink():
        continue

    st_size = path.stat().st_size
    if st_size > max_bytes:
        print(f"{rel}:1: [size] {st_size} bytes exceeds limit ({max_bytes} bytes)")
        hits += 1

    data = path.read_bytes()
    # Treat files with NUL bytes in the leading chunk as binary.
    if b"\x00" in data[:8192]:
        continue

    text = data.decode("utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), 1):
        for rule_name, pat in all_rules:
            m = pat.search(line)
            # Vendored third-party sources keep their upstream author headers and
            # standard-section numbers (attributed in THIRD_PARTY.md); loopback
            # addresses are not identifying.
            if m and rule_name in ("email", "ipv4") and rel.startswith("vendor/"):
                continue
            if m and rule_name == "ipv4" and m.group(0).startswith("127."):
                continue
            if m:
                print(f"{rel}:{lineno}: [{rule_name}] {m.group(0)}")
                hits += 1

if hits > 0:
    print(f"make-archive.sh: FAIL ({hits} hit(s) across {len(files)} archived files)", file=sys.stderr)
    sys.exit(1)

print(f"make-archive.sh: scan PASS ({len(files)} archived files, 0 hits)")
PY

if [ "$SCAN_RC" -ne 0 ]; then
  exit "$SCAN_RC"
fi

if [ "$SCAN_ONLY" = 1 ]; then
  exit 0
fi

OUT_DIR="$(dirname "$OUT_FILE")"
[ -n "$OUT_DIR" ] && mkdir -p "$OUT_DIR"

TMP_TAR="$STAGE/archive.tar.gz"
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime='@0' \
  -cf - -C "$STAGE" "$PREFIX" | gzip -n >"$TMP_TAR"
mv "$TMP_TAR" "$OUT_FILE"

BYTES="$(wc -c <"$OUT_FILE")"
echo "make-archive.sh: wrote $OUT_FILE ($BYTES bytes)"
